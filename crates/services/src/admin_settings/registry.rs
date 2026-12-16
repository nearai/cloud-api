//! The setting-key registry. A [`SettingKey`] is a strategy owned by the
//! consumer of a setting: it names the key, parses its value, and builds the
//! handle value its owner reads. The settings service holds registered keys
//! type-erased and knows no key's type.

use std::any::Any;
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;
use serde_json::Value;

use super::AdminSettingsService;

/// The conventional `Published` type for a new key: the effective value with
/// a per-key version. Version 0 means "not loaded yet": the owner's initial
/// value, before any load from cloud-platform succeeded. The first apply of
/// the key always publishes version 1, even when the value equals the
/// initial one; after that the version increments when a change makes the
/// effective value differ from the current one. A consumer can tell by
/// comparing versions whether to redo work.
#[derive(Debug, Clone, PartialEq)]
pub struct Versioned<T> {
    pub version: u64,
    pub value: T,
}

/// One runtime setting, owned by its consumer.
pub trait SettingKey: Send + Sync + 'static {
    const NAME: &'static str;
    /// The typed effective value (defaults filled in).
    type Value: Clone + PartialEq + Send + Sync + 'static;
    /// What the owner's handle holds (e.g. `DisabledSources`).
    type Published: Send + Sync + 'static;
    fn default_value() -> Self::Value;
    /// Whether a served value has the shape this key reads: the types of the fields it
    /// knows, not their meaning. A document with a value that fails this is refused as a
    /// whole and the last good one stays in force, so a wrong-typed kill switch can never
    /// read as "off". Unknown fields and unknown names inside known lists stay allowed (a
    /// newer cloud-platform may serve them). The error names no value.
    fn validate(value: &Value) -> Result<(), String>;
    /// Reads a served value leniently, so a newer cloud-platform's value
    /// cannot reset the fields this binary knows. Runs under the per-key
    /// state lock: cheap, non-blocking, and must not re-enter
    /// `AdminSettingsService`.
    fn parse(value: &Value) -> Result<Self::Value, String>;
    /// Build the published form. `version` increments on every effective
    /// change. Same constraints as [`Self::parse`].
    fn publish(value: &Self::Value, version: u64) -> Self::Published;
}

/// A key with its type erased, so the service can hold keys of any type.
pub(super) trait ErasedKey: Send + Sync {
    fn name(&self) -> &'static str;
    /// Whether the served entry is present and passes [`SettingKey::validate`].
    fn check(&self, value: Option<&Value>) -> bool;
    /// The per-key version `apply` last published.
    fn version(&self) -> u64;
    /// Makes the served value (or the default, when the section has none)
    /// live. A value that does not parse uses the default.
    fn apply(&self, value: Option<&Value>);
    fn current_any(&self) -> Box<dyn Any>;
}

/// What `apply` last did, and the version it published.
struct State {
    applied: bool,
    version: u64,
}

struct Registered<K: SettingKey> {
    handle: Arc<ArcSwap<K::Published>>,
    current: ArcSwap<K::Value>,
    state: Mutex<State>,
}

impl<K: SettingKey> Registered<K> {
    fn new(handle: Arc<ArcSwap<K::Published>>) -> Self {
        Self {
            handle,
            current: ArcSwap::from_pointee(K::default_value()),
            state: Mutex::new(State {
                applied: false,
                version: 0,
            }),
        }
    }
}

impl<K: SettingKey> ErasedKey for Registered<K> {
    fn name(&self) -> &'static str {
        K::NAME
    }

    fn version(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).version
    }

    fn check(&self, value: Option<&Value>) -> bool {
        value.is_some_and(|value| K::validate(value).is_ok())
    }

    fn apply(&self, value: Option<&Value>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let typed = match value.map(K::parse) {
            Some(Ok(typed)) => typed,
            Some(Err(_)) => {
                tracing::warn!(
                    setting = K::NAME,
                    "Served setting is invalid; using its defaults"
                );
                K::default_value()
            }
            None => K::default_value(),
        };
        let first = !state.applied;
        state.applied = true;
        let changed = typed != **self.current.load();
        if !changed && !first {
            return;
        }
        // The first apply publishes version 1; later effective changes bump it.
        if first {
            state.version = 1;
        } else {
            state.version += 1;
        }
        self.handle
            .store(Arc::new(K::publish(&typed, state.version)));
        self.current.store(Arc::new(typed));
    }

    fn current_any(&self) -> Box<dyn Any> {
        Box::new(K::Value::clone(&self.current.load()))
    }
}

/// Registers keys, in order, and builds the service.
#[derive(Default)]
pub struct AdminSettingsBuilder {
    keys: Vec<Box<dyn ErasedKey>>,
}

impl AdminSettingsBuilder {
    /// Registers `K`, publishing into `handle`. Panics on a duplicate name: a
    /// programming error caught at startup.
    pub fn register<K: SettingKey>(mut self, handle: Arc<ArcSwap<K::Published>>) -> Self {
        assert!(
            !self.keys.iter().any(|k| k.name() == K::NAME),
            "setting key registered twice"
        );
        self.keys.push(Box::new(Registered::<K>::new(handle)));
        self
    }

    pub fn build(self) -> AdminSettingsService {
        AdminSettingsService::from_keys(self.keys)
    }
}
