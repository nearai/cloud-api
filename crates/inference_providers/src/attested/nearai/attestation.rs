//! Request-time collection of one report per backend index.
//!
//! Discovery maintains routing keys and TLS pins, but its reports use internal
//! nonces. A public request must collect evidence for its own challenge instead.

use super::{
    ephemeral::{bounded_error_body, ephemeral_report_key},
    fleet::Fleet,
};
use crate::rotation::{self, CountFetch, UrlParts};
use crate::spki_verifier::FingerprintState;
use crate::AttestationError;
use futures_util::{stream, StreamExt, TryStreamExt};
use reqwest::Client;
use serde::Serialize;
use serde_json::{Map, Value};
use std::sync::{Arc, RwLock};
use std::time::Duration;

const COLLECTION_CONCURRENCY: usize = 8;
const COUNT_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Serialize)]
pub(super) struct ReportQuery {
    model: String,
    signing_algo: Option<String>,
    nonce: Option<String>,
    signing_address: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    signing_public_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    include_tls_fingerprint: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_mode: Option<&'static str>,
}

impl ReportQuery {
    pub(super) fn new(
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Self {
        Self {
            model,
            signing_algo,
            nonce,
            signing_address,
            signing_public_key: None,
            include_tls_fingerprint: include_tls_fingerprint.then_some(true),
            key_mode: None,
        }
    }

    pub(super) fn ephemeral_lookup(model: String, key: &str) -> Result<Self, AttestationError> {
        let mut query = if key.len() == 130 {
            // A PQ pin identifies both keys. Compare the digest locally after discovery.
            let algorithm = match key.get(..2) {
                Some("03") => "ml-dsa-65",
                Some("04") => "ml-dsa-87",
                _ => {
                    return Err(AttestationError::FetchError(
                        "Unsupported bundle prefix".into(),
                    ))
                }
            };
            Self::new(model, Some(algorithm.into()), None, None, false)
        } else if key.len() == 128 {
            let mut query = Self::new(model, Some("ecdsa".into()), None, None, false);
            query.signing_public_key = Some(key.to_owned());
            query
        } else {
            Self::new(
                model,
                Some("ed25519".into()),
                None,
                Some(key.to_owned()),
                false,
            )
        };
        query.key_mode = Some("ephemeral");

        Ok(query)
    }

    pub(super) fn ephemeral(
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
    ) -> Self {
        let mut query = Self::new(
            model,
            Some(signing_algo),
            Some(nonce),
            signing_address,
            false,
        );
        query.key_mode = Some("ephemeral");

        query
    }

    fn signer_filter(&self) -> Option<&str> {
        self.signing_public_key
            .as_deref()
            .or(self.signing_address.as_deref())
    }

    fn matches_ephemeral_key(&self, report: &Map<String, Value>, key: &str) -> bool {
        ephemeral_report_key(report, &self.model, self.signing_algo.as_deref())
            .is_some_and(|(_, observed)| observed.eq_ignore_ascii_case(key))
    }
}

impl Fleet {
    pub(super) async fn fetch_attestation_at(
        &self,
        client: &Client,
        base_url: &str,
        query: &ReportQuery,
    ) -> Result<Map<String, Value>, AttestationError> {
        let url = format!(
            "{}/v1/attestation/report?{}",
            base_url.trim_end_matches('/'),
            serde_urlencoded::to_string(query)
                .map_err(|e| AttestationError::Unknown(e.to_string()))?
        );
        let headers = self.build_headers().map_err(AttestationError::FetchError)?;
        let response = client
            .get(url)
            .headers(headers)
            .timeout(self.config.control_timeout())
            .send()
            .await
            .map_err(|e| AttestationError::FetchError(e.without_url().to_string()))?;

        if query.key_mode.is_some() && response.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE
        {
            let body: Value = serde_json::from_str(
                &bounded_error_body(response)
                    .await
                    .map_err(AttestationError::FetchError)?,
            )
            .unwrap_or_default();
            if body.pointer("/error/type").and_then(Value::as_str)
                == Some("ephemeral_model_key_unavailable")
            {
                return Err(AttestationError::ProviderNotFound(query.model.clone()));
            }
            return Err(AttestationError::FetchError(
                "Backend attestation is temporarily unavailable (HTTP 503)".into(),
            ));
        }
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            if query.signer_filter().is_none() {
                return Err(AttestationError::FetchError(format!(
                    "Backend returned no attestation report for model {} (HTTP 404)",
                    query.model
                )));
            }
            return Err(AttestationError::SigningAddressNotFound(
                query.signer_filter().unwrap_or_default().to_owned(),
            ));
        }
        if !response.status().is_success() {
            let status = response.status();
            let message = bounded_error_body(response)
                .await
                .map_err(AttestationError::FetchError)?;
            return Err(AttestationError::FetchError(format!(
                "HTTP {status}: {message}"
            )));
        }
        response
            .json()
            .await
            .map_err(|e| AttestationError::InvalidResponse(e.without_url().to_string()))
    }

    pub(super) async fn collect_attestation_reports(
        &self,
        query: ReportQuery,
    ) -> Result<Vec<Map<String, Value>>, AttestationError> {
        self.collect_reports(query, None).await
    }

    pub(super) async fn collect_ephemeral_key_report(
        &self,
        model: &str,
        key: &str,
    ) -> Result<(), AttestationError> {
        self.collect_reports(
            ReportQuery::ephemeral_lookup(model.to_owned(), key)?,
            Some(key),
        )
        .await
        .map(|_| ())
    }

    async fn collect_reports(
        &self,
        query: ReportQuery,
        routing_key: Option<&str>,
    ) -> Result<Vec<Map<String, Value>>, AttestationError> {
        let Some(parts) = self.attestation_rotation_parts() else {
            let report = self
                .fetch_attestation_at(&self.client, &self.config.base_url, &query)
                .await?;
            if let Some(key) = routing_key {
                if !query.matches_ephemeral_key(&report, key) {
                    return Err(AttestationError::SigningAddressNotFound(key.to_owned()));
                }
            }
            if query.key_mode.is_some()
                && !self.observe_ephemeral_report(
                    None,
                    &report,
                    &query.model,
                    query.signing_algo.as_deref(),
                )
            {
                return Err(AttestationError::ProviderNotFound(query.model));
            }
            return Ok(vec![report]);
        };

        // The registry's base-domain certificate is not a model CVM's SPKI.
        // Its client uses normal certificate verification and sends no token.
        let count_client =
            self.report_client(Arc::new(RwLock::new(FingerprintState::Bootstrap)))?;
        // A fresh client ensures that each indexed hostname opens a connection
        // for this collection instead of reusing an older index-to-backend map.
        // Model requests retain the same fingerprint policy as the Fleet.
        let model_client = self.report_client(self.fingerprint_state.clone())?;

        self.collect_indexed_reports(parts, &count_client, &model_client, &query, routing_key)
            .await
    }

    fn report_client(
        &self,
        fingerprint_state: Arc<RwLock<FingerprintState>>,
    ) -> Result<Client, AttestationError> {
        Client::builder()
            .use_preconfigured_tls(self.tls_roots.build_config(fingerprint_state))
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(self.config.control_timeout())
            .build()
            .map_err(|e| AttestationError::FetchError(e.to_string()))
    }

    fn collection_timeout(&self) -> Duration {
        self.collection_timeout_override
            .unwrap_or_else(|| self.config.control_timeout())
    }

    async fn collect_indexed_reports(
        &self,
        parts: &UrlParts,
        count_client: &Client,
        model_client: &Client,
        query: &ReportQuery,
        routing_key: Option<&str>,
    ) -> Result<Vec<Map<String, Value>>, AttestationError> {
        // Public ephemeral collection owns its deadline so completed reports survive it.
        if query.key_mode.is_some() && routing_key.is_none() {
            return self
                .collect_indexed_reports_inner(
                    parts,
                    count_client,
                    model_client,
                    query,
                    routing_key,
                )
                .await;
        }

        tokio::time::timeout(
            self.collection_timeout(),
            self.collect_indexed_reports_inner(
                parts,
                count_client,
                model_client,
                query,
                routing_key,
            ),
        )
        .await
        .map_err(|_| AttestationError::FetchError("Attestation collection timed out".into()))?
    }

    async fn collect_indexed_reports_inner(
        &self,
        parts: &UrlParts,
        count_client: &Client,
        model_client: &Client,
        query: &ReportQuery,
        routing_key: Option<&str>,
    ) -> Result<Vec<Map<String, Value>>, AttestationError> {
        let mut deadline = tokio::time::Instant::now() + self.collection_timeout();
        let timed_out = || AttestationError::FetchError("Attestation collection timed out".into());
        let generation = query.key_mode.map(|_| self.current_count_generation());
        let count = tokio::time::timeout_at(deadline, read_backend_count(count_client, parts))
            .await
            .map_err(|_| timed_out())??;
        if count == 0 {
            return Err(AttestationError::ProviderNotFound(query.model.clone()));
        }
        if count > rotation::MAX_FANOUT {
            return Err(AttestationError::FetchError(format!(
                "Backend count {count} exceeds attestation collection limit {}",
                rotation::MAX_FANOUT
            )));
        }

        let requests = stream::iter(0..count).map(|index| async move {
            let url = rotation::rotation_base_url(parts, index as u64).ok_or_else(|| {
                AttestationError::FetchError("Cannot build backend attestation URL".into())
            })?;
            match self
                .fetch_attestation_at(model_client, url.as_str(), query)
                .await
            {
                Ok(report) => Ok(Some((index, report))),
                Err(AttestationError::ProviderNotFound(_)) if query.key_mode.is_some() => Ok(None),
                Err(AttestationError::SigningAddressNotFound(_))
                    if query.signer_filter().is_some() =>
                {
                    Ok(None)
                }
                Err(error) => Err(AttestationError::FetchError(format!(
                    "Backend index {index}: {error}"
                ))),
            }
        });
        let found: Vec<(usize, Map<String, Value>)> = if let Some(key) = routing_key {
            // A positive match suffices for routing. An inconclusive search
            // must preserve the discovery error instead of retiring the pin.
            let mut pending = requests.buffer_unordered(COLLECTION_CONCURRENCY);
            let mut found = Vec::new();
            let mut first_error = None;
            while let Some(result) = pending.next().await {
                match result {
                    Ok(Some((index, report))) if query.matches_ephemeral_key(&report, key) => {
                        found.push((index, report));
                        break;
                    }
                    Ok(_) => {}
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }

            if found.is_empty() {
                if let Some(error) = first_error {
                    return Err(error);
                }
            }
            found
        } else if query.key_mode.is_some() {
            let mut pending = requests.buffer_unordered(COLLECTION_CONCURRENCY);
            let mut found = Vec::new();
            let mut first_error = None;

            loop {
                let result = match tokio::time::timeout_at(deadline, pending.next()).await {
                    Ok(Some(result)) => result,
                    Ok(None) => break,
                    Err(_) => {
                        first_error.get_or_insert_with(timed_out);
                        break;
                    }
                };

                match result {
                    Ok(Some(report)) => {
                        if found.is_empty() {
                            deadline = deadline
                                .min(tokio::time::Instant::now() + self.public_collection_grace);
                        }
                        found.push(report);
                    }
                    Ok(None) => {}
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }

            if found.is_empty() {
                if let Some(error) = first_error {
                    return Err(error);
                }
            }

            // Completion order must not change the public report ordering.
            found.sort_by_key(|(index, _)| *index);
            found
        } else {
            let reports: Vec<_> = requests
                .buffered(COLLECTION_CONCURRENCY)
                .try_collect()
                .await?;
            reports.into_iter().flatten().collect()
        };

        // Do not cache indices across an observable membership change.
        // Public ephemeral discovery can still return independently verifiable
        // reports. Equal counts cannot rule out same-size replacement.
        let public_ephemeral = query.key_mode.is_some() && routing_key.is_none();
        let rechecked_count =
            tokio::time::timeout_at(deadline, read_backend_count(count_client, parts))
                .await
                .unwrap_or_else(|_| Err(timed_out()));
        let count_stable = matches!(&rechecked_count, Ok(value) if *value == count);
        if !public_ephemeral {
            let rechecked_count = rechecked_count.map_err(|error| {
                AttestationError::FetchError(format!(
                    "Backend count recheck failed after querying {count} backends: {error}"
                ))
            })?;
            if rechecked_count != count {
                return Err(AttestationError::FetchError(
                    "Backend count changed during attestation collection".into(),
                ));
            }
        }
        let current_generation = generation.map(|_| {
            self.count_generation
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        let generation_stable = current_generation.as_deref().copied() == generation;
        if !generation_stable && !public_ephemeral {
            return Err(AttestationError::FetchError(
                "Backend discovery changed during attestation collection".into(),
            ));
        }
        let reports: Vec<_> = found
            .into_iter()
            .filter_map(|(index, report)| {
                let accepted = if query.key_mode.is_none() {
                    true
                } else if count_stable && generation_stable {
                    self.observe_ephemeral_report(
                        Some(index),
                        &report,
                        &query.model,
                        query.signing_algo.as_deref(),
                    )
                } else {
                    // Evidence is still valid, but changed indices must be rediscovered before dispatch.
                    ephemeral_report_key(&report, &query.model, query.signing_algo.as_deref())
                        .is_some()
                };
                accepted.then_some(report)
            })
            .collect();
        drop(current_generation);
        if reports.is_empty() {
            return Err(match query.signer_filter() {
                Some(signer) => AttestationError::SigningAddressNotFound(signer.to_owned()),
                None => AttestationError::ProviderNotFound(query.model.clone()),
            });
        }
        // Public collection preserves the evidence from every matching index,
        // even when multiple replicas share a signer.
        Ok(reports)
    }
}

async fn read_backend_count(client: &Client, parts: &UrlParts) -> Result<usize, AttestationError> {
    match rotation::fetch_backend_count(client, parts, COUNT_TIMEOUT).await {
        CountFetch::Ok(count) => Ok(count),
        // No backends registered: nothing to attest, reported as ProviderNotFound
        // by the caller's zero-count path.
        CountFetch::NoneRegistered => Ok(0),
        CountFetch::Err(reason) => Err(AttestationError::FetchError(reason)),
    }
}

#[cfg(test)]
mod tests;
