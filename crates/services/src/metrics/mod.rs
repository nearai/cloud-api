pub mod capturing;
pub mod consts;

use async_trait::async_trait;
use opentelemetry::{
    metrics::{Counter, Histogram, Meter, MeterProvider as _},
    KeyValue,
};
use opentelemetry_sdk::metrics::SdkMeterProvider;
use std::time::Duration;

#[async_trait]
pub trait MetricsServiceTrait: Send + Sync {
    fn record_latency(&self, name: &str, duration: Duration, tags: &[&str]);
    fn record_count(&self, name: &str, value: i64, tags: &[&str]);
    fn record_histogram(&self, name: &str, value: f64, tags: &[&str]);
}

/// Lets `PlacementIo::start` take the service's `Arc<dyn MetricsServiceTrait>`
/// directly (`inference_providers` cannot depend on this crate).
impl inference_providers::placement_io::PlacementMetrics for dyn MetricsServiceTrait {
    fn record_count(&self, name: &str, value: i64, tags: &[&str]) {
        MetricsServiceTrait::record_count(self, name, value, tags)
    }
    fn record_histogram(&self, name: &str, value: f64, tags: &[&str]) {
        MetricsServiceTrait::record_histogram(self, name, value, tags)
    }
}

pub struct OtlpMetricsService {
    meter: Meter,
    // Cache instruments to avoid recreating them
    latency_histograms: std::sync::Mutex<std::collections::HashMap<String, Histogram<u64>>>,
    counters: std::sync::Mutex<std::collections::HashMap<String, Counter<u64>>>,
    value_histograms: std::sync::Mutex<std::collections::HashMap<String, Histogram<f64>>>,
}

/// Bucket upper bounds, in milliseconds, up to the 30 s a recovery may take.
const RECOVERY_DURATION_BOUNDARIES_MS: [f64; 11] = [
    100.0, 250.0, 500.0, 1_000.0, 2_500.0, 5_000.0, 10_000.0, 15_000.0, 20_000.0, 30_000.0,
    60_000.0,
];

impl OtlpMetricsService {
    pub fn new(meter_provider: &SdkMeterProvider) -> Self {
        let meter = meter_provider.meter("cloud-api");
        Self {
            meter,
            latency_histograms: std::sync::Mutex::new(std::collections::HashMap::new()),
            counters: std::sync::Mutex::new(std::collections::HashMap::new()),
            value_histograms: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn parse_tags(tags: &[&str]) -> Vec<KeyValue> {
        tags.iter()
            .filter_map(|tag| {
                let parts: Vec<&str> = tag.splitn(2, ':').collect();
                if parts.len() == 2 {
                    Some(KeyValue::new(parts[0].to_string(), parts[1].to_string()))
                } else {
                    None
                }
            })
            .collect()
    }
}

#[async_trait]
impl MetricsServiceTrait for OtlpMetricsService {
    fn record_latency(&self, name: &str, duration: Duration, tags: &[&str]) {
        let mut histograms = self.latency_histograms.lock().unwrap();
        let histogram = histograms.entry(name.to_string()).or_insert_with(|| {
            let description = match name {
                consts::METRIC_LATENCY_TTFT => {
                    "Backend TTFT: Time from provider request to first token"
                }
                consts::METRIC_LATENCY_TTFT_TOTAL => {
                    "E2E TTFT: Time from service request to first token (includes queue time)"
                }
                consts::METRIC_LATENCY_STREAMING_TTFT_BY_INPUT => {
                    "Streaming backend TTFT grouped by final prompt-token bucket"
                }
                consts::METRIC_LATENCY_STREAMING_TTFT_TOTAL_BY_INPUT => {
                    "Streaming E2E TTFT grouped by final prompt-token bucket"
                }
                consts::METRIC_LATENCY_BACKEND => {
                    "Backend processing latency for non-streaming completions"
                }
                consts::METRIC_LATENCY_QUEUE_TIME => {
                    "Queue/Wait time: Internal overhead before provider call"
                }
                consts::METRIC_LATENCY_TOTAL => "Total E2E request processing time",
                consts::METRIC_LATENCY_DECODING_TIME => {
                    "Time from first token to last token (decoding phase)"
                }
                consts::METRIC_VERIFICATION_DURATION => "Time to complete verification operation",
                consts::METRIC_SIGNATURE_RECOVERY_DURATION => {
                    "Time from the start of a signature recovery to the stored signature"
                }
                consts::METRIC_SIGNATURE_CREATION_DURATION => {
                    "Time to create and store gateway signatures"
                }
                consts::METRIC_HTTP_DURATION => "HTTP request processing time",
                consts::METRIC_RESPONSES_USAGE_CONFIRMATION_DURATION => {
                    "Time spent confirming Responses usage rows"
                }
                _ => "Latency measurement",
            };

            let builder = self
                .meter
                .u64_histogram(name.to_string())
                .with_description(description)
                .with_unit("ms");
            // The default boundaries end at 10 s; a recovery may take up to 30 s.
            if name == consts::METRIC_SIGNATURE_RECOVERY_DURATION {
                builder.with_boundaries(RECOVERY_DURATION_BOUNDARIES_MS.to_vec())
            } else {
                builder
            }
            .build()
        });

        let kv_tags = Self::parse_tags(tags);
        histogram.record(duration.as_millis() as u64, &kv_tags);
    }

    fn record_count(&self, name: &str, value: i64, tags: &[&str]) {
        let mut counters = self.counters.lock().unwrap();
        let counter = counters.entry(name.to_string()).or_insert_with(|| {
            let description = match name {
                consts::METRIC_REQUEST_COUNT => "Total number of API requests",
                consts::METRIC_PROVIDER_REQUESTS => {
                    "Served requests by provider tier + fallback (Chutes-served traffic, NEAR->fallback rate)"
                }
                consts::METRIC_PROVIDER_ATTEMPTS => {
                    "Provider attempts by bounded provider tier, source, fallback, operation, result, retry decision, retry round, and attempt index"
                }
                consts::METRIC_TOKENS_INPUT => "Input tokens consumed",
                consts::METRIC_TOKENS_OUTPUT => "Output tokens generated",
                consts::METRIC_TOKENS_CACHED => {
                    "Cache-read (prefix-cache hit) input tokens; hit rate = tokens.cached / tokens.input"
                }
                consts::METRIC_VERIFICATION_SUCCESS => "Successful verification operations",
                consts::METRIC_VERIFICATION_FAILURE => "Failed verification operations",
                consts::METRIC_E2EE_REQUESTS => {
                    "E2EE requests by protocol version, signing algorithm, and enforcement outcome"
                }
                consts::METRIC_SIGNATURE_CREATION_SUCCESS => {
                    "Successful gateway signature creation operations"
                }
                consts::METRIC_ATTESTATION_REPORT_CACHE => {
                    "Attestation-report cache outcomes by result (hit|miss|bypass)"
                }
                consts::METRIC_RESPONSES_USAGE_CONFIRMATION => {
                    "Responses usage confirmations by result and failure reason"
                }
                consts::METRIC_HTTP_REQUESTS => {
                    "Total HTTP requests by endpoint, method, and status"
                }
                consts::METRIC_REQUEST_ERRORS => "API request errors by error type",
                consts::METRIC_COST_USD => "Total cost in nano-dollars (USD) by model",
                consts::METRIC_BILLED_REQUESTS => {
                    "Billed requests by model and inference_type (one per recorded usage row)"
                }
                consts::METRIC_BILLED_INPUT_TOKENS => {
                    "Billed input tokens by model and inference_type"
                }
                consts::METRIC_BILLED_OUTPUT_TOKENS => {
                    "Billed output tokens by model and inference_type"
                }
                consts::METRIC_BILLED_CACHE_READ_TOKENS => {
                    "Billed cache-read tokens by model and inference_type"
                }
                consts::METRIC_BILLED_INPUT_COST_USD => {
                    "Billed input cost in nano-dollars (USD) by model and inference_type"
                }
                consts::METRIC_BILLED_OUTPUT_COST_USD => {
                    "Billed output cost in nano-dollars (USD) by model and inference_type"
                }
                consts::METRIC_PROVIDER_TOKEN_ANOMALIES => {
                    "Count of provider token count anomalies (capped values)"
                }
                consts::METRIC_PROVIDER_ZERO_TOKENS => {
                    "Count of requests with zero token reports from provider"
                }
                _ => "Count",
            };

            self.meter
                .u64_counter(name.to_string())
                .with_description(description)
                .build()
        });

        let kv_tags = Self::parse_tags(tags);
        counter.add(value as u64, &kv_tags);
    }

    fn record_histogram(&self, name: &str, value: f64, tags: &[&str]) {
        let mut histograms = self.value_histograms.lock().unwrap();
        let histogram = histograms.entry(name.to_string()).or_insert_with(|| {
            let (description, unit) = match name {
                consts::METRIC_TOKENS_PER_SECOND => ("Token generation throughput", "tokens/sec"),
                consts::METRIC_CACHE_HIT_RATE => (
                    "Per-request prefix-cache hit rate (cache-read / prompt tokens)",
                    "percent",
                ),
                _ => ("Value distribution", ""),
            };

            let builder = self
                .meter
                .f64_histogram(name.to_string())
                .with_description(description);

            let builder = if !unit.is_empty() {
                builder.with_unit(unit)
            } else {
                builder
            };

            builder.build()
        });

        let kv_tags = Self::parse_tags(tags);
        histogram.record(value, &kv_tags);
    }
}

// Helper functions for creating properly formatted tags
/// Create a tag in the "key:value" format
pub fn tag(key: &str, value: impl std::fmt::Display) -> String {
    format!("{key}:{value}")
}

/// Create multiple tags from key-value pairs
pub fn tags(pairs: &[(&str, &str)]) -> Vec<String> {
    pairs.iter().map(|(k, v)| tag(k, v)).collect()
}

// Mock implementation for testing
pub struct MockMetricsService;

#[async_trait]
impl MetricsServiceTrait for MockMetricsService {
    fn record_latency(&self, _name: &str, _duration: Duration, _tags: &[&str]) {}
    fn record_count(&self, _name: &str, _value: i64, _tags: &[&str]) {}
    fn record_histogram(&self, _name: &str, _value: f64, _tags: &[&str]) {}
}
