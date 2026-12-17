//! The records built from an admission and a measured attempt: their wire shape, cost, topic
//! and the cross-field rules, each checked against the JSON Schema the events crate generates.

use cloud_platform_events::money;
use cloud_platform_events::registry::{
    AdmissionPath, AdmitStatus, ErrorType, Meter, MeterUnit, Outcome, Tier, UsageStatus,
};
use cloud_platform_events::v3::{MeterLine, ScopeRef};

use super::*;
use crate::usage_sink::test_support::{
    bi_request_of, chat_usage, facts, telemetry_of, test_producer, usage_of, KEY, ORG, REQUEST,
};

fn final_of(
    facts: &AdmissionFacts,
    attempt: u16,
    usage: Option<&AttemptUsage>,
    billed: &[u16],
) -> UsageRecord {
    let built = usage_record(&test_producer(), facts, attempt, usage, true, billed).unwrap();
    usage_of(&built.built.body)
}

/// The crate's cost of `meters` at the price list `idx` of `facts`.
fn crate_cost(facts: &AdmissionFacts, idx: usize, meters: &[MeterLine]) -> (i64, u64) {
    let prices = &facts.allowed.admission.prices[idx];
    let lines: Vec<i64> = meters
        .iter()
        .map(|line| {
            let price = prices.iter().find(|p| p.meter == line.meter).unwrap();
            money::line_gross_nano(line.qty, price.price_per_m_nano as i64).unwrap()
        })
        .collect();
    let gross = money::gross_nano(&lines).unwrap();
    (gross, money::cost_micro(gross).unwrap())
}

#[test]
fn a_billed_final_conforms_and_carries_the_admission_verbatim() {
    let facts = facts(2, 0, Tier::Headroom);
    let usage = chat_usage(1_234, 567);
    let record = final_of(&facts, 0, Some(&usage), &[0]);
    let header = &record.header;
    assert_eq!(header.org_id.0, ORG);
    assert_eq!(header.partition_key, ORG.to_string());
    // The header carries microseconds; the producer clock can be finer (nanoseconds on Linux).
    assert_eq!(
        header.occurred_at.0.as_microsecond(),
        usage.occurred_at.0.as_microsecond()
    );
    let payload = &record.payload;
    assert_eq!(payload.request_id.0, REQUEST);
    assert_eq!(payload.attempt, 0);
    assert_eq!(payload.dp, "dp1");
    assert_eq!(payload.api_key_id.map(|id| id.0), Some(KEY));
    assert_eq!(payload.model_id, "org/canonical-model");
    assert_eq!(payload.provider_id.as_deref(), Some("prov-0"));
    assert_eq!(payload.catalog_version, 7);
    assert_eq!(payload.status, UsageStatus::Ok);
    assert_eq!(payload.meters, usage.meters);
    let admission = &payload.admission;
    assert_eq!(admission.path, AdmissionPath::Admitted);
    assert_eq!(admission.tier, Tier::Headroom);
    assert!(admission.is_final);
    assert_eq!(admission.billed_attempts, Some(vec![0]));
    assert_eq!(admission.est_micro, 2_000);
    assert_eq!(admission.reserved_attempt, None);
    assert_eq!(admission.scopes, facts.allowed.admission.scopes);
    assert_eq!(admission.holder, None);
}

#[test]
fn the_cost_is_the_crate_function_at_the_attempts_own_candidate_prices() {
    let facts = facts(3, 0, Tier::Headroom);
    let usage = chat_usage(1_234, 567);
    for attempt in 0..3u16 {
        let record = final_of(&facts, attempt, Some(&usage), &[attempt]);
        let (gross, cost) = crate_cost(&facts, usize::from(attempt), &usage.meters);
        assert_eq!(record.payload.gross_nano, gross, "attempt {attempt}");
        assert_eq!(
            record.payload.admission.cost_micro, cost,
            "attempt {attempt}"
        );
        assert!(record.payload.admission_cost_matches());
        assert_eq!(
            record.payload.provider_id.as_deref(),
            Some(format!("prov-{attempt}").as_str())
        );
    }
    // Line rounding is the crate's: 1,234 tokens at 100,000,001 nano per million is
    // 123,400.001234 nano, booked as 123,401.
    let (gross, _) = crate_cost(&facts, 0, &chat_usage(1_234, 0).meters);
    assert_eq!(gross, 123_401);
}

#[test]
fn a_later_attempt_carries_no_estimate_and_names_the_reserved_attempt() {
    let facts = facts(3, 4, Tier::Headroom);
    let usage = chat_usage(10, 10);
    let first = final_of(&facts, 4, Some(&usage), &[4]);
    assert_eq!(first.payload.admission.est_micro, 2_000);
    assert_eq!(first.payload.admission.reserved_attempt, None);
    let later = final_of(&facts, 6, Some(&usage), &[6]);
    assert_eq!(later.payload.attempt, 6);
    assert_eq!(later.payload.admission.est_micro, 0);
    assert_eq!(later.payload.admission.reserved_attempt, Some(4));
    assert_eq!(later.payload.provider_id.as_deref(), Some("prov-2"));
    // An attempt outside the route is refused.
    let error = usage_record(&test_producer(), &facts, 7, Some(&usage), true, &[7]).unwrap_err();
    assert_eq!(error, BuildError::Attempt);
    let error = usage_record(&test_producer(), &facts, 3, Some(&usage), true, &[3]).unwrap_err();
    assert_eq!(error, BuildError::Attempt);
}

#[test]
fn a_plain_record_lists_no_billed_attempts() {
    let facts = facts(2, 0, Tier::Headroom);
    let built = usage_record(
        &test_producer(),
        &facts,
        0,
        Some(&chat_usage(5, 5)),
        false,
        &[0],
    )
    .unwrap();
    let record = usage_of(&built.built.body);
    assert!(!record.payload.admission.is_final);
    assert_eq!(record.payload.admission.billed_attempts, None);
    assert!(!built.built.is_final);
}

#[test]
fn a_not_billed_final_has_no_meters_no_cost_and_lists_the_billed_attempts() {
    let facts = facts(3, 0, Tier::Headroom);
    let record = final_of(&facts, 2, None, &[0]);
    let payload = &record.payload;
    assert_eq!(payload.status, UsageStatus::NotBilled);
    assert_eq!(payload.outcome, Outcome::ErrorUnbilled);
    assert!(payload.meters.is_empty());
    assert_eq!(payload.gross_nano, 0);
    assert_eq!(payload.admission.cost_micro, 0);
    assert_eq!(payload.admission.billed_attempts, Some(vec![0]));
    assert_eq!(payload.admission.est_micro, 0);
    assert_eq!(payload.admission.reserved_attempt, Some(0));
    // With no measured usage the model is the candidate's upstream name, never the caller's.
    assert_eq!(payload.model_id, "upstream-model");
    // An orphan: the first attempt, nothing billed.
    let orphan = final_of(&facts, 0, None, &[]);
    assert_eq!(orphan.payload.admission.billed_attempts, Some(vec![]));
    assert_eq!(orphan.payload.admission.est_micro, 2_000);
}

#[test]
fn the_topic_follows_the_admission_tier() {
    for (tier, destination) in [
        (Tier::Near, Destination::UsagePriority),
        (Tier::Headroom, Destination::Usage),
        (Tier::Unmetered, Destination::Usage),
    ] {
        let facts = facts(1, 0, tier);
        let built = usage_record(
            &test_producer(),
            &facts,
            0,
            Some(&chat_usage(1, 1)),
            true,
            &[0],
        )
        .unwrap();
        assert_eq!(built.built.destination, destination, "{tier:?}");
        assert_eq!(usage_of(&built.built.body).payload.admission.tier, tier);
    }
}

#[test]
fn a_holder_and_a_receipt_are_copied_verbatim_and_the_partition_key_stays_the_org() {
    let mut facts = facts(1, 0, Tier::Headroom);
    facts.allowed.admission.holder = Some("dp2:3".into());
    let receipt = cloud_platform_events::v3::Receipt {
        kid: "k1".into(),
        alg: cloud_platform_events::registry::SigAlg::Ed25519,
        sig: "c2lnbmF0dXJl".into(),
        org_id: ORG.into(),
        key_id: KEY.into(),
        host_id: "api-1".into(),
        key_epoch: 3,
        issued_at: now(),
        exp: now(),
    };
    facts.allowed.receipt = Some(receipt.clone());
    let record = final_of(&facts, 0, Some(&chat_usage(1, 1)), &[0]);
    assert_eq!(record.payload.admission.holder.as_deref(), Some("dp2:3"));
    assert_eq!(
        record.payload.receipt.as_ref().map(|r| &r.kid),
        Some(&receipt.kid)
    );
    // Leases are off: a shard holder does not shard the partition key.
    assert_eq!(record.header.partition_key, ORG.to_string());
}

#[test]
fn a_meter_with_no_admitted_price_is_sent_left_out_of_the_gross_and_reported() {
    let facts = facts(1, 0, Tier::Headroom);
    let mut usage = chat_usage(100, 0);
    usage.meters.push(MeterLine {
        meter: Meter::CacheWriteTokens,
        qty: 50,
        unit: MeterUnit::Token,
    });
    assert_eq!(UNPRICED_METER_POLICY, UnpricedMeterPolicy::Publish);
    let built = usage_record(&test_producer(), &facts, 0, Some(&usage), true, &[0]).unwrap();
    assert_eq!(built.unpriced, vec![Meter::CacheWriteTokens]);
    let record = usage_of(&built.built.body);
    // The line is sent with its quantity; the producer gross covers the priced lines only,
    // and the cost is the crate's function of that gross (no reason 11). A token-family
    // meter is never floored at the estimate: a cache-write or cache-hit chat whose admit
    // answer lacks the cache price does not report the whole reservation.
    assert_eq!(record.payload.meters, usage.meters);
    let (gross, cost) = crate_cost(&facts, 0, &usage.meters[..2]);
    assert!(cost < facts.allowed.admission.est_micro);
    assert_eq!(record.payload.gross_nano, gross);
    assert_eq!(record.payload.admission.cost_micro, cost);
    assert!(record.payload.admission_cost_matches());
    let mut no_cache_price = crate::usage_sink::test_support::facts(1, 0, Tier::Headroom);
    no_cache_price.allowed.admission.prices[0].retain(|p| p.meter != Meter::CachedInputTokens);
    let mut hit = chat_usage(100, 5);
    hit.meters.push(MeterLine {
        meter: Meter::CachedInputTokens,
        qty: 80,
        unit: MeterUnit::Token,
    });
    let built = usage_record(&test_producer(), &no_cache_price, 0, Some(&hit), true, &[0]).unwrap();
    assert_eq!(built.unpriced, vec![Meter::CachedInputTokens]);
    let (priced, _) = crate_cost(&no_cache_price, 0, &hit.meters[..2]);
    assert_eq!(usage_of(&built.built.body).payload.gross_nano, priced);
    // A line with no quantity is never reported.
    usage.meters[2].qty = 0;
    let built = usage_record(&test_producer(), &facts, 0, Some(&usage), true, &[0]).unwrap();
    assert!(built.unpriced.is_empty());
    // The other policy builds no record.
    let mut usage = chat_usage(100, 0);
    usage.meters.push(MeterLine {
        meter: Meter::CacheWriteTokens,
        qty: 50,
        unit: MeterUnit::Token,
    });
    assert_eq!(
        unpriced_meter(
            &usage.meters,
            &facts.allowed.admission.prices[0],
            UnpricedMeterPolicy::Refuse
        ),
        Err(BuildError::UnpricedMeter(vec![Meter::CacheWriteTokens]))
    );
}

/// An image or audio line is sent with its quantity whether or not the admit answer priced it:
/// unpriced it is reported at the admitted estimate and counted, priced it is in the sum.
#[test]
fn an_image_and_an_audio_line_are_sent_priced_or_floored_at_the_estimate() {
    let unpriced = facts(1, 0, Tier::Headroom);
    let est_micro = unpriced.allowed.admission.est_micro;
    let mut priced = facts(1, 0, Tier::Headroom);
    // Prices that put one image above the estimate and ten seconds of audio below it.
    for (meter, price_per_m_nano) in [
        (Meter::Images, 100_000_000_000_000),
        (Meter::AudioSeconds, 1_000_000),
    ] {
        priced.allowed.admission.prices[0].push(cloud_platform_events::admit::MeterPrice {
            meter,
            price_per_m_nano,
        });
    }
    let measured = |meter, qty, unit| AttemptUsage {
        meters: vec![MeterLine { meter, qty, unit }],
        ..chat_usage(0, 0)
    };
    for (meter, qty, unit) in [
        (Meter::Images, 1, MeterUnit::Image),
        (Meter::AudioSeconds, 10, MeterUnit::Second),
    ] {
        let usage = measured(meter, qty, unit);
        let built = usage_record(&test_producer(), &unpriced, 0, Some(&usage), true, &[0]).unwrap();
        assert_eq!(built.unpriced, vec![meter]);
        let record = usage_of(&built.built.body);
        assert_eq!(record.payload.meters, usage.meters);
        assert_eq!(record.payload.admission.cost_micro, est_micro, "{meter:?}");

        let built = usage_record(&test_producer(), &priced, 0, Some(&usage), true, &[0]).unwrap();
        assert!(built.unpriced.is_empty());
        let record = usage_of(&built.built.body);
        let (gross, _) = crate_cost(&priced, 0, &usage.meters);
        assert_eq!(record.payload.gross_nano, gross, "{meter:?}");
        assert_eq!(
            record.payload.admission.cost_micro,
            money::cost_micro(gross).unwrap()
        );
    }
    // The priced line is the whole cost, above or below the estimate.
    assert!(
        crate_cost(
            &priced,
            0,
            &measured(Meter::Images, 1, MeterUnit::Image).meters
        )
        .1 > est_micro
    );
    assert!(
        crate_cost(
            &priced,
            0,
            &measured(Meter::AudioSeconds, 10, MeterUnit::Second).meters
        )
        .1 < est_micro
    );
}

#[test]
fn a_record_outside_the_manifest_is_not_built() {
    let mut too_many = facts(1, 0, Tier::Headroom);
    too_many.allowed.admission.scopes = (0..33)
        .map(|window_id| ScopeRef {
            kind: cloud_platform_events::registry::ScopeKind::ORG,
            id: ORG.into(),
            window_id,
        })
        .collect();
    let error = usage_record(
        &test_producer(),
        &too_many,
        0,
        Some(&chat_usage(1, 1)),
        true,
        &[0],
    )
    .unwrap_err();
    assert!(
        matches!(&error, BuildError::Manifest(path) if path.starts_with("payload.admission.scopes:")),
        "{error:?}"
    );

    let facts = facts(1, 0, Tier::Headroom);
    let mut spaced = chat_usage(1, 1);
    spaced.model_id = "a model".into();
    let error = usage_record(&test_producer(), &facts, 0, Some(&spaced), true, &[0]).unwrap_err();
    assert!(
        matches!(&error, BuildError::Manifest(path) if path.starts_with("payload.model_id:")),
        "{error:?}"
    );
}

#[test]
fn telemetry_conforms_and_carries_the_answer_and_the_final() {
    let mut facts = facts(2, 0, Tier::Near);
    let usage = chat_usage(10, 20);
    let last = final_of(&facts, 1, Some(&usage), &[1]);
    let built = telemetry_record(&test_producer(), &facts, 1, 200, &last).unwrap();
    assert_eq!(built.destination, Destination::Telemetry);
    assert!(!built.usage);
    let record = telemetry_of(&built.body);
    assert_eq!(record.header.partition_key, REQUEST.to_string());
    assert_eq!(record.header.org_id.0, ORG);
    let payload = &record.payload;
    assert_eq!(payload.request_id.0, REQUEST);
    assert_eq!(payload.attempt, Some(1));
    assert_eq!(payload.http_status, 200);
    assert_eq!(payload.error_type, ErrorType::None);
    assert_eq!(payload.admit_status, AdmitStatus::Ok);
    assert_eq!(payload.tier, Some(Tier::Near));
    assert_eq!(payload.ttft_ms, Some(120));
    assert_eq!(payload.meters.as_deref(), Some(usage.meters.as_slice()));

    facts.allowed.decision = cloud_platform_events::admit::Decision::DegradedAllow;
    let orphan = final_of(&facts, 0, None, &[]);
    let record = telemetry_of(
        &telemetry_record(&test_producer(), &facts, 0, 502, &orphan)
            .unwrap()
            .body,
    );
    assert_eq!(record.payload.admit_status, AdmitStatus::Degraded);
    assert_eq!(record.payload.error_type, ErrorType::UpstreamError);
    assert_eq!(record.payload.meters, None);
}

#[test]
fn meters_follow_the_ledger_reading_of_each_kind_of_work() {
    use crate::usage::{
        BillingIdentity, CacheWriteBilling, InferenceType, RecordUsageServiceRequest,
    };
    let base = |kind| {
        RecordUsageServiceRequest::base(
            BillingIdentity {
                organization_id: ORG,
                workspace_id: ORG,
                api_key_id: KEY,
                model_id: ORG,
            },
            kind,
        )
    };
    let line = |meter, qty, unit| MeterLine { meter, qty, unit };
    let at = now();
    // Text: cache reads and writes are subsets of the input count.
    let chat = RecordUsageServiceRequest {
        input_tokens: 100,
        output_tokens: 7,
        cache_read_tokens: 30,
        cache_write: Some(CacheWriteBilling {
            tokens: 20,
            cost_per_token: 999,
        }),
        profiled_cache_write_tokens: 5,
        ..base(InferenceType::ChatCompletionStream)
    };
    assert_eq!(
        AttemptUsage::from_request(&chat, "m", at).meters,
        vec![
            line(Meter::InputTokens, 45, MeterUnit::Token),
            line(Meter::OutputTokens, 7, MeterUnit::Token),
            line(Meter::CachedInputTokens, 30, MeterUnit::Token),
            line(Meter::CacheWriteTokens, 25, MeterUnit::Token),
        ]
    );
    // Reported subsets larger than the input never make a negative line.
    let odd = RecordUsageServiceRequest {
        input_tokens: 10,
        cache_read_tokens: 40,
        ..base(InferenceType::ChatCompletion)
    };
    assert_eq!(
        AttemptUsage::from_request(&odd, "m", at).meters[..1],
        [line(Meter::InputTokens, 0, MeterUnit::Token)]
    );
    for kind in [
        InferenceType::Embedding,
        InferenceType::Rerank,
        InferenceType::Score,
        InferenceType::PrivacyClassify,
    ] {
        let request = RecordUsageServiceRequest {
            input_tokens: 12,
            output_tokens: 99,
            ..base(kind)
        };
        assert_eq!(
            AttemptUsage::from_request(&request, "m", at).meters,
            vec![line(Meter::InputTokens, 12, MeterUnit::Token)],
            "{kind:?}"
        );
    }
    let image = RecordUsageServiceRequest {
        image_count: Some(3),
        ..base(InferenceType::ImageEdit)
    };
    assert_eq!(
        AttemptUsage::from_request(&image, "m", at).meters,
        vec![line(Meter::Images, 3, MeterUnit::Image)]
    );
    let audio = RecordUsageServiceRequest {
        input_tokens: 61,
        ..base(InferenceType::AudioTranscription)
    };
    assert_eq!(
        AttemptUsage::from_request(&audio, "m", at).meters,
        vec![line(Meter::AudioSeconds, 61, MeterUnit::Second)]
    );
    // A client disconnect is billed as cancelled by the client.
    let cut = RecordUsageServiceRequest {
        input_tokens: 5,
        stop_reason: Some(crate::usage::StopReason::ClientDisconnect),
        ..base(InferenceType::ChatCompletionStream)
    };
    let usage = AttemptUsage::from_request(&cut, "m", at);
    assert_eq!(usage.status, UsageStatus::ClientCancelled);
    assert_eq!(usage.outcome, Outcome::AbortedClient);
}

#[test]
fn no_provider_text_or_id_reaches_a_record() {
    use crate::usage::{BillingIdentity, InferenceType, RecordUsageServiceRequest};
    const MARKER: &str = "ZDRCANARYrecordmarker";
    let request = RecordUsageServiceRequest {
        input_tokens: 5,
        output_tokens: 5,
        provider_request_id: Some(format!("chatcmpl-{MARKER}")),
        provider_service_tier: Some(MARKER.into()),
        stop_reason: Some(crate::usage::StopReason::Other(MARKER.into())),
        ..RecordUsageServiceRequest::base(
            BillingIdentity {
                organization_id: ORG,
                workspace_id: ORG,
                api_key_id: KEY,
                model_id: ORG,
            },
            InferenceType::ChatCompletion,
        )
    };
    let usage = AttemptUsage::from_request(&request, "org/model", now());
    let facts = facts(1, 0, Tier::Headroom);
    let built = usage_record(&test_producer(), &facts, 0, Some(&usage), true, &[0]).unwrap();
    assert!(!built.built.body.contains(MARKER));
    let record = usage_of(&built.built.body);
    let telemetry = telemetry_record(&test_producer(), &facts, 0, 200, &record).unwrap();
    assert!(!telemetry.body.contains(MARKER));
    let flat = bi_request_record(&test_producer(), &facts, 0, 200, &record).unwrap();
    assert!(!flat.body.contains(MARKER));
}

/// Every field of a `bi_request` is an id, an enum, a number, a timestamp or a catalog name:
/// no free text (the manifest charsets bound it), and the record has no header or payload.
#[test]
fn bi_request_is_flat_and_carries_only_ids_enums_and_numbers() {
    let facts = facts(2, 0, Tier::Near);
    let usage = chat_usage(10, 20);
    let last = final_of(&facts, 1, Some(&usage), &[1]);
    let built = bi_request_record(&test_producer(), &facts, 1, 200, &last).unwrap();
    assert_eq!(built.destination, Destination::Telemetry);
    assert!(!built.usage);
    let value: serde_json::Value = serde_json::from_str(&built.body).unwrap();
    let object = value.as_object().unwrap();
    assert!(!object.contains_key("header") && !object.contains_key("payload"));
    let allowed = [
        "event_type",
        "schema_version",
        "event_id",
        "occurred_at",
        "org_id",
        "env",
        "producer",
        "request_id",
        "attempt",
        "dp",
        "api_key_id",
        "workspace_id",
        "product",
        "model_id",
        "admit_status",
        "http_status",
        "error_type",
        "tier",
        "ttft_ms",
        "duration_ms",
        "queue_ms",
        "meters",
        "cache",
    ];
    for key in object.keys() {
        assert!(allowed.contains(&key.as_str()), "unexpected field {key}");
    }
    let flat = bi_request_of(&built.body);
    assert_eq!(flat.org_id.0, ORG);
    assert_eq!(flat.request_id.0, REQUEST);
    // The same request and attempt give the same event id.
    let again = bi_request_record(&test_producer(), &facts, 1, 200, &last).unwrap();
    assert_eq!(bi_request_of(&again.body).event_id, flat.event_id);
}

/// An external report's record also has top-level keys equal to its header's.
#[test]
fn an_external_report_record_has_top_level_keys_equal_to_the_header() {
    let producer = test_producer().with_report_dp("report").unwrap();
    let built = external_report_record(
        &producer,
        ExternalReport {
            org_id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            api_key_id: Uuid::new_v4(),
            request_id: Uuid::new_v4(),
            product: facts(1, 0, Tier::Headroom).product,
            model_id: "model".to_string(),
            meters: vec![MeterLine {
                meter: Meter::InputTokens,
                qty: 1,
                unit: MeterUnit::Token,
            }],
            provider_discount_bp: None,
        },
    )
    .unwrap();
    assert!(usage_of(&built.body).keys_match());
}

/// A usage record carries top-level `occurred_at` and `org_id` equal to its header's, on
/// every path that builds one. `usage_record` is `usage_record_floored` with the default
/// floor, so the floored builder is covered through it.
#[test]
fn usage_records_carry_top_level_keys_equal_to_the_header() {
    let facts = facts(1, 0, Tier::Headroom);
    let usage = chat_usage(1, 1);
    let built = usage_record(&test_producer(), &facts, 0, Some(&usage), true, &[0]).unwrap();
    let value: serde_json::Value = serde_json::from_str(&built.built.body).unwrap();
    assert_eq!(value["org_id"], value["header"]["org_id"]);
    assert_eq!(value["occurred_at"], value["header"]["occurred_at"]);
    assert!(usage_of(&built.built.body).keys_match());
    let unbilled = usage_record(&test_producer(), &facts, 0, None, true, &[]).unwrap();
    let value: serde_json::Value = serde_json::from_str(&unbilled.built.body).unwrap();
    assert_eq!(value["org_id"], value["header"]["org_id"]);
    assert_eq!(value["occurred_at"], value["header"]["occurred_at"]);
}

#[test]
fn a_producer_value_outside_the_manifest_is_named_and_never_echoed() {
    let error = Producer::new("prod", "api-1", "api-1", "not-a-build").unwrap_err();
    assert_eq!(error, "USAGE_EVENTS_BUILD is not a valid producer value");
    let error = Producer::new("prod", "10.0.0.1 host", "api-1", &"a".repeat(40)).unwrap_err();
    assert_eq!(error, "USAGE_EVENTS_HOST_ID is not a valid producer value");
    let error = Producer::new("production", "api-1", "api-1", &"a".repeat(40)).unwrap_err();
    assert!(error.starts_with("USAGE_EVENTS_ENV"), "{error}");
    let producer = Producer::new("prod", "api-1", "api-1", &"a".repeat(40)).unwrap();
    assert!(producer.incarnation().starts_with("api-1:"));
}

/// The companion key follows the spec's rule (UUIDv5 under `NS_COMPANION` of the lower-case
/// request id and the kind).
#[test]
fn the_companion_key_follows_the_rule() {
    let expected = Uuid::new_v5(
        &Uuid::parse_str("3f7c1e86-5a2d-4b90-9c3e-6d1a8b4f2e07").unwrap(),
        format!("{}:auto_redact_classify", REQUEST.hyphenated()).as_bytes(),
    );
    assert_eq!(
        companion_request_id(REQUEST, CompanionKind::AutoRedactClassify),
        expected
    );
}

/// P9: a request admitted at attempt 1 (a client re-admit) gets its companion at attempt 1,
/// a key of its own, unadmitted, final, with no producer price.
#[test]
fn a_companion_is_at_the_admitted_attempt_and_never_touches_the_reservation() {
    let facts = facts(1, 1, Tier::Near);
    let meters = vec![MeterLine {
        meter: Meter::InputTokens,
        qty: 42,
        unit: MeterUnit::Token,
    }];
    let built = companion_record(
        &test_producer(),
        &facts,
        CompanionKind::AutoRedactClassify,
        "openai/privacy-filter",
        meters.clone(),
    )
    .unwrap();
    let record = usage_of(&built.body);
    assert!(record.keys_match());
    let payload = &record.payload;
    assert_eq!(
        payload.request_id.0,
        companion_request_id(REQUEST, CompanionKind::AutoRedactClassify)
    );
    assert_eq!(payload.attempt, 1);
    assert_eq!(payload.model_id, "openai/privacy-filter");
    assert_eq!(payload.meters, meters);
    assert_eq!(payload.gross_nano, 0);
    let admission = &payload.admission;
    assert_eq!(admission.path, AdmissionPath::Unadmitted);
    assert_eq!(admission.tier, Tier::Near);
    assert!(admission.is_final);
    assert_eq!(admission.billed_attempts, Some(vec![1]));
    assert_eq!((admission.est_micro, admission.cost_micro), (0, 0));
    assert!(admission.scopes.is_empty());
    assert_eq!(admission.reserved_attempt, None);
    assert_eq!(built.destination, Destination::UsagePriority);
}

#[test]
fn served_candidate_is_the_unambiguous_match_or_candidate_0_with_a_reason() {
    use cloud_platform_events::ServedProviderType as Ty;
    use CandidateFallback::*;
    let single = facts(1, 0, Tier::Headroom);
    let mut facts = facts(3, 0, Tier::Headroom);
    let allowed = &mut facts.allowed;
    allowed.route[2].provider_type = Ty::Chutes;
    assert_eq!(served_candidate(allowed, Some(Ty::Vllm)), (0, None));
    // Two Chutes candidates priced differently, a type the route lacks, no type reported.
    assert_eq!(
        served_candidate(allowed, Some(Ty::Chutes)),
        (0, Some(Ambiguous))
    );
    assert_eq!(
        served_candidate(allowed, Some(Ty::External)),
        (0, Some(NoMatch))
    );
    assert_eq!(served_candidate(allowed, None), (0, Some(NoServedType)));
    // Priced alike, they are equivalent: the first is taken.
    allowed.route[2].price_idx = 1;
    assert_eq!(served_candidate(allowed, Some(Ty::Chutes)), (1, None));
    // Every candidate priced alike: no served type is needed.
    assert_eq!(served_candidate(&single.allowed, None), (0, None));
}
