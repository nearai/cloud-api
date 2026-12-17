//! A request's attempts and its one final, driven as a route and a dispatch loop drive them.

use std::time::Duration;

use cloud_platform_events::registry::{Tier, UsageStatus};
use cloud_platform_events::v3::UsageRecord;

use super::*;
use crate::usage_sink::test_support::{
    bi_request_of, candidate_type, chat_usage, facts, install_sink, telemetry_of, usage_of,
    ESTIMATE,
};
use crate::usage_sink::{
    Destination, MemorySink, METRIC_ATTEMPT_MISMATCH, METRIC_SERVED_CANDIDATE_FALLBACK,
};

/// The usage records published to `sink` so far, once `count` have arrived.
async fn usage_records(sink: &MemorySink, count: usize) -> Vec<UsageRecord> {
    for _ in 0..200 {
        let mut records: Vec<String> = sink.sent_to(Destination::Usage);
        records.extend(sink.sent_to(Destination::UsagePriority));
        if records.len() >= count {
            let mut records: Vec<UsageRecord> = records.iter().map(|b| usage_of(b)).collect();
            records.sort_by_key(|r| r.payload.attempt);
            return records;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("expected {count} usage records");
}

/// The `bi_request` bodies sent to the telemetry destination.
fn is_bi_request(body: &str) -> bool {
    body.contains("\"event_type\":\"bi_request\"")
}

async fn telemetry_count(sink: &MemorySink, count: usize) -> Vec<String> {
    for _ in 0..200 {
        let sent: Vec<String> = sink
            .sent_to(Destination::Telemetry)
            .into_iter()
            .filter(|body| !is_bi_request(body))
            .collect();
        if sent.len() >= count {
            return sent;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("expected {count} telemetry records");
}

/// Publishes what `record` returned, as the recorder does.
async fn publish(router: &Arc<UsageSinkRouter>, records: Vec<Built>) {
    router.publish_all(&records).await.unwrap();
}

#[tokio::test]
async fn a_request_no_loop_reports_is_one_attempt_whose_usage_is_its_final() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(2, 0, Tier::Headroom));
    let records = usage
        .record(chat_usage(10, 5), Some(candidate_type(0)))
        .unwrap();
    assert_eq!(records.len(), 1);
    assert!(records[0].is_final);
    publish(&installed.router, records).await;
    // The final is taken: nothing more is billed for this request.
    assert!(matches!(
        usage.record(chat_usage(1, 1), None),
        Err(RecordError::Closed)
    ));
    usage.set_http_status(200);
    drop(usage);
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published.len(), 1);
    let admission = &published[0].payload.admission;
    assert_eq!(published[0].payload.attempt, 0);
    assert!(admission.is_final);
    assert_eq!(admission.billed_attempts, Some(vec![0]));
    let telemetry = telemetry_count(&installed.sink, 1).await;
    let telemetry = telemetry_of(&telemetry[0]);
    assert_eq!(telemetry.payload.http_status, 200);
    assert_eq!(telemetry.payload.attempt, Some(0));
    // One bi_request per admitted request, with the telemetry record's values.
    crate::detached::join().await;
    let sent = installed.sink.sent_to(Destination::Telemetry);
    let flat: Vec<&String> = sent.iter().filter(|body| is_bi_request(body)).collect();
    assert_eq!(flat.len(), 1);
    let flat = bi_request_of(flat[0]);
    let payload = &telemetry.payload;
    assert_eq!(flat.org_id, telemetry.header.org_id);
    assert_eq!(flat.env, telemetry.header.env);
    assert_eq!(flat.request_id, payload.request_id);
    assert_eq!(flat.attempt, payload.attempt);
    assert_eq!(flat.dp, payload.dp);
    assert_eq!(flat.api_key_id, payload.api_key_id);
    assert_eq!(flat.workspace_id, payload.workspace_id);
    assert_eq!(flat.product, payload.product);
    assert_eq!(flat.model_id, payload.model_id);
    assert_eq!(flat.admit_status, payload.admit_status);
    assert_eq!(flat.http_status, payload.http_status);
    assert_eq!(flat.error_type, payload.error_type);
    assert_eq!(flat.tier, payload.tier);
    assert_eq!(flat.duration_ms, payload.duration_ms);
    // `occurred_at` is a separate `now()` call per record, so it is only checked to be close.
    let gap_micros = (flat.occurred_at.0.as_microsecond()
        - telemetry.header.occurred_at.0.as_microsecond())
    .abs();
    assert!(gap_micros <= 1_000_000, "occurred_at gap {gap_micros}us");
    assert_eq!(flat.ttft_ms, payload.ttft_ms);
    assert_eq!(flat.queue_ms, payload.queue_ms);
    assert_eq!(flat.meters, payload.meters);
    assert_eq!(flat.cache, payload.cache);
    // Nothing else was published: usage, telemetry and bi_request.
    assert_eq!(installed.sink.sent().len(), 3);
}

/// The usage of a request no dispatch loop reports, served by the provider type `served`,
/// as published.
async fn served_record(
    route: u32,
    served: Option<cloud_platform_events::ServedProviderType>,
) -> UsageRecord {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(route, 0, Tier::Headroom));
    publish(
        &installed.router,
        usage
            .record(chat_usage(4_000_000, 9_000_000), served)
            .unwrap(),
    )
    .await;
    usage_records(&installed.sink, 1).await.remove(0)
}

#[tokio::test]
async fn a_request_no_loop_reports_is_priced_at_the_candidate_that_served_it() {
    // The pool failed over to candidate 1's provider: the request is still attempt a0, but
    // its provider and price are candidate 1's, the same as a loop-reported attempt 1.
    let served = served_record(3, Some(candidate_type(1))).await;
    assert_eq!(served.payload.attempt, 0);
    assert_eq!(served.payload.provider_id.as_deref(), Some("prov-1"));
    assert_eq!(served.payload.admission.est_micro, 2_000);
    assert_eq!(served.payload.admission.reserved_attempt, None);

    let installed = install_sink(1);
    let looped = RequestUsage::new(installed.router.clone(), facts(3, 0, Tier::Headroom));
    looped.attempt_started(1);
    looped
        .record(chat_usage(4_000_000, 9_000_000), None)
        .unwrap();
    looped.request_finished();
    let looped = usage_records(&installed.sink, 1).await.remove(0);
    assert_eq!(looped.payload.provider_id.as_deref(), Some("prov-1"));
    assert_eq!(served.payload.gross_nano, looped.payload.gross_nano);
    drop(installed);

    let first = served_record(3, Some(candidate_type(0))).await;
    assert_eq!(first.payload.provider_id.as_deref(), Some("prov-0"));
    assert_ne!(first.payload.gross_nano, served.payload.gross_nano);
}

#[tokio::test]
async fn usage_whose_serving_candidate_is_unknown_is_billed_at_candidate_0_and_counted() {
    // Served by a provider type the route does not name: billed as usual, at candidate 0.
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(2, 0, Tier::Headroom));
    let records = usage
        .record(chat_usage(4_000_000, 9_000_000), Some(candidate_type(3)))
        .unwrap();
    publish(&installed.router, records).await;
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published[0].payload.status, UsageStatus::Ok);
    assert_eq!(published[0].payload.provider_id.as_deref(), Some("prov-0"));
    let fallbacks: Vec<_> = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_SERVED_CANDIDATE_FALLBACK)
        .collect();
    assert_eq!(fallbacks.len(), 1);
    assert_eq!(fallbacks[0].tags, vec!["reason:no_match".to_string()]);
}

#[tokio::test]
async fn a_request_that_ends_with_no_usage_emits_a_not_billed_final() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(2, 0, Tier::Headroom));
    usage.set_http_status(502);
    drop(usage);
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published.len(), 1);
    let payload = &published[0].payload;
    assert_eq!(payload.attempt, 0);
    assert_eq!(payload.status, UsageStatus::NotBilled);
    assert!(payload.meters.is_empty());
    assert_eq!(payload.admission.billed_attempts, Some(vec![]));
    assert_eq!(payload.admission.est_micro, 2_000);
    let telemetry = telemetry_of(&telemetry_count(&installed.sink, 1).await[0]);
    assert_eq!(telemetry.payload.http_status, 502);
}

#[tokio::test]
async fn failover_bills_only_the_attempt_the_upstream_billed() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(3, 2, Tier::Headroom));
    // Candidate 0 fails before any byte; candidate 1 serves.
    usage.attempt_started(2);
    usage.attempt_finished(AttemptOutcome {
        attempt: 2,
        billed: false,
    });
    usage.attempt_started(3);
    assert!(usage.record(chat_usage(40, 9), None).unwrap().is_empty());
    usage.attempt_finished(AttemptOutcome {
        attempt: 3,
        billed: true,
    });
    usage.request_finished();
    let published = usage_records(&installed.sink, 1).await;
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
    let payload = &published[0].payload;
    assert_eq!(payload.attempt, 3);
    assert_eq!(payload.provider_id.as_deref(), Some("prov-1"));
    assert!(payload.admission.is_final);
    assert_eq!(payload.admission.billed_attempts, Some(vec![3]));
    assert_eq!(payload.admission.est_micro, 0);
    assert_eq!(payload.admission.reserved_attempt, Some(2));
    // Ending the request again, or dropping it, publishes nothing more.
    usage.request_finished();
    drop(usage);
    telemetry_count(&installed.sink, 1).await;
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
}

#[tokio::test]
async fn a_switch_after_a_billed_attempt_bills_both_with_one_final() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(3, 0, Tier::Headroom));
    usage.attempt_started(0);
    usage.record(chat_usage(100, 3), None).unwrap();
    usage.attempt_finished(AttemptOutcome {
        attempt: 0,
        billed: true,
    });
    usage.attempt_started(1);
    usage.record(chat_usage(100, 50), None).unwrap();
    usage.attempt_finished(AttemptOutcome {
        attempt: 1,
        billed: true,
    });
    usage.request_finished();
    let published = usage_records(&installed.sink, 2).await;
    assert_eq!(published.len(), 2);
    let (first, last) = (&published[0].payload, &published[1].payload);
    assert_eq!(first.attempt, 0);
    assert!(!first.admission.is_final);
    assert_eq!(first.admission.billed_attempts, None);
    assert_eq!(first.admission.est_micro, 2_000);
    assert_eq!(last.attempt, 1);
    assert!(last.admission.is_final);
    assert_eq!(last.admission.billed_attempts, Some(vec![0, 1]));
    assert_eq!(last.admission.est_micro, 0);
    assert_eq!(last.admission.reserved_attempt, Some(0));
}

/// The reservation is the request's: two billed attempts that each carry an unpriced
/// extra-dimension line are floored once, so the request books the estimate once.
#[tokio::test]
async fn two_billed_attempts_with_unpriced_lines_are_floored_at_the_estimate_once() {
    use cloud_platform_events::registry::{Meter, MeterUnit};
    let installed = install_sink(1);
    let facts = facts(3, 0, Tier::Headroom);
    let est_nano = i64::try_from(facts.allowed.admission.est_micro).unwrap() * 1000;
    let usage = RequestUsage::new(installed.router.clone(), facts);
    for attempt in 0..2 {
        let mut measured = chat_usage(0, 0);
        measured.meters = vec![cloud_platform_events::v3::MeterLine {
            meter: Meter::AudioSeconds,
            qty: 10,
            unit: MeterUnit::Second,
        }];
        usage.attempt_started(attempt);
        usage.record(measured, None).unwrap();
        usage.attempt_finished(AttemptOutcome {
            attempt,
            billed: true,
        });
    }
    usage.request_finished();
    let published = usage_records(&installed.sink, 2).await;
    let gross: Vec<i64> = published.iter().map(|r| r.payload.gross_nano).collect();
    assert_eq!(gross, vec![est_nano, 0]);
    let cost: u64 = published
        .iter()
        .map(|r| r.payload.admission.cost_micro)
        .sum();
    assert_eq!(cost, 2_000);
}

#[tokio::test]
async fn an_unbilled_last_attempt_ends_with_a_not_billed_final_listing_the_billed_one() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(3, 0, Tier::Near));
    usage.attempt_started(0);
    usage.record(chat_usage(100, 3), None).unwrap();
    usage.attempt_finished(AttemptOutcome {
        attempt: 0,
        billed: true,
    });
    usage.attempt_started(1);
    usage.attempt_finished(AttemptOutcome {
        attempt: 1,
        billed: false,
    });
    drop(usage);
    let published = usage_records(&installed.sink, 2).await;
    // A `near` request goes to the priority topic.
    assert_eq!(installed.sink.sent_to(Destination::UsagePriority).len(), 2);
    let (billed, last) = (&published[0].payload, &published[1].payload);
    assert_eq!(billed.status, UsageStatus::Ok);
    assert!(!billed.admission.is_final);
    assert_eq!(last.attempt, 1);
    assert_eq!(last.status, UsageStatus::NotBilled);
    assert!(last.admission.is_final);
    assert_eq!(last.admission.billed_attempts, Some(vec![0]));
}

#[tokio::test]
async fn usage_after_the_request_ended_and_a_second_usage_of_an_attempt_are_refused() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(2, 0, Tier::Headroom));
    usage.attempt_started(0);
    usage.record(chat_usage(1, 1), None).unwrap();
    assert!(matches!(
        usage.record(chat_usage(1, 1), None),
        Err(RecordError::Duplicate)
    ));
    usage.request_finished();
    assert!(matches!(
        usage.record(chat_usage(1, 1), None),
        Err(RecordError::Closed)
    ));
}

#[tokio::test]
async fn an_attempt_reported_billed_without_usage_is_counted_and_not_billed() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.attempt_started(0);
    usage.attempt_finished(AttemptOutcome {
        attempt: 0,
        billed: true,
    });
    usage.request_finished();
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published[0].payload.status, UsageStatus::NotBilled);
    assert_eq!(published[0].payload.admission.billed_attempts, Some(vec![]));
    let mismatches: Vec<_> = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_ATTEMPT_MISMATCH)
        .collect();
    assert_eq!(mismatches.len(), 1);
    assert_eq!(mismatches[0].tags, vec!["reported:billed".to_string()]);
}

#[tokio::test]
async fn a_ticket_is_the_request_in_scope_and_follows_a_spawn_that_carries_it() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    assert!(ticket().is_none());
    let id = with_request_usage(Some(usage.clone()), async {
        let spawned = crate::caller_credential::spawn_with_caller_credential(async {
            ticket().map(|ticket| ticket.request_id())
        });
        spawned.await.unwrap()
    })
    .await;
    assert_eq!(id, Some(usage.request_id()));
}

#[tokio::test]
async fn an_unpriced_meter_is_published_and_counted_by_meter_and_model() {
    use cloud_platform_events::registry::{Meter, MeterUnit};
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    let mut measured = chat_usage(10, 5);
    measured.meters.push(cloud_platform_events::v3::MeterLine {
        meter: Meter::CacheWriteTokens,
        qty: 3,
        unit: MeterUnit::Token,
    });
    let records = usage.record(measured, None).unwrap();
    publish(&installed.router, records).await;
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published[0].payload.meters.len(), 3);
    let counted: Vec<_> = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == crate::usage_sink::METRIC_UNPRICED_METER)
        .map(|m| m.tags)
        .collect();
    assert_eq!(
        counted,
        vec![vec![
            "meter:cache_write_tokens".to_string(),
            "model:org/canonical-model".to_string()
        ]]
    );
}

/// A final that cannot be built is replaced by a `not_billed` one for the same attempt, so the
/// request still ends and its reservation is released; the failure is counted to page.
#[tokio::test]
async fn a_final_that_cannot_be_built_is_replaced_by_a_not_billed_final() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    let mut watch = installed.router.watch(usage.request_id());
    let mut measured = chat_usage(10, 5);
    measured.model_id = "not a catalog id".into();
    assert!(matches!(
        usage.record(measured, None),
        Err(RecordError::Build(BuildError::Manifest(_)))
    ));
    let published = usage_records(&installed.sink, 1).await;
    // The fallback final is published, but it bills nothing: it does not confirm billing.
    assert_eq!(
        watch.wait(Duration::from_secs(1)).await,
        Err(crate::usage_sink::WatchError::Failed)
    );
    assert_eq!(published.len(), 1);
    assert_eq!(published[0].payload.status, UsageStatus::NotBilled);
    assert!(published[0].payload.admission.is_final);
    assert_eq!(published[0].payload.admission.billed_attempts, Some(vec![]));
    let paged = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| {
            m.name == crate::usage_sink::METRIC_RECORD_INVALID
                && m.tags.contains(&"record:usage_final".to_string())
        })
        .count();
    assert_eq!(paged, 1);
}

fn cancelled_counts(installed: &crate::usage_sink::test_support::Installed) -> Vec<Vec<String>> {
    installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == crate::usage_sink::METRIC_CANCELLED_BILLED)
        .map(|m| m.tags)
        .collect()
}

/// A cancelled request that measured nothing is billed the estimate its admission carried,
/// as a client abort with no output, and releases its reservation through that one final.
#[tokio::test]
async fn a_cancelled_request_with_no_usage_is_billed_the_admission_estimate() {
    use cloud_platform_events::registry::{BillingBasis, Meter, Outcome};
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.set_http_status(502);
    usage.mark_dispatched();
    usage.owe_estimate(CancelKind::PreFirstByte, "catalog-model", ESTIMATE);
    // The first mark wins: a later one (the dropped stream) does not change the kind.
    usage.owe_estimate(CancelKind::MidStream, "catalog-model", ESTIMATE);
    drop(usage);
    let published = usage_records(&installed.sink, 1).await;
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
    let payload = &published[0].payload;
    assert_eq!(payload.status, UsageStatus::ClientCancelled);
    assert_eq!(payload.outcome, Outcome::AbortedClient);
    assert_eq!(payload.billing_basis, BillingBasis::InputOnly);
    assert!(payload.admission.is_final);
    assert_eq!(payload.admission.billed_attempts, Some(vec![0]));
    assert_eq!(payload.admission.est_micro, 2_000);
    // Input tokens only, priced from the admitted list: no output line, a gross above zero.
    let lines: Vec<_> = payload.meters.iter().map(|l| (l.meter, l.qty)).collect();
    assert_eq!(
        lines,
        vec![(
            Meter::InputTokens,
            crate::usage_sink::test_support::ESTIMATE
        )]
    );
    assert!(payload.gross_nano > 0);
    // The estimate is recorded under the catalog name the stream gave, not the candidate's
    // upstream name.
    assert_eq!(payload.model_id, "catalog-model");
    assert_eq!(
        cancelled_counts(&installed),
        vec![vec![
            "kind:pre_first_byte".to_string(),
            "basis:estimate".to_string()
        ]]
    );
}

/// Without a dispatch loop, a cancel estimate is priced at the route candidate of the provider
/// type the request was last sent to, and a cancel that bills no estimate counts no fallback.
#[tokio::test]
async fn a_cancel_estimate_is_priced_at_the_candidate_the_request_was_sent_to() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(2, 0, Tier::Headroom));
    usage.sent_to(candidate_type(1));
    usage.mark_dispatched();
    usage.owe_estimate(CancelKind::MidStream, "catalog-model", ESTIMATE);
    drop(usage);
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published[0].payload.status, UsageStatus::ClientCancelled);
    assert_eq!(published[0].payload.provider_id.as_deref(), Some("prov-1"));

    // A stream with no estimate of its own owes none: nothing is priced, so no fallback is
    // counted.
    let usage = RequestUsage::new(installed.router.clone(), facts(2, 0, Tier::Headroom));
    usage.mark_dispatched();
    usage.owe_estimate(CancelKind::MidStream, "catalog-model", 0);
    drop(usage);
    usage_records(&installed.sink, 2).await;
    assert!(installed
        .metrics
        .get_metrics()
        .iter()
        .all(|m| m.name != METRIC_SERVED_CANDIDATE_FALLBACK));
}

/// A cancel estimate bills the input line only. When the candidate's admitted list has no
/// input price, that line is unpriced and the request is not floored at the whole
/// reservation: the floor is for the extra dimensions, and a request that produced nothing
/// must not book the output reservation.
#[tokio::test]
async fn a_cancel_estimate_with_no_input_price_is_not_floored_at_the_reservation() {
    use cloud_platform_events::registry::Meter;
    let installed = install_sink(1);
    let mut facts = facts(1, 0, Tier::Headroom);
    facts.allowed.admission.prices[0].retain(|price| price.meter != Meter::InputTokens);
    let usage = RequestUsage::new(installed.router.clone(), facts);
    usage.set_http_status(502);
    usage.mark_dispatched();
    usage.owe_estimate(CancelKind::PreFirstByte, "catalog-model", ESTIMATE);
    drop(usage);
    let published = usage_records(&installed.sink, 1).await;
    crate::detached::join().await;
    let payload = &published[0].payload;
    assert_eq!(payload.status, UsageStatus::ClientCancelled);
    assert_eq!(payload.meters.len(), 1);
    assert_eq!(payload.meters[0].meter, Meter::InputTokens);
    assert_eq!(payload.gross_nano, 0);
    assert_eq!(payload.admission.cost_micro, 0);
}

/// The cancel and the completion race: whichever builds the final first wins. A cancel that
/// is marked and then completed by the provider's usage bills the provider's usage, never the
/// estimate on top of it, and a mark after the final only counts it.
#[tokio::test]
async fn a_cancel_and_a_completion_never_bill_twice() {
    let installed = install_sink(1);
    // The cancel is marked first, then the provider's usage arrives: that usage is the final.
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.mark_cancelled(CancelKind::NonStreaming);
    let records = usage.record(chat_usage(10, 5), None).unwrap();
    assert_eq!(records.len(), 1);
    publish(&installed.router, records).await;
    // A late mark (the response was lost to the client) does not count a second time.
    usage.mark_cancelled(CancelKind::NonStreaming);
    usage.mark_cancelled(CancelKind::PreFirstByte);
    drop(usage);
    let published = usage_records(&installed.sink, 1).await;
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
    assert_eq!(published[0].payload.status, UsageStatus::Ok);
    assert_eq!(
        published[0].payload.billing_basis,
        cloud_platform_events::registry::BillingBasis::Actual
    );
    assert_eq!(
        cancelled_counts(&installed),
        vec![vec![
            "kind:non_streaming".to_string(),
            "basis:provider".to_string()
        ]]
    );

    // The other order: the cancel's final is built from the estimate, and the usage that
    // arrives after it is refused.
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.mark_dispatched();
    usage.owe_estimate(CancelKind::MidStream, "catalog-model", ESTIMATE);
    usage.request_finished();
    assert!(matches!(
        usage.record(chat_usage(10, 5), None),
        Err(RecordError::Closed)
    ));
}

/// A request nobody cancelled that ends with no usage stays `not_billed`: the estimate is
/// for cancels only.
#[tokio::test]
async fn a_cancel_is_not_inferred_for_a_request_that_failed() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.set_http_status(502);
    drop(usage);
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published[0].payload.status, UsageStatus::NotBilled);
    assert!(cancelled_counts(&installed).is_empty());
}

/// The estimate is owed to a provider that was sent the request and had answered. A cancel
/// before the request went out, and a provider that failed without a byte (the cancel is
/// only counted), charged nothing: both end `not_billed`.
#[tokio::test]
async fn a_cancel_is_billed_only_when_the_provider_was_sent_the_request_and_answered() {
    let installed = install_sink(1);
    // Before dispatch: the stream is not even there to owe anything.
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.owe_estimate(CancelKind::PreFirstByte, "catalog-model", ESTIMATE);
    drop(usage);
    // Dispatched, but the provider failed with no response: the middleware only marks it.
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.mark_dispatched();
    usage.mark_cancelled(CancelKind::NonStreaming);
    drop(usage);
    let published = usage_records(&installed.sink, 2).await;
    assert!(published
        .iter()
        .all(|record| record.payload.status == UsageStatus::NotBilled));
    assert!(cancelled_counts(&installed).is_empty());
}

/// An attempt a dispatch loop reported unbilled that then owes the estimate is not a mismatch:
/// the counter compares what the routes recorded.
#[tokio::test]
async fn the_estimate_does_not_trip_the_attempt_mismatch_counter() {
    let installed = install_sink(1);
    let usage = RequestUsage::new(installed.router.clone(), facts(1, 0, Tier::Headroom));
    usage.attempt_started(0);
    usage.attempt_finished(AttemptOutcome {
        attempt: 0,
        billed: false,
    });
    usage.mark_dispatched();
    usage.owe_estimate(CancelKind::MidStream, "catalog-model", ESTIMATE);
    usage.request_finished();
    let published = usage_records(&installed.sink, 1).await;
    assert_eq!(published[0].payload.status, UsageStatus::ClientCancelled);
    assert!(!installed
        .metrics
        .get_metrics()
        .into_iter()
        .any(|m| m.name == METRIC_ATTEMPT_MISMATCH));
}

/// Stores the signatures it is given and keeps the request each bounded write names.
#[derive(Default)]
struct NamedWrites(std::sync::Mutex<Vec<(String, Option<crate::attestation::SignatureRequest>)>>);

#[async_trait::async_trait]
impl crate::attestation::ports::AttestationRepository for NamedWrites {
    async fn add_chat_signature(
        &self,
        _: crate::attestation::SignatureOwner,
        _: &str,
        _: crate::attestation::ChatSignature,
    ) -> Result<(), crate::attestation::AttestationError> {
        Ok(())
    }
    async fn add_chat_signatures_bounded(
        &self,
        _: crate::attestation::SignatureOwner,
        chat_id: &str,
        _: Vec<crate::attestation::ChatSignature>,
        request: Option<crate::attestation::SignatureRequest>,
    ) -> Result<(), crate::attestation::AttestationError> {
        self.0.lock().unwrap().push((chat_id.to_string(), request));
        Ok(())
    }
    async fn get_chat_signature(
        &self,
        _: &str,
        _: &str,
    ) -> Result<crate::attestation::ChatSignature, crate::attestation::AttestationError> {
        Err(crate::attestation::AttestationError::InternalError(
            "none".into(),
        ))
    }
}

#[tokio::test]
async fn a_signature_write_names_the_request_and_attempt_of_the_usage_record_of_its_chat() {
    use crate::attestation::ports::AttestationRepository;
    use crate::attestation::{ChatSignature, SignatureKind, SignatureOwner, SignatureRequest};
    use crate::usage_sink::test_support::{ORG, REQUEST};
    use crate::usage_sink::SignatureQueueRepository;

    let installed = install_sink(1);
    let inner = Arc::new(NamedWrites::default());
    let repository = SignatureQueueRepository::new(inner.clone());
    let signature = ChatSignature {
        text: format!("{}:{}", "a".repeat(64), "b".repeat(64)),
        signature: format!("0x{}", "c".repeat(130)),
        signing_address: format!("0x{}", "d".repeat(40)),
        signing_algo: "ecdsa".to_string(),
        signature_kind: Some(SignatureKind::Gateway),
    };
    let owner = SignatureOwner {
        organization_id: ORG,
        workspace_id: uuid::Uuid::new_v4(),
    };

    // Admitted at attempt 1; the first provider call failed over, so the answer that is
    // signed came from attempt 2.
    let usage = RequestUsage::new(installed.router.clone(), facts(3, 1, Tier::Headroom));
    usage.attempt_started(1);
    usage.attempt_started(2);
    with_request_usage(Some(usage.clone()), async {
        note_served_chat("chat-answered");
    })
    .await;
    // A chat no metered request answered is written with neither id.
    for chat_id in ["chat-answered", "chat-unmetered"] {
        repository
            .add_chat_signatures(owner, chat_id, vec![signature.clone()])
            .await
            .unwrap();
    }
    assert_eq!(
        *inner.0.lock().unwrap(),
        vec![
            (
                "chat-answered".to_string(),
                Some(SignatureRequest {
                    request_id: REQUEST,
                    attempt: 2
                })
            ),
            ("chat-unmetered".to_string(), None),
        ]
    );

    // The same ids as the usage record of that answer.
    usage
        .record(chat_usage(10, 5), Some(candidate_type(1)))
        .unwrap();
    usage.request_finished();
    let record = usage_records(&installed.sink, 1).await.remove(0);
    assert_eq!(record.payload.request_id.0, REQUEST);
    assert_eq!(record.payload.attempt, 2);
}
