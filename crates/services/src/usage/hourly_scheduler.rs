//! Maintains `usage_hourly`: plans each tick from data-derived progress and drives the
//! `UsageHourlyRepository` port. Planning is pure so it is unit-tested without a database.

use std::sync::Arc;

use jiff::{civil::Date, SignedDuration, Timestamp};
use tracing::{error, info, warn};

use super::ports::{AggregateLockBehavior, DayParity, HourlyProgress, UsageHourlyRepository};
use crate::metrics::{
    consts::{get_environment, METRIC_USAGE_HOURLY_LAG_SECONDS, TAG_ENVIRONMENT},
    MetricsServiceTrait,
};

pub const REREAD_HOURS: i64 = 3;
/// Longest catch-up window. It matches a regular tick, so a backlog never makes one recompute
/// larger than the ones that normally succeed.
pub const CATCH_UP_HOURS: i64 = 3;
pub const NIGHTLY_PARITY_HOUR: u32 = 3;
pub const TICK_MINUTE: u32 = 5;

/// Floor to the UTC boundary of `unit_secs`; rem_euclid keeps pre-epoch times flooring down.
fn trunc_secs(t: Timestamp, unit_secs: i64) -> Timestamp {
    let width = i128::from(unit_secs) * 1_000_000_000;
    let remainder = t.as_nanosecond().rem_euclid(width);
    t.checked_sub(SignedDuration::from_nanos_i128(remainder))
        .unwrap_or(Timestamp::MIN)
}

pub fn is_whole_hour(t: Timestamp) -> bool {
    t.as_second() % 3600 == 0 && t.subsec_nanosecond() == 0
}

pub fn trunc_hour(t: Timestamp) -> Timestamp {
    trunc_secs(t, 3600)
}

pub fn trunc_day(t: Timestamp) -> Timestamp {
    trunc_secs(t, 86_400)
}

/// One data-derived cursor (spec §5.3). `from` resumes at the next raw hour after the last
/// computed hour (jumping empty spans), never later than the 3-hour re-read boundary.
/// Catch-up windows never cross UTC midnight, so each day ends exactly one window.
pub fn plan_window(progress: HourlyProgress, now: Timestamp) -> (Timestamp, Timestamp) {
    let target = trunc_hour(now);
    let reread = target - SignedDuration::from_hours(REREAD_HOURS);
    let from = progress.next_raw_hour.unwrap_or(target).min(reread);
    let to = if from < reread {
        (from + SignedDuration::from_hours(CATCH_UP_HOURS))
            .min(trunc_day(from) + SignedDuration::from_hours(24))
            .min(reread)
    } else {
        target
    };
    (from, to)
}

/// UTC days whose parity to check after recomputing [from, to), sorted and deduplicated.
/// The nightly 03:xx check assumes the default hourly cadence; custom intervals may miss it.
/// It adds yesterday only once it has been recomputed (its end <= `to`), so a tick still catching
/// up far behind never checks a day it has not written yet.
pub fn parity_days(from: Timestamp, to: Timestamp, now: Timestamp) -> Vec<Date> {
    let horizon = trunc_hour(now);
    let mut days = std::collections::BTreeSet::new();
    // Starts after `from` (trunc_day(from) <= from), so every day_end satisfies from < day_end.
    let mut day_end = trunc_day(from) + SignedDuration::from_hours(24);
    while day_end <= to {
        if day_end + SignedDuration::from_hours(REREAD_HOURS) <= horizon {
            days.insert(
                (day_end - SignedDuration::from_hours(24))
                    .to_zoned(jiff::tz::TimeZone::UTC)
                    .date(),
            );
        }
        day_end += SignedDuration::from_hours(24);
    }
    let yesterday_start = trunc_day(now) - SignedDuration::from_hours(24);
    if i32::from(now.to_zoned(jiff::tz::TimeZone::UTC).hour()) == NIGHTLY_PARITY_HOUR as i32
        && yesterday_start + SignedDuration::from_hours(24) <= to
    {
        days.insert(yesterday_start.to_zoned(jiff::tz::TimeZone::UTC).date());
    }
    days.into_iter().collect()
}

/// Delay from `now` to the next HH:05:00 UTC (strictly in the future).
pub fn initial_delay(now: Timestamp) -> std::time::Duration {
    let mut next = trunc_hour(now) + SignedDuration::from_mins(TICK_MINUTE as i64);
    if next <= now {
        next += SignedDuration::from_hours(1);
    }
    // Invariant: next > now by construction above, so the delta is positive.
    next.duration_since(now)
        .try_into()
        .expect("next tick is in the future")
}

/// Tick spacing while catching up (spec §5.2): one window per minute.
pub const CATCH_UP_TICK_SECS: u64 = 60;
/// Longest wait between catch-up ticks while recomputes keep failing.
pub const CATCH_UP_MAX_DELAY_SECS: u64 = 1800;

/// Delay until the next regular tick: the next HH:05 UTC when the interval is the default
/// hourly cadence, otherwise the plain interval.
pub fn next_regular_delay(now: Timestamp, interval_secs: u64) -> std::time::Duration {
    if interval_secs == 3600 {
        initial_delay(now)
    } else {
        std::time::Duration::from_secs(interval_secs)
    }
}

/// Chooses the wait before the next tick. While behind, ticks run every `CATCH_UP_TICK_SECS`.
/// Each failure in a row doubles that wait, up to `CATCH_UP_MAX_DELAY_SECS`, so a recompute that
/// cannot finish does not load the database continuously. Once caught up, the regular cadence
/// applies.
#[derive(Debug)]
pub struct TickPacing {
    catching_up: bool,
    failures: u32,
}

impl Default for TickPacing {
    /// The first tick runs shortly after start.
    fn default() -> Self {
        Self {
            catching_up: true,
            failures: 0,
        }
    }
}

impl TickPacing {
    pub fn succeeded(&mut self, outcome: &TickOutcome) {
        self.catching_up = !outcome.caught_up;
        // A skipped tick lost the lock to another replica, so it did not test a recompute.
        if !outcome.skipped {
            self.failures = 0;
        }
    }

    /// Returns the number of failures in a row.
    pub fn failed(&mut self) -> u32 {
        self.failures = self.failures.saturating_add(1);
        self.failures
    }

    pub fn next_delay(&self, now: Timestamp, interval_secs: u64) -> std::time::Duration {
        if !self.catching_up {
            return next_regular_delay(now, interval_secs);
        }
        let secs = CATCH_UP_TICK_SECS.saturating_mul(2_u64.saturating_pow(self.failures));
        std::time::Duration::from_secs(secs.min(CATCH_UP_MAX_DELAY_SECS))
    }
}

#[derive(Debug)]
pub struct TickOutcome {
    pub from: Timestamp,
    pub to: Timestamp,
    pub caught_up: bool,
    pub skipped: bool,
    pub rows_written: u64,
    pub parity: Vec<DayParity>,
}

/// Keeps `usage_hourly` current (spec §5.2). Multi-instance safe: `recompute` takes a
/// transaction-scoped try-lock, so at most one replica writes per tick; losers log `skipped`.
pub struct UsageHourlyScheduler {
    repository: Arc<dyn UsageHourlyRepository>,
    metrics_service: Arc<dyn MetricsServiceTrait>,
    task_handle: tokio::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl UsageHourlyScheduler {
    pub fn new(
        repository: Arc<dyn UsageHourlyRepository>,
        metrics_service: Arc<dyn MetricsServiceTrait>,
    ) -> Self {
        Self {
            repository,
            metrics_service,
            task_handle: tokio::sync::Mutex::new(None),
        }
    }

    /// First tick shortly after start. While catching up, ticks every CATCH_UP_TICK_SECS and
    /// slower after failures (`TickPacing`); once caught up, at HH:05 UTC (outside the :17-:24
    /// and :01 IO burst windows) every `interval_secs`. 0 disables (test servers drive
    /// `run_once` directly).
    pub async fn start(self: Arc<Self>, interval_secs: u64) {
        if interval_secs == 0 {
            info!("usage_hourly scheduler disabled (interval is 0)");
            return;
        }
        let handle = tokio::spawn({
            let scheduler = self.clone();
            async move {
                let mut pacing = TickPacing::default();
                loop {
                    tokio::time::sleep(pacing.next_delay(Timestamp::now(), interval_secs)).await;
                    match scheduler.run_once(Timestamp::now()).await {
                        Ok(outcome) => pacing.succeeded(&outcome),
                        Err(_) => {
                            let consecutive_failures = pacing.failed();
                            error!(consecutive_failures, "usage_hourly tick failed");
                        }
                    }
                }
            }
        });
        *self.task_handle.lock().await = Some(handle);
        info!(
            "usage_hourly scheduler started with interval: {} seconds",
            interval_secs
        );
    }

    pub async fn shutdown(&self) {
        if let Some(handle) = self.task_handle.lock().await.take() {
            handle.abort();
            info!("usage_hourly scheduler task cancelled");
        }
    }

    /// One pass: plan from progress, recompute, check parity days, log. Public so tests
    /// can drive it deterministically with an explicit clock.
    pub async fn run_once(&self, now: Timestamp) -> anyhow::Result<TickOutcome> {
        let started = std::time::Instant::now();
        let progress = self.repository.progress().await?;
        // Freshness (spec §9): seconds since the start of the oldest raw hour not yet aggregated
        // (the current hour when none is pending). Hours with no raw usage are not lag, so a
        // quiet span does not look like a stalled job. Recorded on every tick (catch-up,
        // skipped or steady); an alert fires above 3 hours. Nothing to record while the table
        // is still empty.
        if progress.max_hour.is_some() {
            let current_hour = trunc_hour(now);
            let pending_from = progress
                .next_raw_hour
                .map_or(current_hour, |hour| hour.min(current_hour));
            let lag = now.duration_since(pending_from);
            let env_tag = format!("{TAG_ENVIRONMENT}:{}", get_environment());
            self.metrics_service.record_histogram(
                METRIC_USAGE_HOURLY_LAG_SECONDS,
                lag.as_secs_f64(),
                &[env_tag.as_str()],
            );
        }
        let (from, to) = plan_window(progress, now);
        let caught_up = from == trunc_hour(now) - SignedDuration::from_hours(REREAD_HOURS);

        let Some(report) = self
            .repository
            .recompute(from, to, AggregateLockBehavior::SkipIfBusy)
            .await
            .map_err(|error| {
                anyhow::anyhow!("usage_hourly recompute [{from}, {to}) failed: {error:#}")
            })?
        else {
            info!(%from, %to, skipped = true, "usage_hourly tick");
            return Ok(TickOutcome {
                from,
                to,
                caught_up,
                skipped: true,
                rows_written: 0,
                parity: vec![],
            });
        };

        let mut parity = Vec::new();
        for day in parity_days(from, to, now) {
            let result = self.repository.day_parity(day).await?;
            if result.is_ok() {
                info!(%day, requests = result.raw.request_count, "usage_hourly parity ok");
            } else {
                warn!(
                    %day,
                    raw_requests = result.raw.request_count,
                    aggregate_requests = result.aggregate.request_count,
                    raw_cost = result.raw.total_cost,
                    aggregate_cost = result.aggregate.total_cost,
                    raw_tokens = result.raw.total_tokens,
                    aggregate_tokens = result.aggregate.total_tokens,
                    "usage_hourly parity mismatch"
                );
            }
            parity.push(result);
        }

        info!(
            %from,
            %to,
            rows_written = report.rows_written,
            duration_ms = started.elapsed().as_millis() as u64,
            max_hour = ?progress.max_hour,
            caught_up,
            skipped = false,
            "usage_hourly tick"
        );
        Ok(TickOutcome {
            from,
            to,
            caught_up,
            skipped: false,
            rows_written: report.rows_written,
            parity,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
    use crate::metrics::consts::{get_environment, METRIC_USAGE_HOURLY_LAG_SECONDS};
    use crate::usage::ports::{DayTotals, RecomputeReport};

    fn t(s: &str) -> Timestamp {
        s.parse::<jiff::Timestamp>().unwrap()
    }
    fn p(max_hour: Option<&str>, next_raw_hour: Option<&str>) -> HourlyProgress {
        HourlyProgress {
            max_hour: max_hour.map(t),
            next_raw_hour: next_raw_hour.map(t),
        }
    }
    fn d(s: &str) -> Date {
        Date::strptime("%Y-%m-%d", s).unwrap()
    }

    #[test]
    fn first_run_starts_at_oldest_raw_hour_with_one_bounded_window() {
        let (from, to) = plan_window(
            p(None, Some("2026-05-01T14:00:00Z")),
            t("2026-09-24T10:07:00Z"),
        );
        assert_eq!(from, t("2026-05-01T14:00:00Z"));
        assert_eq!(to, t("2026-05-01T17:00:00Z"));
    }

    #[test]
    fn catch_up_resumes_after_max_hour_and_jumps_empty_spans() {
        // max_hour D2 20:00; next raw row is 10 days later: the window starts there, not at 21:00.
        let (from, to) = plan_window(
            p(Some("2026-05-03T20:00:00Z"), Some("2026-05-13T07:00:00Z")),
            t("2026-09-24T10:07:00Z"),
        );
        assert_eq!(from, t("2026-05-13T07:00:00Z"));
        assert_eq!(to, t("2026-05-13T10:00:00Z"));
    }

    #[test]
    fn catch_up_never_passes_the_reread_boundary() {
        let (from, to) = plan_window(
            p(Some("2026-09-24T04:00:00Z"), Some("2026-09-24T05:00:00Z")),
            t("2026-09-24T10:07:00Z"),
        );
        assert_eq!(from, t("2026-09-24T05:00:00Z"));
        assert_eq!(to, t("2026-09-24T07:00:00Z")); // target (10:00) - 3h
    }

    #[test]
    fn catch_up_stops_at_utc_midnight() {
        let (from, to) = plan_window(
            p(Some("2026-09-22T21:00:00Z"), Some("2026-09-22T22:00:00Z")),
            t("2026-09-24T10:07:00Z"),
        );
        assert_eq!(
            (from, to),
            (t("2026-09-22T22:00:00Z"), t("2026-09-23T00:00:00Z"))
        );
    }

    #[test]
    fn a_long_backlog_is_worked_off_in_bounded_windows_that_check_each_day_once() {
        let now = t("2026-05-04T10:05:00Z");
        let reread = t("2026-05-04T07:00:00Z");
        let mut next = t("2026-05-01T11:00:00Z");
        let mut checked = Vec::new();
        while next < reread {
            let progress = HourlyProgress {
                max_hour: Some(next - SignedDuration::from_hours(1)),
                next_raw_hour: Some(next),
            };
            let (from, to) = plan_window(progress, now);
            assert_eq!(from, next, "no hour is skipped");
            assert!(from < to && to <= reread);
            assert!(to.duration_since(from) <= SignedDuration::from_hours(CATCH_UP_HOURS));
            checked.extend(parity_days(from, to, now));
            next = to;
        }
        assert_eq!(next, reread);
        assert_eq!(
            checked,
            vec![d("2026-05-01"), d("2026-05-02"), d("2026-05-03")]
        );
    }

    fn outcome(caught_up: bool, skipped: bool) -> TickOutcome {
        TickOutcome {
            from: t("2026-05-01T11:00:00Z"),
            to: t("2026-05-01T14:00:00Z"),
            caught_up,
            skipped,
            rows_written: 0,
            parity: vec![],
        }
    }

    #[test]
    fn repeated_failures_slow_catch_up_down_to_a_limit_and_success_resets_it() {
        let now = t("2026-05-04T10:07:00Z");
        let mut pacing = TickPacing::default();
        let mut secs = vec![pacing.next_delay(now, 3600).as_secs()];
        for failure in 1..=7 {
            assert_eq!(pacing.failed(), failure);
            secs.push(pacing.next_delay(now, 3600).as_secs());
        }
        assert_eq!(secs, vec![60, 120, 240, 480, 960, 1800, 1800, 1800]);
        pacing.succeeded(&outcome(false, false));
        assert_eq!(pacing.next_delay(now, 3600).as_secs(), 60);
    }

    #[test]
    fn a_skipped_tick_keeps_the_slower_pace() {
        let now = t("2026-05-04T10:07:00Z");
        let mut pacing = TickPacing::default();
        pacing.failed();
        pacing.failed();
        pacing.succeeded(&outcome(false, true));
        assert_eq!(pacing.next_delay(now, 3600).as_secs(), 240);
    }

    #[test]
    fn a_caught_up_scheduler_waits_for_the_regular_tick() {
        let now = t("2026-05-04T10:07:00Z");
        let mut pacing = TickPacing::default();
        pacing.succeeded(&outcome(true, false));
        pacing.failed();
        assert_eq!(pacing.next_delay(now, 3600), next_regular_delay(now, 3600));
    }

    #[test]
    fn steady_state_rereads_last_three_closed_hours() {
        let (from, to) = plan_window(
            p(Some("2026-09-24T09:00:00Z"), None),
            t("2026-09-24T10:05:00Z"),
        );
        assert_eq!(
            (from, to),
            (t("2026-09-24T07:00:00Z"), t("2026-09-24T10:00:00Z"))
        );
    }

    #[test]
    fn no_traffic_for_many_hours_is_caught_up_not_stalled() {
        // Review Focus 4: trailing empty span must not re-plan [max_hour+1h, ...) forever.
        let (from, to) = plan_window(
            p(Some("2026-09-20T09:00:00Z"), None),
            t("2026-09-24T10:05:00Z"),
        );
        assert_eq!(
            (from, to),
            (t("2026-09-24T07:00:00Z"), t("2026-09-24T10:00:00Z"))
        );
    }

    #[test]
    fn no_raw_data_at_all_plans_the_reread_window() {
        let (from, to) = plan_window(p(None, None), t("2026-09-24T10:05:00Z"));
        assert_eq!(
            (from, to),
            (t("2026-09-24T07:00:00Z"), t("2026-09-24T10:00:00Z"))
        );
    }

    #[test]
    fn outage_resumes_from_last_computed_hour() {
        let (from, to) = plan_window(
            p(Some("2026-09-23T04:00:00Z"), Some("2026-09-23T05:00:00Z")),
            t("2026-09-24T10:05:00Z"),
        );
        assert_eq!(
            (from, to),
            (t("2026-09-23T05:00:00Z"), t("2026-09-23T08:00:00Z"))
        );
    }

    #[test]
    fn window_is_never_empty_or_inverted() {
        let now = t("2026-09-24T10:05:00Z");
        for next in [
            None,
            Some("2020-01-01T00:00:00Z"),
            Some("2026-09-24T06:00:00Z"),
            Some("2026-09-24T07:00:00Z"),
            Some("2026-09-24T09:00:00Z"),
        ] {
            let (from, to) = plan_window(p(Some("2019-01-01T00:00:00Z"), next), now);
            assert!(from < to, "next={next:?}");
            assert!(from <= t("2026-09-24T07:00:00Z"));
            assert!(to <= t("2026-09-24T10:00:00Z"));
        }
    }

    #[test]
    fn parity_days_cover_each_catch_up_day_exactly_once() {
        let now = t("2026-09-24T10:05:00Z");
        // Window [D0 14:00, D3 00:00): D0, D1, D2 end inside it.
        assert_eq!(
            parity_days(t("2026-05-01T14:00:00Z"), t("2026-05-04T00:00:00Z"), now),
            vec![d("2026-05-01"), d("2026-05-02"), d("2026-05-03")]
        );
        // Next window [D3 00:00, D6 00:00): D3, D4, D5 only; D2 is not repeated.
        assert_eq!(
            parity_days(t("2026-05-04T00:00:00Z"), t("2026-05-07T00:00:00Z"), now),
            vec![d("2026-05-04"), d("2026-05-05"), d("2026-05-06")]
        );
    }

    #[test]
    fn parity_waits_for_the_reread_horizon_and_runs_nightly_at_03() {
        // 01:05: window [22:00, 01:00) contains midnight, but 23:00 is still re-read until 02:05.
        assert!(parity_days(
            t("2026-09-23T22:00:00Z"),
            t("2026-09-24T01:00:00Z"),
            t("2026-09-24T01:05:00Z")
        )
        .is_empty());
        // 03:05 tick: yesterday is checked.
        assert_eq!(
            parity_days(
                t("2026-09-24T00:00:00Z"),
                t("2026-09-24T03:00:00Z"),
                t("2026-09-24T03:05:00Z")
            ),
            vec![d("2026-09-23")]
        );
    }

    #[test]
    fn nightly_parity_skips_yesterday_while_catching_up_far_behind() {
        // 03:05 tick still catching up months back: yesterday is not recomputed yet.
        assert_eq!(
            parity_days(
                t("2026-05-04T00:00:00Z"),
                t("2026-05-07T00:00:00Z"),
                t("2026-09-24T03:05:00Z")
            ),
            vec![d("2026-05-04"), d("2026-05-05"), d("2026-05-06")]
        );
    }

    #[test]
    fn nightly_parity_checks_yesterday_on_the_steady_03_tick() {
        assert_eq!(
            parity_days(
                t("2026-09-24T00:00:00Z"),
                t("2026-09-24T03:00:00Z"),
                t("2026-09-24T03:05:00Z")
            ),
            vec![d("2026-09-23")]
        );
    }

    #[test]
    fn nightly_parity_and_catch_up_day_are_deduplicated() {
        // Outage catch-up at 03:05 ending on the re-read boundary (00:00): the per-day loop
        // and the nightly rule both pick 09-23; it is checked once.
        assert_eq!(
            parity_days(
                t("2026-09-22T05:00:00Z"),
                t("2026-09-24T00:00:00Z"),
                t("2026-09-24T03:05:00Z")
            ),
            vec![d("2026-09-22"), d("2026-09-23")]
        );
    }

    #[test]
    fn non_03_tick_adds_no_nightly_day() {
        // Yesterday is already recomputed (its end 00:00 <= to), but only 03:xx adds it.
        assert!(parity_days(
            t("2026-09-24T01:00:00Z"),
            t("2026-09-24T04:00:00Z"),
            t("2026-09-24T04:05:00Z")
        )
        .is_empty());
    }

    #[test]
    fn trunc_uses_utc_boundaries_before_epoch_and_with_subseconds() {
        assert_eq!(trunc_hour(Timestamp::MIN), Timestamp::MIN);
        assert_eq!(trunc_day(Timestamp::MIN), Timestamp::MIN);
        assert!(!is_whole_hour(Timestamp::MIN));
        let x = t("1969-12-31T23:59:59.999999999Z");
        assert_eq!(trunc_hour(x), t("1969-12-31T23:00:00Z"));
        assert_eq!(trunc_day(x), t("1969-12-31T00:00:00Z"));
        let y = t("2026-09-24T10:07:03.25Z");
        assert_eq!(trunc_hour(y), t("2026-09-24T10:00:00Z"));
        assert_eq!(trunc_day(y), t("2026-09-24T00:00:00Z"));
    }

    #[test]
    fn initial_delay_targets_next_hh05() {
        assert_eq!(initial_delay(t("2026-09-24T10:03:00Z")).as_secs(), 120);
        assert_eq!(initial_delay(t("2026-09-24T10:05:00Z")).as_secs(), 3600);
        assert_eq!(initial_delay(t("2026-09-24T10:30:00Z")).as_secs(), 35 * 60);
    }

    #[derive(Default)]
    struct FakeRepo {
        progress: Mutex<Option<HourlyProgress>>,
        lock_busy: bool,
        /// Raw totals differ from the aggregate on every checked day.
        parity_mismatch: bool,
        recomputes: Mutex<Vec<(Timestamp, Timestamp)>>,
        parity_calls: Mutex<Vec<Date>>,
    }

    #[async_trait::async_trait]
    impl UsageHourlyRepository for FakeRepo {
        async fn progress(&self) -> anyhow::Result<HourlyProgress> {
            Ok(self.progress.lock().unwrap().expect("progress set"))
        }
        async fn recompute(
            &self,
            from: Timestamp,
            to: Timestamp,
            _lock_behavior: AggregateLockBehavior,
        ) -> anyhow::Result<Option<RecomputeReport>> {
            if self.lock_busy {
                return Ok(None);
            }
            self.recomputes.lock().unwrap().push((from, to));
            Ok(Some(RecomputeReport { rows_written: 7 }))
        }
        async fn day_parity(&self, day: Date) -> anyhow::Result<DayParity> {
            self.parity_calls.lock().unwrap().push(day);
            let raw = DayTotals {
                request_count: i64::from(self.parity_mismatch),
                ..DayTotals::default()
            };
            Ok(DayParity {
                day,
                raw,
                aggregate: DayTotals::default(),
            })
        }
    }

    #[tokio::test]
    async fn tick_recomputes_planned_window_then_checks_parity_days() {
        let repo = Arc::new(FakeRepo::default());
        *repo.progress.lock().unwrap() = Some(p(None, Some("2026-05-01T21:00:00Z")));
        let scheduler =
            UsageHourlyScheduler::new(repo.clone(), Arc::new(crate::metrics::MockMetricsService));
        let outcome = scheduler.run_once(t("2026-09-24T10:05:00Z")).await.unwrap();
        assert!(!outcome.skipped);
        assert_eq!(outcome.rows_written, 7);
        assert_eq!(
            *repo.recomputes.lock().unwrap(),
            vec![(t("2026-05-01T21:00:00Z"), t("2026-05-02T00:00:00Z"))]
        );
        assert_eq!(*repo.parity_calls.lock().unwrap(), vec![d("2026-05-01")]);
    }

    #[tokio::test]
    async fn tick_reports_parity_mismatch_in_the_outcome() {
        let repo = Arc::new(FakeRepo {
            parity_mismatch: true,
            ..Default::default()
        });
        *repo.progress.lock().unwrap() = Some(p(None, Some("2026-05-01T21:00:00Z")));
        let outcome =
            UsageHourlyScheduler::new(repo.clone(), Arc::new(crate::metrics::MockMetricsService))
                .run_once(t("2026-09-24T10:05:00Z"))
                .await
                .unwrap();
        assert_eq!(outcome.parity.len(), 1);
        assert!(outcome.parity.iter().all(|day| !day.is_ok()));
    }

    #[tokio::test]
    async fn tick_skips_without_parity_when_another_replica_holds_the_lock() {
        let repo = Arc::new(FakeRepo {
            lock_busy: true,
            ..Default::default()
        });
        *repo.progress.lock().unwrap() = Some(p(None, Some("2026-05-01T14:00:00Z")));
        let outcome =
            UsageHourlyScheduler::new(repo.clone(), Arc::new(crate::metrics::MockMetricsService))
                .run_once(t("2026-09-24T03:05:00Z"))
                .await
                .unwrap();
        assert!(outcome.skipped);
        assert!(repo.parity_calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn tick_reports_caught_up_only_on_the_reread_window() {
        let repo = Arc::new(FakeRepo::default());
        *repo.progress.lock().unwrap() = Some(p(None, Some("2026-05-01T14:00:00Z")));
        let behind =
            UsageHourlyScheduler::new(repo.clone(), Arc::new(crate::metrics::MockMetricsService))
                .run_once(t("2026-09-24T10:05:00Z"))
                .await
                .unwrap();
        assert!(!behind.caught_up);
        *repo.progress.lock().unwrap() = Some(p(Some("2026-09-24T09:00:00Z"), None));
        let current =
            UsageHourlyScheduler::new(repo.clone(), Arc::new(crate::metrics::MockMetricsService))
                .run_once(t("2026-09-24T10:05:00Z"))
                .await
                .unwrap();
        assert!(current.caught_up);
    }

    #[tokio::test]
    async fn tick_records_no_lag_across_a_quiet_span() {
        // Newest aggregate hour 02:00, no raw usage again until 10:00: the job is caught up,
        // so lag is measured from the pending 10:00 hour, not from 03:00 (7h05m).
        let repo = Arc::new(FakeRepo::default());
        *repo.progress.lock().unwrap() = Some(p(
            Some("2026-09-24T02:00:00Z"),
            Some("2026-09-24T10:00:00Z"),
        ));
        let metrics = Arc::new(CapturingMetricsService::new());
        UsageHourlyScheduler::new(repo, metrics.clone())
            .run_once(t("2026-09-24T10:05:00Z"))
            .await
            .unwrap();
        let recorded = metrics.get_metrics();
        assert_eq!(recorded.len(), 1);
        assert!(matches!(recorded[0].value, MetricValue::Histogram(v) if v == 300.0));
    }

    #[tokio::test]
    async fn tick_records_lag_from_the_oldest_pending_raw_hour_when_stalled() {
        // Newest aggregate hour 02:00 with raw usage every hour since: stalled for 7h05m.
        let repo = Arc::new(FakeRepo::default());
        *repo.progress.lock().unwrap() = Some(p(
            Some("2026-09-24T02:00:00Z"),
            Some("2026-09-24T03:00:00Z"),
        ));
        let metrics = Arc::new(CapturingMetricsService::new());
        UsageHourlyScheduler::new(repo, metrics.clone())
            .run_once(t("2026-09-24T10:05:00Z"))
            .await
            .unwrap();
        let recorded = metrics.get_metrics();
        assert_eq!(recorded.len(), 1);
        assert!(matches!(recorded[0].value, MetricValue::Histogram(v) if v == 25_500.0));
    }

    #[tokio::test]
    async fn tick_records_lag_from_the_current_hour_when_nothing_is_pending() {
        let repo = Arc::new(FakeRepo::default());
        *repo.progress.lock().unwrap() = Some(p(Some("2026-09-24T09:00:00Z"), None));
        let metrics = Arc::new(CapturingMetricsService::new());
        UsageHourlyScheduler::new(repo, metrics.clone())
            .run_once(t("2026-09-24T10:05:00Z"))
            .await
            .unwrap();
        let recorded = metrics.get_metrics();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].name, METRIC_USAGE_HOURLY_LAG_SECONDS);
        assert_eq!(
            recorded[0].tags,
            vec![format!("{TAG_ENVIRONMENT}:{}", get_environment())]
        );
        // Nothing pending after 09:00: now − current hour = 10:05 − 10:00.
        assert!(matches!(recorded[0].value, MetricValue::Histogram(v) if v == 300.0));
    }

    #[tokio::test]
    async fn tick_records_no_lag_before_the_first_aggregate() {
        let repo = Arc::new(FakeRepo::default());
        *repo.progress.lock().unwrap() = Some(p(None, Some("2026-05-01T14:00:00Z")));
        let metrics = Arc::new(CapturingMetricsService::new());
        UsageHourlyScheduler::new(repo, metrics.clone())
            .run_once(t("2026-09-24T10:05:00Z"))
            .await
            .unwrap();
        assert!(metrics.get_metrics().is_empty());
    }

    #[tokio::test]
    async fn tick_records_lag_while_catching_up_and_when_skipped() {
        // Catch-up tick (months behind) and a tick that loses the lock both report freshness.
        for lock_busy in [false, true] {
            let repo = Arc::new(FakeRepo {
                lock_busy,
                ..Default::default()
            });
            *repo.progress.lock().unwrap() = Some(p(
                Some("2026-05-03T20:00:00Z"),
                Some("2026-05-13T07:00:00Z"),
            ));
            let metrics = Arc::new(CapturingMetricsService::new());
            let outcome = UsageHourlyScheduler::new(repo, metrics.clone())
                .run_once(t("2026-09-24T10:05:00Z"))
                .await
                .unwrap();
            assert!(!outcome.caught_up, "lock_busy={lock_busy}");
            assert_eq!(outcome.skipped, lock_busy);
            let recorded = metrics.get_metrics();
            assert_eq!(recorded.len(), 1, "lock_busy={lock_busy}");
            assert_eq!(recorded[0].name, METRIC_USAGE_HOURLY_LAG_SECONDS);
            // 09-24 10:05 − 05-13 07:00 (oldest pending raw hour; the empty span before it is
            // not lag) = 134 days 3 h 5 min.
            assert!(matches!(recorded[0].value, MetricValue::Histogram(v) if v == 11_588_700.0));
        }
    }

    #[test]
    fn regular_delay_aligns_hourly_cadence_to_hh05() {
        assert_eq!(
            next_regular_delay(t("2026-09-24T10:30:00Z"), 3600).as_secs(),
            35 * 60
        );
        assert_eq!(
            next_regular_delay(t("2026-09-24T10:30:00Z"), 120).as_secs(),
            120
        );
    }
}
