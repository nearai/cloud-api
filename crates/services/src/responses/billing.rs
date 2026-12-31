//! Request-scoped billing correlation for the typed stateless Responses adapter.
//!
//! The completion layer records one usage row per inference round, under the request id
//! the round's usage was minted with, and only when the round reported final usage. This
//! record mirrors those rounds so the HTTP layer can expose the same identifiers and refuse
//! to report success for a round that could not be billed. Provider ids are not used.

use std::sync::{Arc, Mutex, MutexGuard};
use uuid::Uuid;

#[derive(Debug)]
struct BillingRound {
    usage_reported: bool,
    /// Whether the last reported usage had any tokens. The completion layer
    /// writes no row for a round with zero input and zero output tokens.
    has_tokens: bool,
    /// The request id this round's usage is published under: the round's id for
    /// confirmation.
    minted: Uuid,
    /// Result of the round's publish, taken when the request confirms its usage.
    watch: Option<crate::usage_sink::PublishWatch>,
}

/// Why a round cannot be matched to a usage row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnbilledRound {
    /// The round ended without a usage report.
    MissingUsage,
}

/// Shared between the response worker and the HTTP adapter for one request.
#[derive(Clone, Default)]
pub struct ResponseBilling {
    rounds: Arc<Mutex<Vec<BillingRound>>>,
}

impl ResponseBilling {
    fn rounds(&self) -> MutexGuard<'_, Vec<BillingRound>> {
        // The guarded data is plain bookkeeping that stays valid after a panic.
        self.rounds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Start tracking a round whose usage record was minted under `minted`.
    pub fn begin_round(&self, minted: Uuid) {
        let watch = crate::usage_sink::installed().map(|router| router.watch(minted));
        self.rounds().push(BillingRound {
            usage_reported: false,
            has_tokens: false,
            minted,
            watch,
        });
    }

    /// The publish watches of the rounds. Asking again gives the same results, so a request
    /// may confirm its usage more than once.
    pub fn watches(&self) -> Vec<crate::usage_sink::PublishWatch> {
        self.rounds()
            .iter()
            .filter_map(|round| round.watch.clone())
            .collect()
    }

    /// Record a usage report for the current round. Reports are cumulative
    /// within a round, so the latest one decides whether it has tokens.
    pub fn record_usage(&self, input_tokens: i32, output_tokens: i32) {
        if let Some(round) = self.rounds().last_mut() {
            round.usage_reported = true;
            round.has_tokens = input_tokens != 0 || output_tokens != 0;
        }
    }

    /// Identifier of the first round, available as soon as it begins.
    pub fn first_inference_id(&self) -> Option<Uuid> {
        self.rounds().first().map(|round| round.minted)
    }

    /// Identifiers of every round with a usage row, in round order. Fails when
    /// any round ran without the usage report the completion layer needs to record it.
    pub fn billed_inference_ids(&self) -> Result<Vec<Uuid>, UnbilledRound> {
        let rounds = self.rounds();
        let mut ids = Vec::with_capacity(rounds.len());
        for round in rounds.iter() {
            if !round.usage_reported || !round.has_tokens {
                return Err(UnbilledRound::MissingUsage);
            }
            if !ids.contains(&round.minted) {
                ids.push(round.minted);
            }
        }
        if ids.is_empty() {
            return Err(UnbilledRound::MissingUsage);
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_map_to_their_minted_identifiers_in_order() {
        let (search, answer) = (Uuid::new_v4(), Uuid::new_v4());
        let billing = ResponseBilling::default();
        billing.begin_round(search);
        billing.record_usage(12, 4);
        billing.begin_round(answer);
        billing.record_usage(40, 9);

        assert_eq!(billing.first_inference_id(), Some(search));
        assert_eq!(billing.billed_inference_ids(), Ok(vec![search, answer]));
    }

    #[test]
    fn the_latest_usage_report_of_a_round_decides_it() {
        let id = Uuid::new_v4();
        let billing = ResponseBilling::default();
        billing.begin_round(id);
        billing.record_usage(0, 0);
        billing.record_usage(1, 1);
        assert_eq!(billing.billed_inference_ids(), Ok(vec![id]));
    }

    /// A response is billed only when every round it started reported tokens.
    #[test]
    fn usage_is_not_confirmed_without_tokens_for_every_round() {
        type Script = fn(&ResponseBilling);
        let rows: [(&str, Script, bool); 4] = [
            ("no rounds", |_| {}, false),
            ("usage before any round", |b| b.record_usage(5, 5), false),
            (
                "last round without usage",
                |b| {
                    b.begin_round(Uuid::new_v4());
                    b.record_usage(5, 5);
                    b.begin_round(Uuid::new_v4());
                },
                true,
            ),
            (
                "round with zero tokens",
                |b| {
                    b.begin_round(Uuid::new_v4());
                    b.record_usage(0, 0);
                },
                true,
            ),
        ];
        for (name, script, has_round) in rows {
            let billing = ResponseBilling::default();
            script(&billing);
            assert_eq!(
                billing.billed_inference_ids(),
                Err(UnbilledRound::MissingUsage),
                "{name}"
            );
            assert_eq!(billing.first_inference_id().is_some(), has_round, "{name}");
        }
    }

    #[tokio::test]
    async fn a_round_is_identified_and_watched_under_its_minted_id() {
        let installed = crate::usage_sink::test_support::install_sink(2);
        let billing = ResponseBilling::default();
        let ticket = crate::usage_sink::test_support::test_ticket(&installed);
        let minted = ticket.request_id();
        billing.begin_round(minted);
        billing.record_usage(5, 2);
        assert_eq!(billing.first_inference_id(), Some(minted));
        assert_eq!(billing.billed_inference_ids(), Ok(vec![minted]));
        let mut watches = billing.watches();
        assert_eq!(watches.len(), 1);
        assert_eq!(watches[0].id(), minted);
        // Asking again gives the same watch: a second confirmation sees the same result.
        let mut again = billing.watches();
        assert_eq!(again.len(), 1);

        let request = crate::usage::RecordUsageServiceRequest::base(
            crate::usage::BillingIdentity {
                organization_id: crate::usage_sink::test_support::ORG,
                workspace_id: Uuid::new_v4(),
                api_key_id: Uuid::new_v4(),
                model_id: Uuid::new_v4(),
            },
            crate::usage::InferenceType::ChatCompletionStream,
        );
        crate::usage_sink::record(request, ticket, "canonical-model")
            .await
            .unwrap();
        assert_eq!(
            watches[0].wait(std::time::Duration::from_secs(1)).await,
            Ok(())
        );
        assert_eq!(
            installed
                .sink
                .sent_to(crate::usage_sink::Destination::Usage)
                .len(),
            1
        );
        assert_eq!(
            again[0].wait(std::time::Duration::from_secs(1)).await,
            Ok(())
        );
        assert_eq!(billing.watches().len(), 1);
    }
}
