//! Routing policy: the priority band and the loaded-replica filter.
//!
//! A replica whose load (effective prefill backlog plus pending tokens) is at
//! least `Tuning::lane_load_tokens` is a lane member. [`lane_admits`] is the
//! whole admission predicate (applied as `Rule::Lane`): a member is avoided
//! while a non-member survives stage 1, so the filter never empties a request.

use std::collections::HashSet;

use crate::snapshot::{ReplicaView, SlotId};

/// A request's priority, bucketed for the record: `neg` (< 0), `normal` (0) and `high` (> 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorityBand {
    Neg,
    Normal,
    High,
}

impl PriorityBand {
    pub const fn of(priority: i32) -> Self {
        if priority < 0 {
            PriorityBand::Neg
        } else if priority == 0 {
            PriorityBand::Normal
        } else {
            PriorityBand::High
        }
    }

    /// A stable, content-free name for logs and metric tags.
    pub const fn as_str(self) -> &'static str {
        match self {
            PriorityBand::Neg => "neg",
            PriorityBand::Normal => "normal",
            PriorityBand::High => "high",
        }
    }
}

/// The lane as of one decision, built from raw load only (a replica's
/// effective prefill backlog plus its pending tokens), so a request whose
/// size was underestimated still makes its replica a member.
///
/// Membership counts every *live* replica (past `Rule::Lifecycle` and
/// `Rule::Freshness`), including one stage 1 then drops for `Capacity` or
/// `Context`.
#[derive(Clone, Debug, Default)]
pub struct LaneView {
    /// Live slots whose load is at least `Tuning::lane_load_tokens`.
    pub members: HashSet<SlotId>,
    pub size: usize,
    /// Whether some stage-1 survivor is not a member: the only replicas a
    /// request can be sent to while the filter applies.
    pub any_clean: bool,
}

/// Build the lane from every live replica and its load (`live`), and judge
/// `any_clean` over the stage-1 survivors (`survivors`, a subset of `live`).
/// A replica is a member at `lane_load_tokens` of load or more.
pub fn lane_view(
    live: &[(&ReplicaView, u64)],
    survivors: &[&SlotId],
    lane_load_tokens: u64,
) -> LaneView {
    let members: HashSet<SlotId> = live
        .iter()
        .filter(|(_, load)| *load >= lane_load_tokens)
        .map(|(v, _)| v.slot.clone())
        .collect();
    LaneView {
        any_clean: survivors.iter().any(|s| !members.contains(*s)),
        size: members.len(),
        members,
    }
}

/// The single admission predicate, applied to each stage-1 survivor as
/// `Rule::Lane`: a member is avoided while any clean replica survives; with
/// none clean, every survivor passes.
pub fn lane_admits(is_member: bool, lane: &LaneView) -> bool {
    !is_member || !lane.any_clean
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::LANE_LOAD_TOKENS;
    use crate::testkit::{slot, view};

    fn with_backlog(replica: u32, backlog: u64) -> ReplicaView {
        let mut v = view("gpu01", replica);
        v.state.load.prefill_backlog_tokens = Some(backlog);
        v
    }

    fn lane_of(loads: &[u64]) -> LaneView {
        let views: Vec<ReplicaView> = (0..loads.len() as u32).map(|i| view("gpu01", i)).collect();
        let pairs: Vec<(&ReplicaView, u64)> = views.iter().zip(loads.iter().copied()).collect();
        let slots: Vec<&SlotId> = views.iter().map(|v| &v.slot).collect();
        lane_view(&pairs, &slots, LANE_LOAD_TOKENS)
    }

    #[test]
    fn lane_view_counts_members() {
        let lane = lane_of(&[LANE_LOAD_TOKENS, LANE_LOAD_TOKENS - 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(lane.size, 1);
        assert!(lane.members.contains(&slot("gpu01", 0)));
        assert!(!lane.members.contains(&slot("gpu01", 1)));
        assert!(lane.any_clean);

        let all_members = lane_of(&[LANE_LOAD_TOKENS; 3]);
        assert!(!all_members.any_clean);
        assert_eq!(all_members.size, 3);

        // A live member outside the survivors still counts; a clean live
        // replica outside them does not make the lane clean.
        let views = [view("gpu01", 0), view("gpu01", 1), view("gpu01", 2)];
        let live = [
            (&views[0], LANE_LOAD_TOKENS),
            (&views[1], 0),
            (&views[2], LANE_LOAD_TOKENS),
        ];
        let lane = lane_view(&live, &[&views[2].slot], LANE_LOAD_TOKENS);
        assert_eq!(lane.size, 2);
        assert!(!lane.any_clean);
    }

    #[test]
    fn lane_membership_follows_the_tuned_threshold() {
        let v = view("gpu01", 0);
        let live = [(&v, 10_000)];
        assert_eq!(lane_view(&live, &[&v.slot], 10_000).size, 1);
        assert_eq!(lane_view(&live, &[&v.slot], 10_001).size, 0);
        assert_eq!(lane_view(&live, &[&v.slot], LANE_LOAD_TOKENS).size, 0);
    }

    #[test]
    fn lane_view_reads_raw_backlog() {
        // The load passed in is what the caller computed (backlog + pending);
        // a view's own backlog alone doesn't make it a member here.
        let v = with_backlog(0, 70_000);
        let lane = lane_view(&[(&v, 0)], &[&v.slot], LANE_LOAD_TOKENS);
        assert_eq!(lane.size, 0);
        let lane = lane_view(&[(&v, 70_000)], &[&v.slot], LANE_LOAD_TOKENS);
        assert_eq!(lane.size, 1);
    }

    #[test]
    fn a_member_is_avoided_only_while_a_clean_replica_exists() {
        let lane = lane_of(&[LANE_LOAD_TOKENS, 0]);
        assert!(!lane_admits(true, &lane));
        assert!(lane_admits(false, &lane));
        let no_clean = lane_of(&[LANE_LOAD_TOKENS, LANE_LOAD_TOKENS]);
        assert!(lane_admits(true, &no_clean));
    }
}
