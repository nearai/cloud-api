use inference_providers::{ChatMessage, MessageRole};
use std::collections::{HashMap, HashSet};

/// Order complete, unambiguous tool result batches by the assistant's call IDs.
/// Returns `true` if any tool result batch was reordered.
pub(super) fn match_call_order(messages: &mut [ChatMessage]) -> bool {
    let mut changed = false;
    // Each group contains a message and the tool results immediately following it.
    for turn in messages.chunk_by_mut(|_, next| next.role == MessageRole::Tool) {
        let [assistant, results @ ..] = turn else {
            continue;
        };
        let Some(calls) = assistant.tool_calls.as_deref() else {
            continue;
        };
        if assistant.role != MessageRole::Assistant
            || results.len() < 2
            || results.len() != calls.len()
        {
            continue;
        }
        if calls
            .iter()
            .zip(results.iter())
            .all(|(c, r)| c.id == r.tool_call_id)
        {
            continue;
        }

        let positions: HashMap<_, _> = calls
            .iter()
            .enumerate()
            .filter_map(|(index, call)| {
                Some((call.id.as_deref().filter(|id| !id.is_empty())?, index))
            })
            .collect();
        let position =
            |result: &ChatMessage| positions.get(result.tool_call_id.as_deref()?).copied();
        let mut seen = HashSet::with_capacity(results.len());
        if results
            .iter()
            .all(|r| position(r).is_some_and(|index| seen.insert(index)))
        {
            results.sort_unstable_by_key(position);
            changed = true;
        }
    }
    changed
}
