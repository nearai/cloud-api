use super::ports;
use inference_providers::{ChatMessage, MessageRole};
use std::collections::{HashMap, HashSet};

/// Returns `Some(positions)` when a complete, unambiguous tool-result batch is
/// out of order relative to the preceding assistant message's `tool_calls`.
fn reorder_positions<'a>(
    call_ids: &[Option<&'a str>],
    result_ids: &[Option<&'a str>],
) -> Option<HashMap<&'a str, usize>> {
    if result_ids.len() < 2 || result_ids.len() != call_ids.len() {
        return None;
    }
    if call_ids.iter().zip(result_ids.iter()).all(|(c, r)| c == r) {
        return None;
    }

    let positions: HashMap<&'a str, usize> = call_ids
        .iter()
        .enumerate()
        .filter_map(|(index, id)| Some(((*id).filter(|id| !id.is_empty())?, index)))
        .collect();
    let mut seen = HashSet::with_capacity(result_ids.len());
    if result_ids.iter().all(|id| {
        id.and_then(|id| positions.get(id).copied())
            .is_some_and(|index| seen.insert(index))
    }) {
        Some(positions)
    } else {
        None
    }
}

/// Returns `true` if [`match_call_order`] would reorder any tool-result batch
/// in `messages`, without cloning message contents.
pub(super) fn will_reorder_completion_messages(messages: &[ports::CompletionMessage]) -> bool {
    for turn in messages.chunk_by(|_, next| next.role == "tool") {
        let [assistant, results @ ..] = turn else {
            continue;
        };
        if assistant.role != "assistant" {
            continue;
        }
        let Some(calls) = assistant.tool_calls.as_deref() else {
            continue;
        };
        let call_ids: Vec<Option<&str>> = calls.iter().map(|c| Some(c.id.as_str())).collect();
        let result_ids: Vec<Option<&str>> =
            results.iter().map(|r| r.tool_call_id.as_deref()).collect();
        if reorder_positions(&call_ids, &result_ids).is_some() {
            return true;
        }
    }
    false
}

/// Order complete, unambiguous tool result batches by the assistant's call IDs.
/// Returns `true` if any tool result batch was reordered.
pub(super) fn match_call_order(messages: &mut [ChatMessage]) -> bool {
    let mut changed = false;
    // Each group contains a message and the tool results immediately following it.
    for turn in messages.chunk_by_mut(|_, next| next.role == MessageRole::Tool) {
        let [assistant, results @ ..] = turn else {
            continue;
        };
        if assistant.role != MessageRole::Assistant {
            continue;
        }
        let Some(calls) = assistant.tool_calls.as_deref() else {
            continue;
        };
        let call_ids: Vec<Option<&str>> = calls.iter().map(|c| c.id.as_deref()).collect();
        let result_ids: Vec<Option<&str>> =
            results.iter().map(|r| r.tool_call_id.as_deref()).collect();
        if let Some(positions) = reorder_positions(&call_ids, &result_ids) {
            let owned_positions: HashMap<String, usize> = positions
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            results.sort_unstable_by_key(|result| {
                result
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| owned_positions.get(id).copied())
            });
            changed = true;
        }
    }
    changed
}
