//! Unit cases for the stable-offset pagination helper in `common`. They live in the
//! database tier's binary so the DB-free tier, which also compiles `common`, does not run them.

use crate::common::{collect_stable_offset_pages, OffsetPage};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[tokio::test]
async fn restarts_after_removal_shifts_a_row_before_the_next_offset() {
    let rows = Arc::new(Mutex::new(vec!["a", "b", "c"]));
    let mutate_after_first_page = Arc::new(AtomicBool::new(true));

    let snapshot = collect_stable_offset_pages(
        2,
        std::time::Duration::from_secs(1),
        {
            let rows = Arc::clone(&rows);
            let mutate_after_first_page = Arc::clone(&mutate_after_first_page);
            move |offset, limit| {
                let rows = Arc::clone(&rows);
                let mutate_after_first_page = Arc::clone(&mutate_after_first_page);
                async move {
                    let mut rows = rows.lock().unwrap();
                    let total = rows.len() as i64;
                    let items = rows
                        .iter()
                        .skip(offset as usize)
                        .take(limit as usize)
                        .copied()
                        .collect();

                    if offset == 0 && mutate_after_first_page.swap(false, Ordering::SeqCst) {
                        rows.remove(0);
                    }

                    OffsetPage { items, total }
                }
            }
        },
        |item| *item,
    )
    .await
    .unwrap();

    assert_eq!(snapshot, vec!["b", "c"]);
}

#[tokio::test]
async fn reconciles_equal_totals_after_a_delete_and_insert() {
    let rows = Arc::new(Mutex::new(vec!["a", "b", "c"]));
    let mutate_after_first_page = Arc::new(AtomicBool::new(true));

    let snapshot = collect_stable_offset_pages(
        2,
        std::time::Duration::from_secs(1),
        {
            let rows = Arc::clone(&rows);
            let mutate_after_first_page = Arc::clone(&mutate_after_first_page);
            move |offset, limit| {
                let rows = Arc::clone(&rows);
                let mutate_after_first_page = Arc::clone(&mutate_after_first_page);
                async move {
                    let mut rows = rows.lock().unwrap();
                    let total = rows.len() as i64;
                    let items = rows
                        .iter()
                        .skip(offset as usize)
                        .take(limit as usize)
                        .copied()
                        .collect();

                    if offset == 0 && mutate_after_first_page.swap(false, Ordering::SeqCst) {
                        rows.remove(0);
                        rows.push("d");
                    }

                    OffsetPage { items, total }
                }
            }
        },
        |item| *item,
    )
    .await
    .unwrap();

    assert_eq!(snapshot, vec!["b", "c", "d"]);
}
