//! Shared helpers for stateless Responses e2e tests.

use serde_json::Value;

pub(super) fn events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).expect("Responses SSE JSON"))
        .collect()
}

pub(super) fn completed_response(result: &axum_test::TestResponse, stream: bool) -> Value {
    assert_eq!(result.status_code(), 200, "{}", result.text());
    assert_eq!(result.headers()["cache-control"], "no-store");
    let response = if stream {
        let events = events(&result.text());
        assert_eq!(events.first().unwrap()["type"], "response.created");
        assert_eq!(events.last().unwrap()["type"], "response.completed");
        for (sequence, event) in events.iter().enumerate() {
            assert_eq!(event["sequence_number"], sequence);
            assert_ne!(event["type"], "response.failed");
        }
        events.last().unwrap()["response"].clone()
    } else {
        result.json::<Value>()
    };
    assert_eq!(response["status"], "completed");
    response
}

pub(super) async fn assert_no_history(database: &database::Database, response: &Value) {
    let id = response["id"].as_str().expect("response ID");
    let id = uuid::Uuid::parse_str(id.strip_prefix("resp_").unwrap()).unwrap();
    let client = database.pool().get().await.unwrap();
    let row = client
        .query_one(
            "SELECT EXISTS(SELECT 1 FROM responses WHERE id = $1), \
             EXISTS(SELECT 1 FROM response_items WHERE response_id = $1)",
            &[&id],
        )
        .await
        .unwrap();
    assert!(
        !row.get::<_, bool>(0),
        "response history must not be stored"
    );
    assert!(
        !row.get::<_, bool>(1),
        "search and message items must not be stored"
    );
}
