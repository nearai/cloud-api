use crate::stack::Stack;
use serde_json::json;

#[tokio::test]
async fn smoke() {
    let stack = Stack::start().await;
    let (key, _grant) = stack.tenant("smoke").await;
    let response = stack
        .chat(&key, json!({"model": crate::common::E2E_QWEN_MODEL_NAME, "messages": [{"role":"user","content":"hi"}]}))
        .await;
    println!("{} {}", response.status_code(), response.text());
    let usage = stack.published(1).await;
    println!("{usage:?}");
}
