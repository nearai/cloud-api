//! End-to-end tests for organization credit type tracking feature.
//!
//! Tests the ability to track different types of credits
//! with optional source tracking and multi-currency support.

use crate::common::*;

/// Test adding various credit types with different sources and currencies
#[tokio::test]
async fn test_add_credits_variations() {
    let server = setup_test_server().await;
    let org = create_org(&server).await;

    // Test cases: (credit_type, source, amount, currency, expected_currency)
    let test_cases = [
        ("grant", Some("nearai"), 10_000_000_000i64, "USD", "USD"),
        ("payment", Some("stripe"), 50_000_000_000i64, "USD", "USD"),
        (
            "staking_farm",
            Some("house-of-stake"),
            20_000_000_000i64,
            "USD",
            "USD",
        ),
        (
            "postpay",
            Some("contract"),
            10_000_000_000_000_000i64,
            "USD",
            "USD",
        ),
        (
            "payment",
            Some("hot-pay"),
            100_000_000_000i64,
            "USDT",
            "USDT",
        ),
        ("payment", None, 25_000_000_000i64, "USD", "USD"),
        ("grant", Some("nearai"), 15_000_000_000i64, "usd", "USD"), // lowercase currency
    ];

    for (credit_type, source, amount, currency, expected_currency) in test_cases {
        let response = add_credits_with_type(
            &server,
            &org.id,
            credit_type,
            source,
            amount,
            currency,
            &get_session_id(),
        )
        .await;

        assert_eq!(response.credit_type.as_str(), credit_type);
        assert_eq!(response.source.as_deref(), source);
        assert_eq!(response.spend_limit.amount, amount);
        assert_eq!(response.spend_limit.currency, expected_currency);
        assert_eq!(response.spend_limit.scale, 9);
    }
}
