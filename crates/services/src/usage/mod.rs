mod features;
pub mod ports;
pub mod provider_attribution;
pub mod reporting;
pub mod text_pricing;

pub use features::admission_error_type;
pub use ports::*;
pub use provider_attribution::*;
pub use reporting::*;
pub use text_pricing::*;
use uuid::Uuid;

/// Dedicated UUID v5 namespace for `inference_id`s derived from external `id`s
/// submitted via `POST /v1/internal/usage`. The internal inference pipeline uses the
/// request's own id (a UUIDv7); ids it once derived from provider request ids lived under
/// `Uuid::NAMESPACE_DNS`. A different namespace UUID here keeps the spaces disjoint
/// regardless of input — no shape of provider id (even one that happens to mimic a previous
/// string-prefix scheme) can collide with an externally-submitted record's hash.
///
/// Generated once via `uuid5(NAMESPACE_DNS, "external-usage.cloud-api.near.ai")`
/// and embedded as a constant so the value never drifts.
pub(crate) const EXTERNAL_USAGE_ID_NAMESPACE: Uuid =
    Uuid::from_u128(0x1966acaf_9f95_5dab_b8f0_03a51c091314);

/// Anthropic's five-minute prompt-cache write rate is 1.25x the ordinary
/// input rate. Prices use integer nano-dollars, so round half-up when the
/// multiplier lands between representable values.
pub fn five_minute_cache_write_rate(input_cost_per_token: i64) -> Option<i64> {
    if input_cost_per_token < 0 {
        return None;
    }
    input_cost_per_token
        .checked_mul(5)?
        .checked_add(2)?
        .checked_div(4)
}

#[cfg(test)]
mod tests {
    use super::{five_minute_cache_write_rate, UsageError};

    fn discount(fraction: f64) -> super::UsageDiscount {
        super::UsageDiscount::from_fraction(fraction)
            .expect("valid fraction")
            .expect("non-zero discount")
    }

    #[test]
    fn usage_discount_parses_fractions_to_basis_points() {
        assert_eq!(discount(0.2).basis_points(), 2_000);
        assert_eq!(discount(0.15).basis_points(), 1_500);
        assert_eq!(discount(0.0001).basis_points(), 1);
        assert_eq!(discount(0.9999).basis_points(), 9_999);
        assert_eq!(discount(0.2).fraction(), 0.2);
        // Zero is "no discount", not a discount of zero.
        assert_eq!(super::UsageDiscount::from_fraction(0.0).unwrap(), None);
    }

    #[test]
    fn usage_discount_rejects_unusable_fractions() {
        for bad in [1.0, 2.0, -0.2, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    super::UsageDiscount::from_fraction(bad),
                    Err(UsageError::ValidationError(_))
                ),
                "{bad}"
            );
        }
        // Finer than a basis point would silently bill a different rate.
        assert!(matches!(
            super::UsageDiscount::from_fraction(0.12345),
            Err(UsageError::ValidationError(_))
        ));
        // Below 1 but rounding to 10_000 bp would record free rows.
        assert!(matches!(
            super::UsageDiscount::from_fraction(0.999_999_999_95),
            Err(UsageError::ValidationError(_))
        ));
        assert!(matches!(
            super::UsageDiscount::from_fraction(0.99995),
            Err(UsageError::ValidationError(_))
        ));
    }

    #[test]
    fn usage_discount_rounds_half_up_in_nano_dollars() {
        // The GLM 5.3 Flash list rates (nano-dollars per token) at 20% off.
        assert_eq!(discount(0.2).apply(150).unwrap(), 120);
        assert_eq!(discount(0.2).apply(500).unwrap(), 400);
        assert_eq!(discount(0.2).apply(35).unwrap(), 28);
        // 15% off 35 = 29.75 → 30; half up: 50% of 1 = 0.5 → 1, 50% of 3 = 1.5 → 2.
        assert_eq!(discount(0.15).apply(35).unwrap(), 30);
        assert_eq!(discount(0.5).apply(1).unwrap(), 1);
        assert_eq!(discount(0.5).apply(3).unwrap(), 2);
        assert_eq!(discount(0.2).apply(0).unwrap(), 0);
        // Large amounts do not overflow the intermediate product.
        assert_eq!(
            discount(0.2).apply(i64::MAX).unwrap(),
            7_378_697_629_483_820_646
        );
        assert!(matches!(
            discount(0.2).apply(-1),
            Err(UsageError::ValidationError(_))
        ));
    }

    #[test]
    fn usage_discount_records_list_amounts_in_billing_details() {
        let discounted = discount(0.2)
            .apply_to_costs(100_000_000, 100_000_000, None)
            .unwrap();
        assert_eq!(discounted.input_cost, 80_000_000);
        assert_eq!(discounted.output_cost, 80_000_000);
        assert_eq!(discounted.total_cost, 160_000_000);
        assert_eq!(
            discounted.billing_details,
            serde_json::json!({
                "discount": {
                    "discount_to_user": 0.2,
                    "basis_points": 2000,
                    "list_input_cost": 100_000_000i64,
                    "list_output_cost": 100_000_000i64,
                    "list_total_cost": 200_000_000i64,
                }
            })
        );
    }

    #[test]
    fn usage_discount_merges_into_an_existing_pricing_snapshot() {
        let snapshot = serde_json::json!({ "actual_tier": "default", "context_band": "short" });
        let discounted = discount(0.25)
            .apply_to_costs(400, 0, Some(snapshot))
            .unwrap();
        assert_eq!(discounted.input_cost, 300);
        assert_eq!(discounted.output_cost, 0);
        assert_eq!(discounted.total_cost, 300);
        assert_eq!(discounted.billing_details["actual_tier"], "default");
        assert_eq!(discounted.billing_details["context_band"], "short");
        assert_eq!(discounted.billing_details["discount"]["basis_points"], 2500);
        assert_eq!(
            discounted.billing_details["discount"]["list_total_cost"],
            400
        );
    }

    #[test]
    fn five_minute_cache_write_rate_rounds_half_up() {
        assert_eq!(five_minute_cache_write_rate(4), Some(5));
        assert_eq!(five_minute_cache_write_rate(250), Some(313));
        assert_eq!(five_minute_cache_write_rate(251), Some(314));
        assert_eq!(five_minute_cache_write_rate(-1), None);
        assert_eq!(five_minute_cache_write_rate(i64::MAX), None);
    }

    /// `POST /v1/internal/usage` derives `inference_id` from a caller-visible id with UUID v5,
    /// as the internal pipeline once did from provider ids (now it uses the request's own
    /// UUIDv7). To keep the sources from sharing a slot, externally-submitted ids are hashed
    /// under a dedicated namespace UUID. This test pins that invariant against the earlier
    /// derivation and against a request id.
    #[test]
    fn test_external_id_hash_cannot_collide_with_internal_pipeline() {
        use uuid::Uuid;

        // The derivation earlier records were written under.
        let hash_inference_id_to_uuid =
            |provider_id: &str| Uuid::new_v5(&Uuid::NAMESPACE_DNS, provider_id.as_bytes());

        // Real provider id formats observed in production responses, plus
        // a few adversarial shapes designed to defeat a naive string-prefix
        // scheme (e.g. an upstream id that already looks like our prefix).
        let provider_ids = [
            "chatcmpl-9e51f8ac5b4f4a01",
            "msg_01A47sZNMt7DYxzNVKKjLe8A",
            "resp_01abcd",
            "id-without-prefix",
            // Adversarial: an upstream provider id that mirrors the
            // previous string-prefix scheme. With a dedicated namespace
            // UUID this is still safe; under a `"api:" + id` scheme,
            // internal `"api:foo"` and external `"foo"` would collide.
            "api:foo",
            "api:chatcmpl-9e51f8ac5b4f4a01",
        ];

        for raw_id in provider_ids {
            // Internal pipeline: hash_inference_id_to_uuid (NAMESPACE_DNS).
            let internal_uuid = hash_inference_id_to_uuid(raw_id);
            // External submission: dedicated namespace UUID.
            let external_uuid =
                Uuid::new_v5(&super::EXTERNAL_USAGE_ID_NAMESPACE, raw_id.as_bytes());
            assert_ne!(
                internal_uuid, external_uuid,
                "external POST /v1/internal/usage with id={raw_id:?} must hash to a different \
                 inference_id than the internal pipeline writes for the same provider id"
            );
        }

        // Cross-direction regression: an external submission of `"foo"`
        // must not collide with an internal pipeline record whose raw
        // provider id is `"api:foo"` (the shape that would have broken
        // the earlier string-prefix scheme).
        let internal_with_legacy_prefix = hash_inference_id_to_uuid("api:foo");
        let external_plain = Uuid::new_v5(&super::EXTERNAL_USAGE_ID_NAMESPACE, b"foo");
        assert_ne!(
            internal_with_legacy_prefix, external_plain,
            "internal raw=\"api:foo\" and external id=\"foo\" must hash to disjoint inference_ids"
        );

        // A request id is a UUIDv7, never a v5 hash.
        assert_eq!(Uuid::now_v7().get_version_num(), 7);
        assert_eq!(external_plain.get_version_num(), 5);

        // Two external submissions of the same id must still collide so
        // the endpoint's idempotency contract is preserved.
        let dup_a = Uuid::new_v5(
            &super::EXTERNAL_USAGE_ID_NAMESPACE,
            b"chatcmpl-9e51f8ac5b4f4a01",
        );
        let dup_b = Uuid::new_v5(
            &super::EXTERNAL_USAGE_ID_NAMESPACE,
            b"chatcmpl-9e51f8ac5b4f4a01",
        );
        assert_eq!(dup_a, dup_b);
    }
}
