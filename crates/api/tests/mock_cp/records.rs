//! Checks every record the tier sees against the events crate's contract.

/// `body` as JSON, after checking it against the JSON Schema the events crate generates (the
/// committed `schema/events-v3.schema.json`) and decoding it with the crate's strict decoder.
pub fn checked(body: &str) -> serde_json::Value {
    let value: serde_json::Value = serde_json::from_str(body).expect("a JSON record");
    let schema = cloud_platform_events::manifest::schema();
    let validator = jsonschema::validator_for(&schema).expect("the generated schema compiles");
    let errors: Vec<String> = validator
        .iter_errors(&value)
        .map(|error| error.to_string())
        .collect();
    assert!(errors.is_empty(), "a record breaks the schema: {errors:?}");
    cloud_platform_events::manifest::decode(body.as_bytes()).expect("the crate decodes it");
    assert!(body.len() <= cloud_platform_events::v3::MAX_RECORD_BYTES);
    value
}
