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

/// The quantity of `meter` in a usage record, if the record has that line.
pub fn qty(record: &serde_json::Value, meter: &str) -> Option<u64> {
    record["payload"]["meters"]
        .as_array()?
        .iter()
        .find(|line| line["meter"] == meter)
        .and_then(|line| line["qty"].as_u64())
}

/// The producer gross and `cost_micro` of a usage record's meters at the price list of the
/// admit fixture ([`crate::admit::allowed`]; every candidate has the same list), computed
/// with the events crate's functions.
pub fn fixture_cost(record: &serde_json::Value) -> (i64, u64) {
    use cloud_platform_events::money;
    let prices = &crate::admit::allowed(crate::admit::route(1))
        .admission
        .prices[0];
    let lines: Vec<i64> = record["payload"]["meters"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|line| {
            let price = prices
                .iter()
                .find(|price| price.meter.as_str() == line["meter"].as_str().unwrap())
                .expect("every metered line is priced");
            money::line_gross_nano(line["qty"].as_u64().unwrap(), price.price_per_m_nano as i64)
                .unwrap()
        })
        .collect();
    let gross = money::gross_nano(&lines).expect("no overflow");
    (gross, money::cost_micro(gross).expect("a positive gross"))
}

/// Every record is a `not_billed` final: an admitted request that ended with nothing billed.
pub fn assert_not_billed(records: &[serde_json::Value]) {
    for record in records {
        assert_eq!(record["payload"]["status"], "not_billed", "{record}");
        assert_eq!(
            record["payload"]["meters"],
            serde_json::json!([]),
            "{record}"
        );
        assert_eq!(record["payload"]["admission"]["final"], true, "{record}");
        assert_eq!(record["payload"]["admission"]["cost_micro"], 0, "{record}");
    }
}
