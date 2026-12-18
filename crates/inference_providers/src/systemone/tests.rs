use super::*;
use serde_json::json;

fn request() -> SystemOneRequest {
    serde_json::from_value(json!({
        "model":"jev-latest", "state":{"message":"Refund please"},
        "questions":{
            "billing":{"type":"noul","instructions":"Is this about billing?"},
            "route":{"type":"choice","instructions":"Which team should handle this?","criteria":{"billing":null,"other":"Other requests"}},
            "urgency":{"type":"score","instructions":"How urgent is this?","criteria":["low",{"label":"high"}]},
            "receipt":{"type":"box","instructions":"Locate the receipt."}
        }
    }))
    .unwrap()
}

fn response() -> serde_json::Value {
    json!({
        "model":"jev-1.13.0",
        "answers":{
            "billing":{"type":"noul","noul":0.9},
            "route":{"type":"choice","choice":"billing","confidence":0.9,
                "probabilities":{"billing":0.9,"other":0.1}},
            "urgency":{"type":"score","score":0.6,"confidence":0.8,
                "probabilities":{"0":0.4,"1":0.6},"legend":{"0":"low","1":{"label":"high"}}},
            "receipt":{"type":"box","box":{"top":0.1,"bottom":0.9,"left":0.2,"right":0.8}}
        },
        "usage":{"input_tokens":120,"output_tokens":3}
    })
}

#[test]
fn mixed_questions_preserve_exact_response_bytes_and_extensions() {
    let req = request();
    req.validate().unwrap();
    let mut value = response();
    value["future_field"] = json!({"keep":true});
    let raw = serde_json::to_vec_pretty(&value).unwrap();
    let parsed = SystemOneResponseWithBytes::parse(raw.clone(), &req).unwrap();
    assert_eq!(parsed.raw_bytes, raw);
    assert!(parsed.response.id.is_none());
    assert!(parsed.provider_decision_id().is_err());
}

#[test]
fn question_instructions_preserve_structured_content() {
    for question in request().questions.values() {
        let mut value = serde_json::to_value(question).unwrap();
        for instructions in [
            json!("Evaluate the request."),
            json!({"task":"Evaluate the request."}),
            json!(["Evaluate the request.", {"context":"Support ticket"}]),
        ] {
            value["instructions"] = instructions.clone();
            let parsed: Question = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(
                serde_json::to_value(parsed).unwrap()["instructions"],
                instructions
            );
        }
    }
}

#[test]
fn json_image_assets_preserve_references_and_optional_type() {
    for format in ["png", "jpg", "jpeg"] {
        for include_type in [false, true] {
            let mut value = serde_json::to_value(request()).unwrap();
            value["state"] = json!({"photo": "receipt-ref"});
            value["questions"]["receipt"]["instructions"] = json!("Locate receipt-ref");
            value["assets"] = json!({"receipt-ref": {
                "format": format, "data_base64": "Zml4dHVyZQ=="
            }});
            if include_type {
                value["assets"]["receipt-ref"]["type"] = json!("image");
            }
            let parsed: SystemOneRequest = serde_json::from_value(value.clone()).unwrap();
            parsed.validate().unwrap();
            assert_eq!(serde_json::to_value(parsed).unwrap(), value);
        }
    }
    assert!(serde_json::to_value(request())
        .unwrap()
        .get("assets")
        .is_none());
}

#[test]
fn rejects_multipart_asset_fields_and_invalid_json_asset_shapes() {
    for asset in [
        json!({"part": "photo"}),
        json!({"format": "png", "data_base64": "Zml4dHVyZQ==", "part": "photo"}),
        json!({"format": "webp", "data_base64": "Zml4dHVyZQ=="}),
        json!({"type": "audio", "format": "png", "data_base64": "Zml4dHVyZQ=="}),
        json!({"format": "png"}),
        json!({"format": "png", "data_base64": 12}),
    ] {
        let mut value = serde_json::to_value(request()).unwrap();
        value["assets"] = json!({"photo": asset});
        assert!(serde_json::from_value::<SystemOneRequest>(value).is_err());
    }
}

#[test]
fn rejects_invalid_question_shapes_and_bounds() {
    for patch in [
        json!({"type":"unknown"}),
        json!({"type":"choice","instructions":"Choose a team.","criteria":{}}),
        json!({"type":"score","instructions":"Rate urgency.","criteria":[]}),
        json!({"type":"score","instructions":"Rate urgency.","criteria":vec!["level";27]}),
        json!({"type":"noul","instructions":"Is this urgent?","extra":"ignored?"}),
        json!({"type":"box","instructions":"Locate the receipt.","criteria":[]}),
    ] {
        let value = json!({"model":"jev","state":"content","questions":{"q":patch}});
        assert!(serde_json::from_value::<SystemOneRequest>(value)
            .map(|r| r.validate().is_err())
            .unwrap_or(true));
    }
    for state in [json!(null), json!(12), json!(true)] {
        assert!(serde_json::from_value::<SystemOneRequest>(json!({
            "model":"jev","state":state,"questions":{"q":{"type":"noul","instructions":"Is this urgent?"}}
        }))
        .is_err());
    }
}

#[test]
fn rejects_unbillable_or_mismatched_provider_results() {
    let cases = [
        ("/usage/input_tokens", json!(-1)),
        ("/usage/output_tokens", json!(i32::MAX)),
        ("/answers/billing/noul", json!(1.1)),
        ("/answers/route/choice", json!("unknown")),
        ("/answers/urgency/score", json!(2)),
        ("/answers/receipt", json!({"type":"noul","noul":0.9})),
        (
            "/answers/receipt/box",
            json!({"top":0.1,"bottom":0.9,"left":0.2}),
        ),
        ("/answers/receipt/box/top", json!("0.1")),
        ("/answers/receipt/box/right", json!(null)),
        (
            "/answers/receipt",
            json!({"type":"box","box":{"top":0.1,"bottom":0.9,"left":0.2,"right":0.8},"confidence":"high"}),
        ),
        ("/answers", json!({})),
    ];
    for (path, replacement) in cases {
        let mut value = response();
        *value.pointer_mut(path).unwrap() = replacement;
        assert!(
            SystemOneResponseWithBytes::parse(serde_json::to_vec(&value).unwrap(), &request())
                .is_err(),
            "{path}"
        );
    }
}

#[test]
fn box_answers_accept_optional_confidence_and_unconstrained_numeric_edges() {
    for confidence in [None, Some(0.9)] {
        let mut value = response();
        // OpenRouter's schema does not require normalized or ordered edges.
        value["answers"]["receipt"]["box"] =
            json!({"top":10.0,"bottom":-1.0,"left":0.5,"right":0.5});
        if let Some(confidence) = confidence {
            value["answers"]["receipt"]["confidence"] = json!(confidence);
        }
        let raw = serde_json::to_vec_pretty(&value).unwrap();
        let parsed = SystemOneResponseWithBytes::parse(raw.clone(), &request()).unwrap();
        assert_eq!(parsed.raw_bytes, raw);
        match &parsed.response.answers["receipt"] {
            Answer::Box {
                confidence: actual, ..
            } => assert_eq!(*actual, confidence),
            answer => panic!("expected Box answer, got {answer:?}"),
        }
    }
}

#[test]
fn generation_ids_preserve_opaque_values() {
    for id in [
        "decision-123_abc",
        "gen.abc",
        "urn:decision:123",
        "a/b",
        "q?x=y",
    ] {
        let mut value = response();
        value["id"] = json!(id);
        let raw = serde_json::to_vec(&value).unwrap();
        let parsed = SystemOneResponseWithBytes::parse(raw.clone(), &request()).unwrap();
        assert_eq!(parsed.decision_id.as_deref(), Some(id));
        assert_eq!(parsed.provider_decision_id().unwrap(), id);
        assert_eq!(parsed.raw_bytes, raw);
    }
}

#[test]
fn generation_ids_require_nonempty_http_header_values() {
    for id in ["", "id\r\ninjected:yes", "id\0"] {
        let mut value = response();
        value["id"] = json!(id);
        assert!(
            SystemOneResponseWithBytes::parse(serde_json::to_vec(&value).unwrap(), &request())
                .is_err()
        );
    }
}

#[test]
fn generation_ids_fit_receipt_and_usage_database_columns() {
    for (length, valid) in [(255, true), (256, false)] {
        let id = "a".repeat(length);
        let mut value = response();
        value["id"] = json!(id);
        let parsed =
            SystemOneResponseWithBytes::parse(serde_json::to_vec(&value).unwrap(), &request());
        assert_eq!(parsed.is_ok(), valid, "length {length}");
    }
}

#[test]
fn named_questions_and_choice_criteria_keep_wire_order() {
    let input = r#"{"model":"example/decision","state":{"z":"last","a":"first"},"questions":{
        "z":{"type":"choice","criteria":{"third":null,"first":null,"second":null}},
        "a":{"type":"noul","criteria":{"false":"no"}}}}"#;
    let request: SystemOneRequest = serde_json::from_str(input).unwrap();
    request.validate().unwrap();
    let wire = serde_json::to_string(&request).unwrap();
    assert!(wire.contains(r#""state":{"z":"last","a":"first"}"#));
    assert!(wire.contains(r#""questions":{"z":{"type":"choice","criteria":{"third":null,"first":null,"second":null}},"a":"#));
    let answer = json!({"model":"example/decision","usage":{"input_tokens":8,"output_tokens":2},
        "answers":{"z":{"type":"choice","choice":"third","confidence":0.7,
            "probabilities":{"first":0.2,"second":0.1,"third":0.7}},"a":{"type":"noul","noul":0.8}}});
    SystemOneResponseWithBytes::parse(serde_json::to_vec(&answer).unwrap(), &request).unwrap();
    let mut wrong = answer;
    wrong["answers"]["z"]["probabilities"] = json!({"first":0.2, "x":0.1, "third":0.7});
    assert!(
        SystemOneResponseWithBytes::parse(serde_json::to_vec(&wrong).unwrap(), &request).is_err()
    );
}

fn prepare(input: serde_json::Value) -> Result<SystemOneRequest, &'static str> {
    let mut request: SystemOneRequest =
        serde_json::from_value(input).map_err(|_| "invalid shape")?;
    request.prepare_for_inference()?;
    Ok(request)
}

fn with_options(options: serde_json::Value) -> serde_json::Value {
    let mut input = json!({"model":"example/decision", "state":{"items":["x","y","z"]},
        "questions":{"q":{"type":"noul","criteria":{"true":"yes"}}}});
    input
        .as_object_mut()
        .unwrap()
        .extend(options.as_object().unwrap().clone());
    input
}

#[test]
fn options_can_be_top_level_or_scoped_to_the_gateway_or_model_namespace() {
    let options = json!({"reasoning":"on","latency_mode":"quality",
        "tags":{"t":{"questions":["q"]}},"sort":{"s":{"items":"items","instructions":"alphabetical"}}});
    for scope in ["near-ai", "example"] {
        let request = prepare(with_options(
            json!({"reasoning":"on","provider":{"options":{(scope):options}}}),
        ))
        .unwrap();
        assert_eq!(
            serde_json::to_value(request).unwrap(),
            with_options(options.clone())
        );
        let null_scope =
            prepare(with_options(json!({"provider":{"options":{(scope):null}}}))).unwrap();
        assert!(null_scope.reasoning.is_none());
    }
    for invalid in [
        json!({"provider":{"options":{"other":options}}}),
        json!({"provider":{"options":{"other":null}}}),
        json!({"provider":{"options":{"example":{"reasoning":"typo"}}}}),
        json!({"provider":{"options":{"near-ai":{"unknown":true}}}}),
        json!({"provider":{"order":["x"],"options":{}}}),
        json!({"provider":{"options":{"example":{"reasoning":"on"},"near-ai":{"reasoning":"off"}}}}),
        json!({"latency_mode":"fast","provider":{"options":{"near-ai":{"latency_mode":"quality"}}}}),
        json!({"grounding":{}}),
        json!({"provider":{"options":{"near-ai":{"grounding":{}}}}}),
        json!({"tags":{"t":{"questions":["q","q"]}}}),
        json!({"tags":{"t":{"questions":["unknown"]}}}),
        json!({"sort":{"q":{"items":"items","instructions":"a"}}}),
        json!({"sort":{"s":{"items":"missing","instructions":"a"}}}),
        json!({"sort":{"s":{"items":"items","instructions":"  "}}}),
        json!({"sort":{"s":{"items":"items","instructions":"a","extra":1}}}),
    ] {
        assert!(prepare(with_options(invalid)).is_err());
    }
}

#[test]
fn sorts_require_a_complete_permutation_and_preserve_signed_bytes() {
    for (state, ids) in [
        (json!(["x", "y", "z"]), json!(["2", "0", "1"])),
        (
            json!({"red":3,"blue":4,"green":5}),
            json!(["green", "red", "blue"]),
        ),
    ] {
        let request = prepare(with_options(
            json!({"state":state, "sort":{"rank":{"instructions":"ascending"}}}),
        ))
        .unwrap();
        let mut answer = json!({"id":"generation-1","model":"example/decision",
            "answers":{"q":{"type":"noul","noul":0.8,"confidence":0.8},
                       "rank":{"type":"sort","sorted":ids,"confidence":0.7}},
            "usage":{"input_tokens":11,"output_tokens":7}});
        let raw = serde_json::to_vec_pretty(&answer).unwrap();
        let verified = SystemOneResponseWithBytes::parse(raw.clone(), &request).unwrap();
        assert_eq!(verified.raw_bytes, raw);
        for bad in [
            json!({"type":"choice","choice":ids[0],"confidence":0.7,"probabilities":{}}),
            json!({"type":"sort","sorted":[ids[0]]}),
            json!({"type":"sort","sorted":[ids[0],ids[1],ids[1]]}),
            json!({"type":"sort","sorted":[ids[0],ids[1],"unknown"]}),
            json!({"type":"sort","sorted":ids,"confidence":1.1}),
        ] {
            answer["answers"]["rank"] = bad;
            assert!(SystemOneResponseWithBytes::parse(
                serde_json::to_vec(&answer).unwrap(),
                &request
            )
            .is_err());
        }
        answer["answers"].as_object_mut().unwrap().remove("rank");
        assert!(
            SystemOneResponseWithBytes::parse(serde_json::to_vec(&answer).unwrap(), &request)
                .is_err()
        );
    }
}

#[test]
fn criteria_bounds_and_provider_specific_hints() {
    for n in [10, 11, 26, 27] {
        let input =
            with_options(json!({"questions":{"q":{"type":"score","criteria":vec!["level";n]}}}));
        assert_eq!(prepare(input).is_ok(), n <= 26);
    }
    for n in [1, 255, 256] {
        let choices: serde_json::Map<_, _> = (0..n).map(|i| (i.to_string(), json!(null))).collect();
        let result = prepare(with_options(
            json!({"questions":{"q":{"type":"choice","criteria":choices}}}),
        ));
        assert_eq!(result.is_ok(), n <= 255);
        if let Ok(request) = result {
            assert_eq!(request.validation_hint().is_some(), n == 1);
        }
    }
    for n in [64, 65] {
        let questions: serde_json::Map<_, _> = (0..n)
            .map(|i| (i.to_string(), json!({"type":"noul","instructions":"check"})))
            .collect();
        let request = prepare(with_options(json!({"questions":questions}))).unwrap();
        assert_eq!(request.validation_hint().is_some(), n > 64);
    }
    for (patch, expected) in [
        (
            json!({"questions":{"q":{"type":"box","instructions":"locate"}}}),
            Some("This model may not support box questions"),
        ),
        (
            json!({"questions":{"q":{"type":"choice","criteria":{"":null,"b":null}}}}),
            Some("Choice option names must not be empty"),
        ),
        (
            json!({"state":{"items":["ok","  "]},"sort":{"s":{"items":"items","instructions":"a"}}}),
            Some("Sort items must not be empty"),
        ),
        (
            json!({"state":{"items":{"a":"ok","b":null}},"sort":{"s":{"items":"items","instructions":"a"}}}),
            Some("Sort items must not be empty"),
        ),
        // Two single-choice questions share one cause, so the hint stays specific.
        (
            json!({"questions":{
                "a":{"type":"choice","criteria":{"only":null}},
                "b":{"type":"choice","criteria":{"only":null}}
            }}),
            Some("Try at least two choice options"),
        ),
        // Competing causes return None rather than guessing the wrong field.
        (
            json!({"questions":{
                "a":{"type":"choice","criteria":{"only":null}},
                "b":{"type":"box","instructions":"locate"}
            }}),
            None,
        ),
        (
            json!({"questions":{"q":{"type":"choice","criteria":{"":null}}}}),
            None,
        ),
    ] {
        let request = prepare(with_options(patch)).unwrap();
        assert_eq!(request.validation_hint(), expected);
    }
}

#[test]
fn hosted_jev_still_requires_instructions_and_its_original_score_limit() {
    for q in [
        json!({"type":"noul","criteria":{"true":"yes"}}),
        json!({"type":"choice","criteria":{"one":null,"two":null}}),
        json!({"type":"score","criteria":["low","high"]}),
        json!({"type":"score","instructions":"rate","criteria":vec!["level";11]}),
    ] {
        let mut request = prepare(with_options(json!({"questions":{"q":q}}))).unwrap();
        request.model = "typesafe/jev-1.13".into();
        assert!(request.prepare_for_inference().is_err());
    }
    let mut request = request();
    request.model = "typesafe/jev-1.13".into();
    request.prepare_for_inference().unwrap();
    request.reasoning = Some(DecisionReasoning::Auto);
    assert!(request.prepare_for_inference().is_err());
}
