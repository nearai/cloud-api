//! Public request schemas for client-managed tools.

use serde::Deserialize;
use utoipa::ToSchema;

#[derive(Deserialize, ToSchema)]
#[serde(tag = "type")]
pub enum StatelessResponseToolSchema {
    #[serde(rename = "function")]
    Function {
        name: String,
        description: Option<String>,
        parameters: Option<serde_json::Value>,
    },
    #[serde(rename = "custom")]
    Custom {
        name: String,
        description: Option<String>,
        format: Option<StatelessCustomToolFormatSchema>,
    },
    #[serde(rename = "namespace")]
    Namespace {
        name: String,
        description: Option<String>,
        tools: Vec<StatelessNamespacedToolSchema>,
    },
}

/// Namespace members are client-managed function or custom tools.
#[derive(Deserialize, ToSchema)]
#[serde(tag = "type")]
pub enum StatelessNamespacedToolSchema {
    #[serde(rename = "function")]
    Function {
        name: String,
        description: Option<String>,
        parameters: Option<serde_json::Value>,
    },
    #[serde(rename = "custom")]
    Custom {
        name: String,
        description: Option<String>,
        format: Option<StatelessCustomToolFormatSchema>,
    },
}

#[derive(Deserialize, ToSchema)]
#[serde(tag = "type")]
pub enum StatelessCustomToolFormatSchema {
    #[serde(rename = "text")]
    Text,
    /// The typed Chat adapter supports the Codex exec Lark source grammar.
    /// Other grammars require a native Responses backend that supports them.
    #[serde(rename = "grammar")]
    Grammar { syntax: String, definition: String },
}

#[derive(Deserialize, ToSchema)]
#[serde(untagged)]
pub enum StatelessToolChoiceSchema {
    Mode(StatelessToolChoiceModeSchema),
    Function {
        #[serde(rename = "type")]
        type_: StatelessFunctionToolTypeSchema,
        name: String,
        namespace: Option<String>,
    },
    Custom {
        #[serde(rename = "type")]
        type_: StatelessCustomToolTypeSchema,
        name: String,
        namespace: Option<String>,
    },
    /// Legacy Chat-style named function choice is also accepted.
    LegacyFunction {
        #[serde(rename = "type")]
        type_: StatelessFunctionToolTypeSchema,
        function: services::responses::models::ResponseToolChoiceFunction,
        namespace: Option<String>,
    },
}

#[derive(Deserialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum StatelessToolChoiceModeSchema {
    Auto,
    None,
    Required,
}

#[derive(Deserialize, ToSchema)]
pub enum StatelessFunctionToolTypeSchema {
    #[serde(rename = "function")]
    Function,
}

#[derive(Deserialize, ToSchema)]
pub enum StatelessCustomToolTypeSchema {
    #[serde(rename = "custom")]
    Custom,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use utoipa::PartialSchema;

    #[test]
    fn typed_schema_exposes_only_client_managed_tools_and_namespaces() {
        let schema = serde_json::to_value(StatelessResponseToolSchema::schema()).unwrap();
        let variants = schema["oneOf"].as_array().unwrap();
        for removed in ["web_search", "web_context_search"] {
            assert!(!variants
                .iter()
                .any(|variant| variant["properties"]["type"]["enum"] == json!([removed])));
        }
        let namespace = serde_json::to_value(StatelessNamespacedToolSchema::schema()).unwrap();
        let names: Vec<_> = namespace["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|variant| variant["properties"]["type"]["enum"].clone())
            .collect();
        assert_eq!(names, vec![json!(["function"]), json!(["custom"])]);
    }
}
