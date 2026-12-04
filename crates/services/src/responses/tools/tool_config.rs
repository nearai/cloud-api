//! Tool Configuration Helpers
//!
//! Converts request tool configurations to the inference provider format.

use crate::responses::models::{CreateResponseRequest, ResponseTool, ResponseToolChoice};

/// Tool name for code interpreter
const CODE_INTERPRETER_TOOL_NAME: &str = "code_interpreter";

/// Tool name for computer use
const COMPUTER_TOOL_NAME: &str = "computer";

/// Prepare tools configuration for LLM in OpenAI function calling format
pub fn prepare_tools(request: &CreateResponseRequest) -> Vec<inference_providers::ToolDefinition> {
    let mut tool_definitions = Vec::new();

    if let Some(tools) = &request.tools {
        for tool in tools {
            match tool {
                ResponseTool::FileSearch {} => {
                    tool_definitions.push(inference_providers::ToolDefinition {
                        type_: "function".to_string(),
                        function: inference_providers::FunctionDefinition {
                            strict: None,
                            name: "file_search".to_string(),
                            description: Some(
                                "Search through files in the current conversation. Use this to find information from uploaded documents or previous file content.".to_string()
                            ),
                            parameters: serde_json::json!({
                                "type": "object",
                                "properties": {
                                    "query": {
                                        "type": "string",
                                        "description": "The search query to look up in files"
                                    }
                                },
                                "required": ["query"]
                            }),
                        },
                    });
                }
                ResponseTool::Function {
                    name,
                    description,
                    parameters,
                } => {
                    tool_definitions.push(inference_providers::ToolDefinition {
                        type_: "function".to_string(),
                        function: inference_providers::FunctionDefinition {
                            strict: None,
                            name: name.clone(),
                            description: description.clone(),
                            parameters: parameters.clone().unwrap_or_else(|| {
                                serde_json::json!({
                                    "type": "object",
                                    "properties": {}
                                })
                            }),
                        },
                    });
                }
                ResponseTool::CodeInterpreter {} => {
                    tool_definitions.push(inference_providers::ToolDefinition {
                        type_: "function".to_string(),
                        function: inference_providers::FunctionDefinition {
                            strict: None,
                            name: CODE_INTERPRETER_TOOL_NAME.to_string(),
                            description: Some(
                                "Execute Python code in a sandboxed environment.".to_string(),
                            ),
                            parameters: serde_json::json!({
                                "type": "object",
                                "properties": {
                                    "code": {
                                        "type": "string",
                                        "description": "Python code to execute"
                                    }
                                },
                                "required": ["code"]
                            }),
                        },
                    });
                }
                ResponseTool::Computer {} => {
                    tool_definitions.push(inference_providers::ToolDefinition {
                        type_: "function".to_string(),
                        function: inference_providers::FunctionDefinition {
                            strict: None,
                            name: COMPUTER_TOOL_NAME.to_string(),
                            description: Some(
                                "Control computer actions like mouse clicks and keyboard input."
                                    .to_string(),
                            ),
                            parameters: serde_json::json!({
                                "type": "object",
                                "properties": {
                                    "action": {
                                        "type": "string",
                                        "description": "The action to perform"
                                    }
                                },
                                "required": ["action"]
                            }),
                        },
                    });
                }
            }
        }
    }

    tool_definitions
}

/// Prepare tool choice configuration for LLM
pub fn prepare_tool_choice(
    request: &CreateResponseRequest,
) -> Option<inference_providers::ToolChoice> {
    request.tool_choice.as_ref().map(|choice| match choice {
        ResponseToolChoice::Auto(s) => inference_providers::ToolChoice::String(s.clone()),
        ResponseToolChoice::Specific { type_, function } => {
            inference_providers::ToolChoice::Function {
                type_: type_.clone(),
                function: inference_providers::FunctionChoice {
                    name: function.name.clone(),
                },
            }
        }
    })
}
