//! Tool Configuration Helpers
//!
//! This module provides functions for converting request tool configurations
//! to the inference provider format used by the LLM, and parsing tool calls
//! from LLM responses.

use crate::responses::models::{CreateResponseRequest, ResponseTool, ResponseToolChoice};

/// Tool name for code interpreter
pub const CODE_INTERPRETER_TOOL_NAME: &str = "code_interpreter";

/// Tool name for computer use
pub const COMPUTER_TOOL_NAME: &str = "computer";

/// Extract tool names from request tools configuration
///
/// Returns a list of tool names that can be used to infer tool names when
/// the model doesn't provide one (e.g., GLM-4.6 intermittently omits function.name).
pub fn get_tool_names(request: &CreateResponseRequest) -> Vec<String> {
    let mut names = Vec::new();

    if let Some(tools) = &request.tools {
        for tool in tools {
            match tool {
                ResponseTool::FileSearch {} => {
                    names.push(super::FILE_SEARCH_TOOL_NAME.to_string());
                }
                ResponseTool::Function { name, .. } => {
                    names.push(name.clone());
                }
                ResponseTool::CodeInterpreter {} => {
                    names.push(CODE_INTERPRETER_TOOL_NAME.to_string());
                }
                ResponseTool::Computer {} => {
                    names.push(COMPUTER_TOOL_NAME.to_string());
                }
            }
        }
    }

    names
}

/// Extract client-executed tool names from request tools configuration
///
/// Returns names of tools that are executed by the client (not the server):
/// - Custom function tools (ResponseTool::Function)
/// - CodeInterpreter tool (no server-side implementation, client must execute)
/// - Computer tool (no server-side implementation, client must execute)
///
/// These tools have their own parameter schemas and don't require a 'query' parameter.
/// When the LLM calls these tools, the response pauses and returns the tool call
/// to the client for external execution.
pub fn get_function_tool_names(request: &CreateResponseRequest) -> Vec<String> {
    let mut names = Vec::new();

    if let Some(tools) = &request.tools {
        for tool in tools {
            match tool {
                ResponseTool::Function { name, .. } => {
                    names.push(name.clone());
                }
                ResponseTool::CodeInterpreter {} => {
                    names.push(CODE_INTERPRETER_TOOL_NAME.to_string());
                }
                ResponseTool::Computer {} => {
                    names.push(COMPUTER_TOOL_NAME.to_string());
                }
                // Other tools are server-executed, not client-executed
                _ => {}
            }
        }
    }

    names
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_function_tool_names_includes_code_interpreter_and_computer() {
        use crate::responses::models::CreateResponseRequest;

        let request = CreateResponseRequest {
            client_tool_adapter: Default::default(),
            model: "test".to_string(),
            input: None,
            instructions: None,
            conversation: None,
            previous_response_id: None,
            max_output_tokens: None,
            max_tool_calls: None,
            temperature: None,
            top_p: None,
            stream: None,
            store: None,
            background: None,
            tools: Some(vec![
                ResponseTool::Function {
                    name: "custom_fn".to_string(),
                    description: None,
                    parameters: Some(serde_json::json!({})),
                },
                ResponseTool::CodeInterpreter {},
                ResponseTool::Computer {},
                ResponseTool::FileSearch {},
            ]),
            tool_choice: None,
            parallel_tool_calls: None,
            reasoning: None,
            include: None,
            metadata: None,
            safety_identifier: None,
            prompt_cache_key: None,
            service_tier: None,
        };

        let names = get_function_tool_names(&request);

        // Should include custom function, code_interpreter, and computer
        assert!(names.contains(&"custom_fn".to_string()));
        assert!(names.contains(&CODE_INTERPRETER_TOOL_NAME.to_string()));
        assert!(names.contains(&COMPUTER_TOOL_NAME.to_string()));
        // Should NOT include file_search (it's server-executed)
        assert!(!names.contains(&crate::responses::tools::FILE_SEARCH_TOOL_NAME.to_string()));
        assert_eq!(names.len(), 3);
    }
}
