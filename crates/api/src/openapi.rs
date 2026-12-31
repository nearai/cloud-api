use crate::models::{
    AudioTranscriptionRequestSchema, AudioTranscriptionResponse, ChatCompletionRequest,
    ChatCompletionResponse, CompletionChoice, CompletionPrompt, CompletionRequest,
    CompletionResponse, CompletionUsage, CreditType, DecimalPrice, ErrorResponse, ImageData,
    ImageEditRequestSchema, ImageGenerationRequest, ImageGenerationResponse, Message, ModelInfo,
    ModelListResponse, ModelMetadata, ModelPricing, ModelWithPricing, ModelsResponse,
    RerankRequest, RerankResponse, RerankResult, RerankUsage, ScoreRequest, ScoreResponse,
    StopSequences, TopProvider, TranscriptionSegment, TranscriptionWord, UpcomingModelPricingInfo,
    UpcomingPricing,
};
use crate::openapi_deprecation::DeprecatedRoutesAddon;
use crate::routes::responses::{StatelessResponseToolSchema, StatelessToolChoiceSchema};
use services::responses::models::ResponseObject;
use utoipa::openapi::security::{HttpAuthScheme, HttpBuilder, SecurityScheme};
use utoipa::{Modify, OpenApi};

/// OpenAPI documentation configuration
#[derive(OpenApi)]
#[openapi(
    info(
        title = "NEAR AI Cloud API",
        description = "A cloud API for AI model inference.\n\n## Authentication\n\nInference endpoints authenticate with an API key: `Authorization: Bearer sk-<api_key>` (prefix: `sk-`).\n\nClick the **Authorize** button above to configure authentication.

## Removed endpoints

Account, organization, workspace, API key, usage, billing and service endpoints, together with sign-in and access-token creation, are served by cloud-platform at the same paths. This API answers them with `410 Gone`. The Files endpoints are retired and answer `404`. `POST /v1/check_api_key` is deprecated and is moving to cloud-platform. Inference endpoints (chat completions, responses, embeddings, images, audio, attestation) are served here.",
        version = "1.0.0",
        contact(
            name = "NEAR AI Team",
            email = "support@near.ai"
        ),
        license(
            name = "MIT",
        )
    ),
    tags(
        (name = "Chat", description = "Chat completion endpoints for AI model inference"),
        (name = "Images", description = "Image generation endpoints"),
        (name = "Decisions", description = "Typed decisions through the System One protocol"),
        (name = "Audio", description = "Audio transcription endpoints"),
        (name = "Rerank", description = "Document reranking endpoints"),
        (name = "Score", description = "Text similarity scoring endpoints"),
        (name = "Privacy", description = "Privacy classification (PII span detection) endpoints"),
        (name = "Models", description = "Public model catalog and information"),
        (name = "Responses", description = "Stateless response inference. Both paths normalize omitted or null `store` to `false` and reject `store: true`. Raw request/response content, response items, and history are not persisted. Clients must include any prior context in each request. Canonical `openai/` models use one upstream native Responses request after alias resolution. Other models use the typed adapter.\n\nBoth paths accept client-managed `function` and `custom` tools, including tools grouped in a `namespace`, and leading developer `additional_tools` declarations. Cloud returns calls without executing them; clients replay each `function_call` or `custom_tool_call` with its matching output and caller-managed history. Preserve `call_id`, names, namespaces, raw arguments or custom input, and provider metadata such as `thought_signature`. The typed replay path accepts assistant `output_text` parts and plaintext `reasoning` items, using reasoning content or its summary as prior assistant context. Encrypted-only reasoning requires a native Responses backend. The typed adapter supports text custom tools and the Codex `exec` Lark source grammar; other grammars require a native backend.\n\nEach generated item has its own `output_index`. Tool calls finish with `response.output_item.done`; a successful model turn ends with `response.completed`, including when tools await client execution. Reasoning uses `response.reasoning_text.delta`; failures expose `response.error` in `response.failed` and preserve partial usage.\n\nThe typed adapter does not execute search: a request that declares `web_search` or `web_context_search` returns 400 with `param: \"tools\"`. On the typed path, completed `web_search_call` output markers may accompany replayed assistant text. Native Responses accepts top-level `web_search`, executed by the upstream provider without a Cloud search loop, and a top-level `tool_search` tool with `execution: \"client\"`. Replayed `tool_search_call` and `tool_search_output` items are forwarded unchanged; tools loaded by a `tool_search_output` must be client-managed `function`, `custom`, or `namespace` tools. Hosted tool search and typed-adapter `tool_search` are rejected. Complete native `web_search_call` replay items, search configuration, and `include` are forwarded unchanged; provider-returned search citations and sources retain their native shape. `file_search`, `code_interpreter`, and `computer` are unsupported. MCP tools are no longer supported: a request that declares an `mcp` tool returns 400 with `param: \"tools\"`. Image-generation/editing models are rejected on both paths. Use `/v1/images/*` for image generation/editing. Existing completed-response gateway attestation is preserved best-effort: when the signature write succeeds, `GET /v1/signature/resp_*` retrieves signatures over SHA-256 request/response digests, never raw content. Interrupted streams create no `resp_*` attestation record or legacy disconnect fallback. Responses rejects conversation linkage, response history, and file input; the separate Conversation and File endpoints are not part of Responses inference."),
        (name = "Health", description = "Health check endpoints"),
        (name = "Attestation", description = "Attestation and verification endpoints"),
        (name = "Gateway", description = "Model gateway integration endpoints"),
    ),
    paths(
        // Chat completion endpoints (most important for users)
        crate::routes::completions::chat_completions,
        crate::routes::completions::image_generations,
        crate::routes::systemone::systemone,
        crate::routes::completions::audio_transcriptions,
        crate::routes::completions::image_edits,
        crate::routes::completions::rerank,
        crate::routes::completions::score,
        crate::routes::completions::privacy_classify,
        crate::routes::completions::privacy_redact,
        crate::routes::completions::completions,
        crate::routes::completions::models,
        // Model endpoints (public model catalog)
        crate::routes::models::list_models,
        crate::routes::models::get_model_by_name,
        // Response endpoints
        crate::routes::responses::create_response,
        // Gateway endpoints (model gateway integration)
        crate::cloud_platform::check_api_key_from_cloud_platform,
        // Health check endpoint
        crate::routes::health::health_check,
        // Attestation endpoints
        crate::routes::attestation::signature::get_signature,
        crate::routes::attestation::report::get_attestation_report,
        crate::routes::attestation::ita_token::get_ita_token,
        crate::routes::attestation::pins::get_attested_pins,
    ),
    components(
        schemas(
            // Health check models
            crate::routes::health::HealthResponse,
            // Core API models
            ChatCompletionRequest, ChatCompletionResponse, Message, CompletionUsage,
            CompletionRequest, CompletionPrompt, StopSequences, CompletionResponse,
            CompletionChoice, ModelsResponse, ModelInfo, ModelPricing, UpcomingModelPricingInfo, TopProvider, ErrorResponse,
            // Image generation models
            ImageGenerationRequest, ImageGenerationResponse, ImageData,
            // Audio transcription models
            AudioTranscriptionRequestSchema, AudioTranscriptionResponse, TranscriptionSegment, TranscriptionWord,
            // Image edit models
            ImageEditRequestSchema,
            // Rerank models
            RerankRequest, RerankResponse, RerankResult, RerankUsage,
            // Score models
            ScoreRequest, ScoreResponse,
            // Response models
            crate::routes::responses::StatelessCreateResponseRequestSchema, ResponseObject,
            // Attestation models
            crate::routes::attestation::SignatureResponse,
            crate::routes::attestation::AttestationResponse,
            crate::routes::attestation::ItaTokenItem,
            crate::routes::attestation::ItaModelTokenItem,
            crate::routes::attestation::ItaModelAliasResolved,
            crate::routes::attestation::ItaTokenResponse,
            crate::routes::attestation::VerifyRequest,
            crate::routes::attestation::Evidence,
            crate::routes::attestation::NvidiaPayload,
            crate::routes::attestation::QuoteResponse,
            // Model pricing models
            ModelListResponse, ModelWithPricing, UpcomingPricing,
            DecimalPrice, ModelMetadata, CreditType,
            // Gateway models
            crate::routes::gateway::CheckApiKeyResponse,
            // Organization metrics (admin)
        ),
    ),
    modifiers(
        &SecurityAddon,
        &ResponseClientToolsAddon,
        &DeprecatedRoutesAddon
    )
    // No servers - let client determine the URL dynamically
)]
pub struct ApiDoc;

/// `ResponseObject` echoes the caller's own tool declarations and tool choice
/// (see `ClientToolAdapter::response`), so it is described with the public
/// client-tool schemas, which the services crate cannot name.
struct ResponseClientToolsAddon;

impl Modify for ResponseClientToolsAddon {
    fn modify(&self, openapi: &mut utoipa::openapi::OpenApi) {
        use utoipa::openapi::schema::{ArrayBuilder, Schema};
        use utoipa::openapi::{Ref, RefOr};
        use utoipa::ToSchema;

        let Some(RefOr::T(Schema::Object(response))) = openapi
            .components
            .as_mut()
            .and_then(|components| components.schemas.get_mut("ResponseObject"))
        else {
            return;
        };
        let tool = Ref::from_schema_name(StatelessResponseToolSchema::name());
        response.properties.insert(
            "tools".to_string(),
            ArrayBuilder::new().items(tool).build().into(),
        );
        response.properties.insert(
            "tool_choice".to_string(),
            Ref::from_schema_name(StatelessToolChoiceSchema::name()).into(),
        );
    }
}

/// Security configuration for OpenAPI
pub struct SecurityAddon;

impl Modify for SecurityAddon {
    fn modify(&self, openapi: &mut utoipa::openapi::OpenApi) {
        if let Some(components) = openapi.components.as_mut() {
            // API Key authentication (Programmatic access)
            components.add_security_scheme(
                "api_key",
                SecurityScheme::Http(
                    HttpBuilder::new()
                        .scheme(HttpAuthScheme::Bearer)
                        .bearer_format("api_key")
                        .description(Some(
                            "API key for programmatic access (Authorization: Bearer sk-<api_key>)",
                        ))
                        .build(),
                ),
            );
        }

        // Set global security requirement
        openapi.security = Some(vec![utoipa::openapi::security::SecurityRequirement::new(
            "api_key",
            Vec::<String>::new(),
        )]);
    }
}

// Server URL will be determined dynamically on the client side
