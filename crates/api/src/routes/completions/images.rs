use super::*;

/// Generate images from text prompt
///
/// Generate images using an AI model from a text description. OpenAI-compatible endpoint.
#[utoipa::path(
    post,
    path = "/v1/images/generations",
    tag = "Images",
    request_body = ImageGenerationRequest,
    responses(
        (status = 200, description = "Image generated successfully", body = ImageGenerationResponse),
        (status = 400, description = "Invalid request parameters", body = ErrorResponse),
        (status = 401, description = "Invalid or missing API key", body = ErrorResponse),
        (status = 500, description = "Server error", body = ErrorResponse),
        (status = 429, description = "Rate limited or overloaded — retry with backoff. Check error.type: rate_limit_exceeded or service_overloaded.", body = ErrorResponse)
    ),
    security(
        ("api_key" = [])
    )
)]
pub async fn image_generations(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    headers: header::HeaderMap,
    requested_model: RequestedModel,
    OpenAiJson(request): OpenAiJson<crate::models::ImageGenerationRequest>,
) -> axum::response::Response {
    requested_model.set(&request.model);
    debug!(
        "Image generation request from api key: {:?}",
        api_key.api_key.id
    );
    debug!(
        "Image generation request: model={}, org={}, workspace={}",
        request.model, api_key.organization.id, api_key.workspace.id.0
    );

    // Extract and validate encryption headers before body validation so E2EE v4
    // outer envelopes without plaintext prompt are validated strictly.
    let encryption_headers = match crate::routes::common::validate_encryption_headers_with_policy(
        &headers,
        app_state.config.min_e2ee_version,
        Some(app_state.metrics_service.as_ref()),
    ) {
        Ok(headers) => headers,
        Err(err) => return err.into_response(),
    };

    if encryption_headers.is_e2ee_v4() {
        if let Err(err) =
            crate::routes::common::validate_e2ee_v4_outer_envelope(&body_hash.body_bytes, false)
        {
            return err.into_response();
        }
    } else if let Err(error) = request.validate() {
        return (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                error,
                "invalid_request_error".to_string(),
            )),
        )
            .into_response();
    }

    // Resolve model to get UUID for usage tracking
    let model = match app_state
        .models_service
        .get_model_by_name(
            &request.model,
            ModelCaller::Organization(api_key.organization.id.0),
        )
        .await
    {
        Ok(model) => model,
        Err(services::models::ModelsError::NotFound(_)) => {
            return (
                StatusCode::NOT_FOUND,
                ResponseJson(ErrorResponse::new(
                    format!("Model '{}' not found", request.model),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
        Err(_) => {
            tracing::warn!("Image generation: model resolution failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to resolve model".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    if encryption_headers.is_e2ee_v4() {
        if let Err(err) = crate::routes::common::reject_auto_redact_for_v4(&headers) {
            return err.into_response();
        }
        if let Err(err) = crate::routes::common::require_attestation_for_v4(
            model.attestation_supported,
            &request.model,
        ) {
            return err.into_response();
        }
    }

    // Validate and enforce response_format for verifiable models
    // Verifiable models (attestation_supported = true) only support "b64_json" format
    // Default to "b64_json" if not specified to prevent downstream server from applying "url" default
    let response_format = if model.attestation_supported {
        match &request.response_format {
            Some(format) if format == "b64_json" => Some(format.clone()),
            Some(format) => {
                return (
                    StatusCode::BAD_REQUEST,
                    ResponseJson(ErrorResponse::new(
                        format!(
                            "response_format '{}' is not supported for verifiable models. Only 'b64_json' is supported.",
                            format
                        ),
                        "invalid_request_error".to_string(),
                    )),
                )
                    .into_response();
            }
            None => Some("b64_json".to_string()), // Default to b64_json for verifiable models
        }
    } else {
        request.response_format.clone()
    };

    // For E2EE v4 the inner `n` (1..=10) is encrypted, so reserve the maximum
    // allowed count conservatively and settle against actual `usage.images`.
    let reservation_n = if encryption_headers.is_e2ee_v4() {
        Some(10)
    } else {
        request.n
    };
    let features = services::usage::budget::UsageFeatures::measure_json(
        services::usage::InferenceType::ImageGeneration,
        &serde_json::json!({"n": reservation_n}),
    );
    let budget = match crate::routes::common::usage_execution(
        &app_state,
        &api_key,
        model.id,
        features.with_model(&model),
    ) {
        Ok(budget) => budget,
        Err(response) => return response.into_response(),
    };

    // Convert API request to provider params
    let mut extra = std::collections::HashMap::new();
    insert_encryption_headers(&encryption_headers, &mut extra);

    let params = inference_providers::ImageGenerationParams {
        model: request.model.clone(),
        prompt: request.prompt.clone(),
        n: request.n,
        size: request.size.clone(),
        response_format,
        quality: request.quality.clone(),
        style: request.style.clone(),
        extra,
        raw_body: encryption_headers
            .is_e2ee_v4()
            .then(|| body_hash.body_bytes.clone()),
    };

    // Call the inference provider pool
    match budget
        .run(
            app_state
                .inference_provider_pool
                .image_generation_with_attribution(params, body_hash.hash.clone()),
        )
        .await
    {
        Ok(attributed_response) => {
            let response_with_bytes = attributed_response.response;
            let provider_attribution = attributed_response.provider_attribution;

            if encryption_headers.is_e2ee_v4() {
                if let Err(err) = crate::routes::common::require_v4_encrypted_response_bytes(
                    &response_with_bytes.raw_bytes,
                ) {
                    services::usage::budget::unknown_outcome(
                        app_state.usage_service.as_ref(),
                        api_key.organization.id.0,
                        budget.id().await.ok().flatten(),
                    )
                    .await;
                    return err.into_response();
                }
            }

            // Record usage for image generation
            let organization_id = api_key.organization.id.0;
            let workspace_id = api_key.workspace.id.0;
            let api_key_id_str = api_key.api_key.id.0.clone();
            let model_id = model.id;
            let image_count = if response_with_bytes.response.data.is_empty()
                && response_with_bytes.response.encrypted_response.is_some()
            {
                response_with_bytes
                    .response
                    .usage
                    .as_ref()
                    .and_then(|u| u.images)
                    .unwrap_or(0)
            } else {
                match i32::try_from(response_with_bytes.response.data.len()) {
                    Ok(count) => count,
                    Err(_) => {
                        tracing::error!("Too many images in provider response, cannot fit in i32 for usage tracking");
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            ResponseJson(ErrorResponse::new(
                                "Internal error: too many images in provider response".to_string(),
                                "server_error".to_string(),
                            )),
                        )
                            .into_response();
                    }
                }
            };
            if let Err(response) = billing::require_positive_units(image_count) {
                services::usage::budget::unknown_outcome(
                    app_state.usage_service.as_ref(),
                    organization_id,
                    budget.id().await.ok().flatten(),
                )
                .await;
                return response;
            }
            let provider_request_id = response_with_bytes.response.id.clone();
            let usage_service = app_state.usage_service.clone();

            // Parse API key ID early for usage recording
            let api_key_id = match Uuid::parse_str(&api_key_id_str) {
                Ok(id) => id,
                Err(_) => {
                    tracing::error!("Invalid API key ID for usage tracking");
                    return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                }
            };

            let minted_inference_id = services::usage_sink::mint();
            let inference_id = minted_inference_id.unwrap_or_else(|| {
                if provider_request_id.trim().is_empty() {
                    Uuid::new_v4()
                } else {
                    hash_inference_id_to_uuid(&provider_request_id)
                }
            });

            let mut usage_request = build_image_usage_request(ImageUsageRecord {
                organization_id,
                workspace_id,
                api_key_id,
                model_id,
                provider_request_id: &provider_request_id,
                image_count,
                provider_attribution,
                inference_type: services::usage::InferenceType::ImageGeneration,
            });
            usage_request.inference_id = Some(inference_id);
            usage_request.budget_id = budget.id().await.ok().flatten();
            // Store attestation signature for image generation (same pattern as chat
            // completions), with the usage record kept first so a client that leaves
            // during the write does not lose it.
            if let Err(response) = sign_and_record_usage(
                app_state.attestation_service.clone(),
                api_key.signature_owner(),
                provider_request_id.clone(),
                "image_generation",
                usage_service,
                usage_request,
                "Image generation",
                minted_inference_id,
                &model.model_name,
            )
            .await
            {
                return response;
            }

            // Return the exact bytes from the provider for hash verification
            // This ensures clients can hash the response and compare with attestation endpoints
            with_billing_inference_id(
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(response_with_bytes.raw_bytes))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
                inference_id,
            )
        }
        Err(e) => {
            if let inference_providers::ImageGenerationError::E2eeReplay(msg) = &e {
                tracing::warn!(model = %request.model, "Image generation E2EE replay rejected");
                let message = if msg.is_empty() {
                    "Duplicate encrypted request nonce".to_string()
                } else {
                    msg.clone()
                };
                return (
                    StatusCode::BAD_REQUEST,
                    ResponseJson(ErrorResponse::with_code(
                        message,
                        "invalid_request_error".to_string(),
                        "e2ee_replay".to_string(),
                    )),
                )
                    .into_response();
            }
            // Map error to appropriate status code and sanitized message
            let (status_code, error_type, message) = match &e {
                inference_providers::ImageGenerationError::E2eeReplay(_) => unreachable!(),
                inference_providers::ImageGenerationError::GenerationError(msg) => {
                    // Check if it's a model not found error
                    if msg.contains("not found") || msg.contains("does not exist") {
                        (
                            StatusCode::NOT_FOUND,
                            "not_found_error",
                            "Model not found".to_string(),
                        )
                    } else {
                        tracing::warn!("Image generation error: service unavailable");
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "server_error",
                            "Image generation failed".to_string(),
                        )
                    }
                }
                inference_providers::ImageGenerationError::HttpError {
                    status_code,
                    message,
                } => {
                    // Map HTTP status codes appropriately
                    let code = StatusCode::from_u16(*status_code)
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    match code {
                        StatusCode::NOT_FOUND => (
                            StatusCode::NOT_FOUND,
                            "not_found_error",
                            "Model not found".to_string(),
                        ),
                        StatusCode::BAD_REQUEST => (
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "Invalid request".to_string(),
                        ),
                        StatusCode::MISDIRECTED_REQUEST => (
                            StatusCode::MISDIRECTED_REQUEST,
                            "invalid_request_error",
                            if message.is_empty() {
                                "No backend matches the requested model public key. Fetch a fresh attestation report and retry.".to_string()
                            } else {
                                message.clone()
                            },
                        ),
                        StatusCode::TOO_MANY_REQUESTS => (
                            StatusCode::TOO_MANY_REQUESTS,
                            "rate_limit_error",
                            "Rate limit exceeded".to_string(),
                        ),
                        StatusCode::SERVICE_UNAVAILABLE => (
                            crate::routes::common::status_overloaded(),
                            "service_overloaded",
                            "All inference backends are overloaded. Please retry with exponential backoff.".to_string(),
                        ),
                        _ => {
                            tracing::warn!(
                                http_status = *status_code,
                                "Image generation HTTP error"
                            );
                            (code, "server_error", "Image generation failed".to_string())
                        }
                    }
                }
            };

            (
                status_code,
                ResponseJson(ErrorResponse::new(message, error_type.to_string())),
            )
                .into_response()
        }
    }
}

/// Edit images from a text prompt and image
///
/// Edit images using an AI model from an image and text description. OpenAI-compatible endpoint.
///
/// **Request Body (multipart/form-data):**
/// All fields should be provided as text values or files as indicated in the schema.
///
/// **Size limit:** the whole multipart body is capped at 50 MiB, so the image itself
/// must be somewhat smaller to leave room for the form fields. Larger requests get 413.
#[utoipa::path(
    post,
    path = "/v1/images/edits",
    tag = "Images",
    request_body(content = ImageEditRequestSchema, content_type = "multipart/form-data"),
    responses(
        (status = 200, description = "Image edited successfully", body = ImageGenerationResponse),
        (status = 400, description = "Invalid request parameters", body = ErrorResponse),
        (status = 401, description = "Invalid or missing API key", body = ErrorResponse),
        (status = 404, description = "Model not found", body = ErrorResponse),
        (status = 413, description = "Payload too large", body = ErrorResponse),
        (status = 500, description = "Server error", body = ErrorResponse),
        (status = 429, description = "Rate limited or overloaded — retry with backoff. Check error.type: rate_limit_exceeded or service_overloaded.", body = ErrorResponse)
    ),
    security(
        ("api_key" = [])
    )
)]
pub async fn image_edits(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    headers: header::HeaderMap,
    requested_model: RequestedModel,
    mut multipart: axum::extract::Multipart,
) -> axum::response::Response {
    debug!("Image edit request from api key: {:?}", api_key.api_key.id);

    let encryption_headers = match crate::routes::common::validate_encryption_headers_with_policy(
        &headers,
        app_state.config.min_e2ee_version,
        Some(app_state.metrics_service.as_ref()),
    ) {
        Ok(headers) => headers,
        Err(err) => return err.into_response(),
    };
    if encryption_headers.is_e2ee_v4() {
        return (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                "E2EE v4 is not supported for multipart /v1/images/edits".to_string(),
                "unsupported_encryption_version".to_string(),
            )),
        )
            .into_response();
    }

    let mut model = String::new();
    let mut prompt = String::new();
    let mut image: Option<Vec<u8>> = None;
    let mut size: Option<String> = None;
    let mut response_format: Option<String> = None;

    // Parse multipart form data
    loop {
        match multipart.next_field().await {
            Ok(Some(mut field)) => {
                match field.name().unwrap_or("") {
                    "image" => {
                        // Use streaming validation to detect oversized payloads before buffering entirely in memory.
                        // This prevents memory exhaustion DoS attacks where attackers send payloads larger than MAX_IMAGE_EDIT_BODY_SIZE.
                        let mut bytes = Vec::new();
                        let mut size = 0usize;

                        loop {
                            match field.chunk().await {
                                Ok(Some(chunk)) => {
                                    size += chunk.len();
                                    // Reject early if size exceeds limit, before allocating memory.
                                    // Backstop only: the outer body limit already caps the whole
                                    // request at this value, so this should not trigger today.
                                    if size > crate::MAX_IMAGE_EDIT_BODY_SIZE {
                                        return (
                                            StatusCode::PAYLOAD_TOO_LARGE,
                                            ResponseJson(ErrorResponse::new(
                                                format!(
                                                    "Image size exceeds maximum of {} MB",
                                                    crate::MAX_IMAGE_EDIT_BODY_SIZE / (1024 * 1024)
                                                ),
                                                "invalid_request_error".to_string(),
                                            )),
                                        )
                                            .into_response();
                                    }
                                    bytes.extend_from_slice(&chunk);
                                }
                                Ok(None) => break,
                                Err(e) => {
                                    return (
                                        StatusCode::BAD_REQUEST,
                                        ResponseJson(ErrorResponse::new(
                                            format!("Failed to read image: {}", e),
                                            "invalid_request_error".to_string(),
                                        )),
                                    )
                                        .into_response();
                                }
                            }
                        }

                        image = Some(bytes);
                    }
                    "model" => match field.text().await {
                        Ok(text) => model = text,
                        Err(e) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                ResponseJson(ErrorResponse::new(
                                    format!("Failed to read model: {}", e),
                                    "invalid_request_error".to_string(),
                                )),
                            )
                                .into_response();
                        }
                    },
                    "prompt" => match field.text().await {
                        Ok(text) => prompt = text,
                        Err(e) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                ResponseJson(ErrorResponse::new(
                                    format!("Failed to read prompt: {}", e),
                                    "invalid_request_error".to_string(),
                                )),
                            )
                                .into_response();
                        }
                    },
                    "size" => match field.text().await {
                        Ok(text) => size = Some(text),
                        Err(e) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                ResponseJson(ErrorResponse::new(
                                    format!("Failed to read size: {}", e),
                                    "invalid_request_error".to_string(),
                                )),
                            )
                                .into_response();
                        }
                    },
                    "response_format" => match field.text().await {
                        Ok(text) => response_format = Some(text),
                        Err(e) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                ResponseJson(ErrorResponse::new(
                                    format!("Failed to read response_format: {}", e),
                                    "invalid_request_error".to_string(),
                                )),
                            )
                                .into_response();
                        }
                    },
                    _ => {
                        // Ignore unknown fields
                    }
                }
            }
            Ok(None) => break, // All fields read successfully
            Err(e) => {
                // Multipart parsing error (malformed boundary, invalid encoding, etc.)
                let (status, error_message) = analyze_multipart_error(&e);
                tracing::debug!(status = status.as_u16(), "Multipart parsing error");
                return (
                    status,
                    ResponseJson(ErrorResponse::new(
                        error_message,
                        "invalid_request_error".to_string(),
                    )),
                )
                    .into_response();
            }
        }
    }

    // Fail fast if image is missing
    let image = match image {
        Some(img) => img,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                ResponseJson(ErrorResponse::new(
                    "Missing required field: image".to_string(),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    // Build the request
    let request = crate::models::ImageEditRequest {
        model,
        prompt,
        image,
        size,
        response_format,
    };
    requested_model.set(&request.model);

    debug!(
        "Image edit request: model={}, org={}, workspace={}",
        request.model, api_key.organization.id, api_key.workspace.id.0
    );

    // Validate the request
    if let Err(error) = request.validate() {
        return (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                error,
                "invalid_request_error".to_string(),
            )),
        )
            .into_response();
    }

    // Resolve model to get UUID for usage tracking
    let model = match app_state
        .models_service
        .get_model_by_name(
            &request.model,
            ModelCaller::Organization(api_key.organization.id.0),
        )
        .await
    {
        Ok(model) => model,
        Err(services::models::ModelsError::NotFound(_)) => {
            return (
                StatusCode::NOT_FOUND,
                ResponseJson(ErrorResponse::new(
                    format!("Model '{}' not found", request.model),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
        Err(_) => {
            tracing::warn!("Image edit: model resolution failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to resolve model".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    // Validate and enforce response_format for verifiable models
    // Verifiable models (attestation_supported = true) only support "b64_json" format
    // Default to "b64_json" if not specified to prevent downstream server from applying "url" default
    let response_format = if model.attestation_supported {
        match &request.response_format {
            Some(format) if format == "b64_json" => Some(format.clone()),
            Some(format) => {
                return (
                    StatusCode::BAD_REQUEST,
                    ResponseJson(ErrorResponse::new(
                        format!(
                            "response_format '{}' is not supported for verifiable models. Only 'b64_json' is supported.",
                            format
                        ),
                        "invalid_request_error".to_string(),
                    )),
                )
                    .into_response();
            }
            None => Some("b64_json".to_string()), // Default to b64_json for verifiable models
        }
    } else {
        request.response_format.clone()
    };

    let features = services::usage::budget::UsageFeatures::measure_json(
        services::usage::InferenceType::ImageEdit,
        &serde_json::json!({}),
    );
    let budget = match crate::routes::common::usage_execution(
        &app_state,
        &api_key,
        model.id,
        features.with_model(&model),
    ) {
        Ok(budget) => budget,
        Err(response) => return response.into_response(),
    };

    // Convert API request to provider params
    let params = inference_providers::ImageEditParams {
        model: request.model.clone(),
        prompt: request.prompt.clone(),
        image: Arc::new(request.image),
        size: request.size,
        response_format,
    };

    // Call the inference provider pool
    match budget
        .run(
            app_state
                .inference_provider_pool
                .image_edit_with_attribution(params, body_hash.hash.clone()),
        )
        .await
    {
        Ok(attributed_response) => {
            let response_with_bytes = attributed_response.response;
            let provider_attribution = attributed_response.provider_attribution;
            // Record usage for image edit
            let organization_id = api_key.organization.id.0;
            let workspace_id = api_key.workspace.id.0;
            let api_key_id_str = api_key.api_key.id.0.clone();
            let model_id = model.id;
            let image_count = if response_with_bytes.response.data.is_empty()
                && response_with_bytes.response.encrypted_response.is_some()
            {
                response_with_bytes
                    .response
                    .usage
                    .as_ref()
                    .and_then(|u| u.images)
                    .unwrap_or(0)
            } else {
                match i32::try_from(response_with_bytes.response.data.len()) {
                    Ok(count) => count,
                    Err(_) => {
                        tracing::error!("Too many images in provider response, cannot fit in i32 for usage tracking");
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            ResponseJson(ErrorResponse::new(
                                "Internal error: too many images in provider response".to_string(),
                                "server_error".to_string(),
                            )),
                        )
                            .into_response();
                    }
                }
            };
            if let Err(response) = billing::require_positive_units(image_count) {
                services::usage::budget::unknown_outcome(
                    app_state.usage_service.as_ref(),
                    organization_id,
                    budget.id().await.ok().flatten(),
                )
                .await;
                return response;
            }
            let provider_request_id = response_with_bytes.response.id.clone();
            let usage_service = app_state.usage_service.clone();

            // Parse API key ID early for usage recording
            let api_key_id = match Uuid::parse_str(&api_key_id_str) {
                Ok(id) => id,
                Err(_) => {
                    tracing::error!("Invalid API key ID for usage tracking");
                    return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                }
            };

            let minted_inference_id = services::usage_sink::mint();
            let inference_id = minted_inference_id.unwrap_or_else(|| {
                if provider_request_id.trim().is_empty() {
                    Uuid::new_v4()
                } else {
                    hash_inference_id_to_uuid(&provider_request_id)
                }
            });

            let mut usage_request = build_image_usage_request(ImageUsageRecord {
                organization_id,
                workspace_id,
                api_key_id,
                model_id,
                provider_request_id: &provider_request_id,
                image_count,
                provider_attribution,
                inference_type: services::usage::InferenceType::ImageEdit,
            });
            usage_request.inference_id = Some(inference_id);
            usage_request.budget_id = budget.id().await.ok().flatten();
            // Store attestation signature for image edit (same pattern as image generation)
            if let Err(response) = sign_and_record_usage(
                app_state.attestation_service.clone(),
                api_key.signature_owner(),
                provider_request_id.clone(),
                "image_edit",
                usage_service,
                usage_request,
                "Image edit",
                minted_inference_id,
                &model.model_name,
            )
            .await
            {
                return response;
            }

            // Return the exact bytes from the provider for hash verification
            // This ensures clients can hash the response and compare with attestation endpoints
            with_billing_inference_id(
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(response_with_bytes.raw_bytes))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
                inference_id,
            )
        }
        Err(e) => {
            // Map error to appropriate status code and sanitized message
            let (status_code, message) = match &e {
                inference_providers::ImageEditError::EditError(msg) => {
                    // Check if it's a model not found error
                    if msg.contains("not found") || msg.contains("does not exist") {
                        (StatusCode::NOT_FOUND, "Model not found".to_string())
                    } else {
                        tracing::warn!("Image edit error: service unavailable");
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "Image edit failed".to_string(),
                        )
                    }
                }
                inference_providers::ImageEditError::HttpError { status_code, .. } => {
                    // Map HTTP status codes appropriately
                    let code = StatusCode::from_u16(*status_code)
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    let msg = match code {
                        StatusCode::NOT_FOUND => "Model not found".to_string(),
                        StatusCode::BAD_REQUEST => "Invalid request".to_string(),
                        StatusCode::TOO_MANY_REQUESTS => "Rate limit exceeded".to_string(),
                        _ => {
                            tracing::warn!(http_status = *status_code, "Image edit HTTP error");
                            "Image edit failed".to_string()
                        }
                    };
                    (code, msg)
                }
            };

            (
                status_code,
                ResponseJson(ErrorResponse::new(message, "server_error".to_string())),
            )
                .into_response()
        }
    }
}

/// Stores the provider's signature of `id`, then records the usage of the image.
///
/// With a usage queue the record is made first and kept, as the non-streaming chat route
/// does: a client that leaves during the signature write drops this future, and the kept
/// record is then published in the background, so the usage of a finished inference is
/// recorded once either way. Without a queue the order and the retry budget of
/// [`record_usage_before_response`] are unchanged.
#[allow(clippy::too_many_arguments)]
async fn sign_and_record_usage(
    attestation_service: Arc<dyn services::attestation::ports::AttestationServiceTrait>,
    owner: services::attestation::SignatureOwner,
    id: String,
    operation: &'static str,
    usage_service: Arc<dyn services::usage::UsageServiceTrait + Send + Sync>,
    request: services::usage::RecordUsageServiceRequest,
    operation_label: &str,
    minted_inference_id: Option<Uuid>,
    model_name: &str,
) -> Result<(), Response> {
    if services::usage_sink::installed().is_none() {
        store_provider_signature_before_response(attestation_service, owner, id, operation).await;
        return record_usage_before_response(
            usage_service,
            request,
            operation_label,
            minted_inference_id,
            model_name,
        )
        .await;
    }

    let organization_id = request.organization_id;
    let mut outcome = services::usage::budget::OutcomeGuard::new(
        usage_service.clone(),
        organization_id,
        request.budget_id,
    );
    let Some(inference_id) = request.inference_id.filter(|_| request.dedupe_on_conflict) else {
        tracing::error!(
            operation = operation_label,
            %organization_id,
            "Usage write lacks an idempotent inference identifier"
        );
        store_provider_signature_before_response(attestation_service, owner, id, operation).await;
        return Err(usage_recording_error());
    };

    let retry = request.clone();
    // One publish per attempt: the two attempts here are the whole retry budget.
    let (kept, deferral) =
        services::usage_sink::defer_usage(services::usage_sink::record_with_attempts(
            usage_service.as_ref(),
            request,
            minted_inference_id,
            model_name,
            Some(1),
        ))
        .await;

    store_provider_signature_before_response(attestation_service, owner, id, operation).await;

    let timeout = Duration::from_secs(USAGE_RECORDING_TIMEOUT_SECS);
    let mut failure_kind = match kept {
        Ok(()) => {
            match tokio::time::timeout(timeout, deferral.release(usage_service.as_ref())).await {
                Ok(Ok(())) => {
                    outcome.disarm();
                    return Ok(());
                }
                Ok(Err(_)) => "write_error",
                Err(_) => "timeout",
            }
        }
        Err(_) => "write_error",
    };
    tracing::warn!(
        operation = operation_label,
        %organization_id,
        %inference_id,
        failure_kind,
        "Retrying usage write before response"
    );
    let second = tokio::time::timeout(
        timeout,
        services::usage_sink::record_with_attempts(
            usage_service.as_ref(),
            retry,
            minted_inference_id,
            model_name,
            Some(1),
        ),
    )
    .await;
    match second {
        Ok(Ok(())) => {
            outcome.disarm();
            Ok(())
        }
        other => {
            failure_kind = if other.is_err() {
                "timeout"
            } else {
                "write_error"
            };
            tracing::error!(
                operation = operation_label,
                %organization_id,
                %inference_id,
                failure_kind,
                "Usage write failed before response"
            );
            Err(usage_recording_error())
        }
    }
}

/// Stores the provider's signature of `id` before the response is returned, so a client
/// that fetches it as soon as it has the response finds it. The usage record of the image
/// waits for it. The store runs as its own task, with the caller's key and the request's
/// ids, and is awaited: it finishes if the client leaves first. The provider fetch is
/// bounded like the end of a stream, and a store that runs out of time releases the
/// routing pin it had taken.
async fn store_provider_signature_before_response(
    attestation_service: Arc<dyn services::attestation::ports::AttestationServiceTrait>,
    owner: services::attestation::SignatureOwner,
    id: String,
    operation: &'static str,
) {
    let ticket = services::usage_sink::expect_signature(owner.organization_id, &id);
    let store = async move {
        let _ticket = ticket;
        match tokio::time::timeout(
            SIGNATURE_STORE_TIMEOUT,
            attestation_service.store_stream_chat_signature_from_provider(owner, &id),
        )
        .await
        {
            Ok(Ok(())) => tracing::debug!(operation, "Stored chat signature"),
            Ok(Err(error)) => tracing::warn!(
                operation,
                error_kind = error.kind(),
                "Image signature storage failed"
            ),
            Err(_elapsed) => {
                tracing::warn!(
                    operation,
                    error_kind = "signature_store_timeout",
                    "Image signature storage failed"
                );
                // A timeout cancels the store before it releases the routing pin.
                attestation_service.release_chat_signature_pin(&id).await;
            }
        }
    };
    let stored = inference_providers::tracing_context::spawn_with_tracing_context(
        services::caller_credential::with_optional_caller_credential(
            services::caller_credential::current_caller_credential(),
            store,
        ),
    );
    if stored.await.is_err() {
        tracing::error!(operation, "Image signature task failed");
    }
}
