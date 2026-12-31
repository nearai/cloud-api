use super::{
    debug, header, utoipa, AppState, AuthenticatedApiKey, CatalogPricingAmounts, ErrorResponse,
    Extension, IntoResponse, ModelArchitecture, ModelCaller, ModelInfo, ModelsResponse, Response,
    ResponseJson, State, StatusCode, TopProvider,
};

/// List available models
///
/// Returns all AI models available for completions. OpenAI-compatible endpoint.
///
/// No authentication is needed, and the answer is the same public catalog for
/// every caller, with one exception: an organization that limited itself to a
/// set of models (`allowed_models` in its settings) gets the models it may use,
/// when it calls with one of its API keys. That answer must not be cached.
#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "Chat",
    responses(
        (status = 200, description = "List of available models", body = ModelsResponse),
        (status = 500, description = "Server error", body = ErrorResponse)
    ),
    security(
        (),
        ("api_key" = [])
    )
)]
pub async fn models(
    State(app_state): State<AppState>,
    api_key: Option<Extension<AuthenticatedApiKey>>,
) -> Result<Response, (StatusCode, ResponseJson<ErrorResponse>)> {
    debug!("Models list request");

    let internal_error = |e: services::models::ModelsError| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            ResponseJson(ErrorResponse::new(
                e.to_string(),
                "internal_server_error".to_string(),
            )),
        )
    };

    // `filtered_catalog_middleware` sets the key only for an organization with
    // a filter. Checked again here, so any other caller keeps the public
    // catalog whatever authenticated the request.
    let filtered_organization = api_key
        .filter(|Extension(key)| key.organization.allowed_models().is_some())
        .map(|Extension(key)| key.organization.id.0);

    let Some(organization_id) = filtered_organization else {
        let models = app_state
            .models_service
            .get_public_models_with_pricing()
            .await
            .map_err(internal_error)?;
        let response = ModelsResponse {
            object: "list".to_string(),
            data: models.into_iter().map(model_with_pricing_to_info).collect(),
        };
        return Ok(([(header::VARY, "Authorization")], ResponseJson(response)).into_response());
    };

    // The models this organization may use: the access rule of every
    // inference route, on every active model, listed or not.
    let caller = ModelCaller::Organization(organization_id);
    let mut models = Vec::new();
    for model in app_state
        .models_service
        .get_models_with_pricing()
        .await
        .map_err(internal_error)?
    {
        if app_state
            .models_service
            .caller_can_use_model(caller, &model)
            .await
            .map_err(internal_error)?
        {
            models.push(model);
        }
    }
    // Name a successor only if the organization may use it.
    let usable: std::collections::HashSet<String> =
        models.iter().map(|m| m.model_name.clone()).collect();
    for model in &mut models {
        if model
            .successor_model_name
            .as_ref()
            .is_some_and(|successor| !usable.contains(successor))
        {
            model.successor_model_name = None;
        }
    }
    let response = ModelsResponse {
        object: "list".to_string(),
        data: models.into_iter().map(model_with_pricing_to_info).collect(),
    };
    Ok((
        [
            (header::CACHE_CONTROL, "private, no-store"),
            (header::VARY, "Authorization"),
        ],
        ResponseJson(response),
    )
        .into_response())
}

/// List every active model for trusted services, unlisted models included.
///
/// The document has the shape of `GET /v1/models` and adds the models whose
/// `is_listed` is false. A gateway lane reads its catalog here, so it can
/// serve a model that this API keeps out of its own public catalog. Which
/// organizations may use an unlisted model is decided by the platform.
///
/// Auth: `Authorization: Bearer <CLOUD_API_USAGE_TOKEN>`, the service secret
/// of `POST /v1/internal/usage`. The endpoint answers 503 until that token is
/// configured. Not part of the public OpenAPI document. The answer is marked
/// `no-store`: unlike the public document it must not sit in a shared cache.
pub async fn models_internal(
    State(app_state): State<AppState>,
    headers: header::HeaderMap,
) -> Result<
    (
        [(header::HeaderName, &'static str); 1],
        ResponseJson<ModelsResponse>,
    ),
    (StatusCode, ResponseJson<ErrorResponse>),
> {
    crate::routes::internal_usage::verify_internal_usage_token(
        &headers,
        app_state.config.internal_usage_token.as_deref(),
    )?;

    let models = app_state
        .models_service
        .get_models_with_pricing()
        .await
        .map_err(|e| {
            tracing::error!(error = %e, "Failed to get models for the internal catalog");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to retrieve models".to_string(),
                    "internal_server_error".to_string(),
                )),
            )
        })?;

    Ok((
        [(header::CACHE_CONTROL, "no-store")],
        ResponseJson(ModelsResponse {
            object: "list".to_string(),
            data: models.into_iter().map(model_with_pricing_to_info).collect(),
        }),
    ))
}

pub(super) fn model_with_pricing_to_info(model: services::models::ModelWithPricing) -> ModelInfo {
    let pricing = CatalogPricingAmounts {
        input_cost_per_token: model.input_cost_per_token,
        output_cost_per_token: model.output_cost_per_token,
        cost_per_image: model.cost_per_image,
        cache_read_cost_per_token: model.cache_read_cost_per_token,
    }
    .into();
    let upcoming_pricing = model.upcoming_pricing.map(Into::into);

    // OpenRouter's provider spec marks `input_modalities` / `output_modalities`
    // as REQUIRED fields. They are derived from the nullable `architecture`
    // column, so models whose architecture was never backfilled would otherwise
    // emit no modality fields at all. Default to text/text so the required
    // fields are never absent. Real per-model values are set via the admin API.
    let input_modalities = model
        .input_modalities
        .unwrap_or_else(|| vec!["text".to_string()]);
    let output_modalities = model
        .output_modalities
        .unwrap_or_else(|| vec!["text".to_string()]);
    let architecture = Some(ModelArchitecture {
        input_modalities: input_modalities.clone(),
        output_modalities: output_modalities.clone(),
    });

    let name = if model.model_display_name.is_empty() {
        None
    } else {
        Some(model.model_display_name)
    };
    let description = if model.model_description.is_empty() {
        None
    } else {
        Some(model.model_description)
    };

    ModelInfo {
        id: model.model_name,
        object: "model".to_string(),
        created: services::timestamps::unix_seconds(model.created_at),
        owned_by: model.owned_by,
        name,
        hugging_face_id: model.hugging_face_id,
        quantization: model.quantization,
        pricing: Some(pricing),
        upcoming_pricing,
        text_pricing: model
            .text_pricing
            .map(|profile| serde_json::to_value(profile).unwrap_or(serde_json::Value::Null)),
        context_length: Some(model.context_length),
        max_output_length: model.max_output_length,
        architecture,
        input_modalities: Some(input_modalities),
        output_modalities: Some(output_modalities),
        supported_sampling_parameters: model.supported_sampling_parameters,
        supported_features: model.supported_features,
        is_ready: model.is_ready,
        deprecation_date: model
            .deprecation_date
            .as_ref()
            .map(crate::routes::common::format_deprecation_date),
        successor_model_id: model.successor_model_name,
        description,
        top_provider: Some(TopProvider {
            context_length: Some(model.context_length),
            max_completion_tokens: model.max_output_length,
            is_moderated: false,
        }),
        datacenters: crate::models::Datacenter::from_codes(model.datacenters),
        // OpenRouter requires `id` to match its canonical slug, or an explicit
        // override via this nested object. Emit it only when an override is set
        // (NULL/empty → omit the key entirely).
        openrouter: model
            .openrouter_slug
            .filter(|s| !s.is_empty())
            .map(|slug| crate::models::OpenRouter { slug }),
    }
}
