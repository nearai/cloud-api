//! Every request that is not a chat completion.

use super::failover::BudgetOperation;
use super::provider_attribution::served_provider_attribution;
use super::*;
use crate::common::encryption_headers;
use inference_providers::{
    is_client_audio_input_status, models::CompletionError, AnthropicRawError, AnthropicRawRequest,
    AudioTranscriptionError, AudioTranscriptionParams, AudioTranscriptionResponse, ImageEditError,
    ImageEditParams, ImageEditResponseWithBytes, ImageGenerationError, ImageGenerationParams,
    ImageGenerationResponseWithBytes, RerankError, RerankParams, RerankResponse,
};

impl InferenceProviderPool {
    /// Generate images using the specified model
    pub async fn image_generation(
        &self,
        params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        Ok(self
            .image_generation_with_attribution(params, request_hash)
            .await?
            .response)
    }

    pub async fn systemone_with_attribution(
        &self,
        request: inference_providers::SystemOneRequest,
        request_hash: String,
        model_pub_key: Option<&str>,
    ) -> Result<AttributedSystemOne, CompletionError> {
        let hints = ChatRoutingHints::default();
        let served = self
            .retry_with_fallback_caps(
                &request.model,
                BudgetOperation::SystemOne,
                model_pub_key,
                false,
                &hints,
                |provider| {
                    let request = request.clone();
                    let request_hash = request_hash.clone();
                    async move {
                        let response = provider
                            .systemone(request, request_hash, model_pub_key)
                            .await?;
                        if provider.tier().is_attested() && provider.supports_chat_signatures() {
                            response.provider_decision_id()?;
                        }
                        Ok(response)
                    }
                },
            )
            .await?;
        // Classify the provider that actually served this call, including fallback.
        // Catalog flags and the trait's historical signature default are insufficient.
        let provider_signs =
            served.provider.tier().is_attested() && served.provider.supports_chat_signatures();
        let (decision_id, signature_kind) = if provider_signs {
            (
                served.value.provider_decision_id()?.to_owned(),
                crate::attestation::SignatureKind::ProviderTee,
            )
        } else {
            (
                served
                    .value
                    .decision_id
                    .clone()
                    .unwrap_or_else(|| format!("decision-{}", uuid::Uuid::new_v4())),
                crate::attestation::SignatureKind::Gateway,
            )
        };
        if !provider_signs {
            // No chat-id mapping for a gateway-signed decision; its answer is still billed
            // under the request's current attempt.
            crate::usage_sink::note_served_chat(&decision_id);
        }
        if provider_signs {
            // Providers may promote a pending request pin here. NEAR's System
            // One transport already pinned the successful response ID directly,
            // so its implementation is a no-op for this call.
            served
                .provider
                .pin_chat_connection(&request_hash, &decision_id);
            self.store_chat_id_mapping(decision_id.clone(), served.provider)
                .await;
        }
        Ok(AttributedSystemOne {
            response: served.value,
            provider_attribution: served.provider_attribution,
            decision_id,
            signature_kind,
        })
    }

    pub async fn image_generation_with_attribution(
        &self,
        mut params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<AttributedImageGeneration, ImageGenerationError> {
        let model_id = params.model.clone();

        // Extract model_pub_key from params.extra for provider-pool selection,
        // then re-insert it into the dispatched clone so the NEAR fleet adapter
        // pins the exact backend holding that key (matching chat completions).
        let model_pub_key_str = params
            .extra
            .remove(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        let model_pub_key = model_pub_key_str.as_deref();
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");
        let needs_client_e2ee = is_e2ee_v4
            || params
                .extra
                .contains_key(encryption_headers::CLIENT_PUB_KEY);

        tracing::debug!(
            model = %model_id,
            "Starting image generation request"
        );

        let mut cloned_params = params.clone();
        if let Some(pin) = model_pub_key_str.as_deref() {
            cloned_params.extra.insert(
                encryption_headers::MODEL_PUB_KEY.to_string(),
                serde_json::Value::String(pin.to_string()),
            );
        }

        let served = self
            .retry_with_fallback_inner(
                &model_id,
                BudgetOperation::Image,
                model_pub_key,
                needs_client_e2ee,
                is_e2ee_v4,
                params
                    .extra
                    .get(encryption_headers::KEY_MODE)
                    .and_then(|value| value.as_str())
                    == Some("ephemeral"),
                &ChatRoutingHints::default(),
                |provider| {
                    let params = cloned_params.clone();
                    let request_hash = request_hash.clone();
                    async move {
                        provider
                            .image_generation(params, request_hash)
                            .await
                            .map_err(|e| match e {
                                ImageGenerationError::E2eeReplay(message) => {
                                    CompletionError::E2eeReplay(message)
                                }
                                ImageGenerationError::HttpError {
                                    status_code: 400,
                                    message,
                                } if inference_providers::extract_error_code(&message)
                                    .as_deref()
                                    == Some("e2ee_replay") =>
                                {
                                    CompletionError::E2eeReplay(message)
                                }
                                ImageGenerationError::HttpError {
                                    status_code: 421,
                                    message,
                                } => CompletionError::NoPubKeyProvider(message),
                                ImageGenerationError::HttpError {
                                    status_code,
                                    message,
                                } => CompletionError::HttpError {
                                    status_code,
                                    message,
                                    is_external: false,
                                },
                                ImageGenerationError::GenerationError(msg) => {
                                    CompletionError::CompletionError(msg)
                                }
                            })
                    }
                },
            )
            .await
            .map_err(|e| match e {
                CompletionError::Admission {
                    status_code,
                    message,
                }
                | CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } => ImageGenerationError::HttpError {
                    status_code,
                    message,
                },
                CompletionError::E2eeReplay(message) => ImageGenerationError::E2eeReplay(message),
                CompletionError::NoPubKeyProvider(message) => ImageGenerationError::HttpError {
                    status_code: 421,
                    message,
                },
                CompletionError::Timeout {
                    timeout_seconds, ..
                } => ImageGenerationError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(timeout_seconds),
                },
                other => ImageGenerationError::GenerationError(other.to_string()),
            })?;
        let response = served.value;
        let provider = served.provider;
        let provider_attribution = served.provider_attribution;

        // Store the chat_id mapping so attestation service can find the provider
        // (same pattern as chat_completion)
        let image_id = response.response.id.clone();
        tracing::info!(
            image_id = %image_id,
            "Storing chat_id mapping for image generation"
        );
        self.store_chat_id_mapping(image_id, provider).await;

        Ok(AttributedImageGeneration {
            response,
            provider_attribution,
        })
    }

    pub async fn audio_transcription(
        &self,
        params: AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        let model_id = params.model.clone();
        let file_size_kb = params.file_bytes.len() / 1024;

        tracing::debug!(
            model = %model_id,
            filename_len = params.filename.len(),
            file_size_kb = file_size_kb,
            "Starting audio transcription request"
        );

        let served = self
            .retry_with_fallback(&model_id, BudgetOperation::Audio, None, |provider| {
                let params = params.clone();
                let request_hash = request_hash.clone();
                async move {
                    provider
                        .audio_transcription(params, request_hash)
                        .await
                        // Classify the provider's failure so the structured HTTP
                        // status survives retry/fallback only where that is
                        // correct. Genuine client-input 4xx (400/413/415/422)
                        // stay structured: the route returns invalid_request_error
                        // and the pool fast-returns without wasting fallback on a
                        // payload that fails everywhere. 5xx/429 stay structured
                        // too, so retry, failover, and the service status mapping
                        // work. Provider-infra 4xx — 401/403 (our creds), 404
                        // (missing/stale route), 408 (timeout) — are NOT client
                        // input: drop them to a generic provider failure so the
                        // request can fall through to other providers and surfaces
                        // as a 5xx server error, not misleading bad-audio guidance.
                        // is_external=false: this is our own vLLM whisper backend.
                        .map_err(|e| match e {
                            AudioTranscriptionError::HttpError {
                                status_code,
                                message,
                            } if is_client_audio_input_status(status_code)
                                || status_code >= 500
                                || status_code == 429 =>
                            {
                                CompletionError::HttpError {
                                    status_code,
                                    message,
                                    is_external: false,
                                }
                            }
                            AudioTranscriptionError::HttpError {
                                status_code,
                                message,
                            } => CompletionError::CompletionError(format!(
                                "HTTP error {status_code}: {message}"
                            )),
                            AudioTranscriptionError::Admission {
                                status_code,
                                message,
                            } => CompletionError::Admission {
                                status_code,
                                message,
                            },
                            AudioTranscriptionError::TranscriptionError(msg) => {
                                CompletionError::CompletionError(msg)
                            }
                        })
                }
            })
            .await
            .map_err(|e| match e {
                // Carry the structured status back out for the codes kept
                // structured above (client-input 4xx, 5xx, 429) so the service
                // layer maps them per-code (client 4xx -> invalid_request_error,
                // 5xx -> 502, 503 -> overloaded, 429 -> rate limit). Infra 4xx
                // were already downgraded to a generic provider failure and fall
                // through the `other` arm to a 502 server error.
                CompletionError::Admission {
                    status_code,
                    message,
                } => AudioTranscriptionError::Admission {
                    status_code,
                    message,
                },
                CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } => AudioTranscriptionError::HttpError {
                    status_code,
                    message: Self::sanitize_error_message(&message),
                },
                other => AudioTranscriptionError::TranscriptionError(Self::sanitize_error_message(
                    &other.to_string(),
                )),
            })?;
        let response = served.value;

        tracing::info!(
            model = %model_id,
            duration = ?response.duration,
            "Audio transcription completed successfully"
        );

        Ok(response)
    }

    pub async fn image_edit(
        &self,
        params: ImageEditParams,
        request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        Ok(self
            .image_edit_with_attribution(params, request_hash)
            .await?
            .response)
    }

    pub async fn image_edit_with_attribution(
        &self,
        params: ImageEditParams,
        request_hash: String,
    ) -> Result<AttributedImageEdit, ImageEditError> {
        let model_id = params.model.clone();

        tracing::debug!(
            model = %model_id,
            "Starting image edit request"
        );

        // Wrap params in Arc to enable cheap cloning across retries.
        // Since image data is already Arc<Vec<u8>>, cloning the params struct is now O(1).
        // Each retry clones the Arc pointer (8 bytes) instead of the entire struct.
        let params = Arc::new(params);

        let served = self
            .retry_with_fallback(&model_id, BudgetOperation::ImageEdit, None, |provider| {
                let params = params.clone();
                let request_hash = request_hash.clone();
                async move {
                    provider
                        .image_edit(params, request_hash)
                        .await
                        .map_err(|e| match e {
                            // Our own credential problem on one provider: a plain failure, so
                            // the next provider is tried.
                            ImageEditError::HttpError {
                                status_code: 401 | 403 | 407,
                                ..
                            } => CompletionError::CompletionError(
                                "provider refused our credentials".to_string(),
                            ),
                            // A provider without this model or route, whatever its text says:
                            // `is_model_not_found_error` moves on to the next provider.
                            ImageEditError::HttpError {
                                status_code: 404, ..
                            } => CompletionError::HttpError {
                                status_code: 404,
                                message: "model not found".to_string(),
                                is_external: false,
                            },
                            ImageEditError::HttpError {
                                status_code,
                                message,
                            } => CompletionError::HttpError {
                                status_code,
                                message: inference_providers::extract_error_message(&message),
                                is_external: false,
                            },
                            other => CompletionError::CompletionError(other.to_string()),
                        })
                }
            })
            .await
            .map_err(|e| match e {
                CompletionError::Admission {
                    status_code,
                    message,
                } => ImageEditError::HttpError {
                    status_code,
                    message,
                },
                CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } => ImageEditError::HttpError {
                    status_code,
                    message,
                },
                CompletionError::Timeout { .. } => ImageEditError::Timeout,
                other => ImageEditError::EditError(other.to_string()),
            })?;
        let response = served.value;
        let provider = served.provider;
        let provider_attribution = served.provider_attribution;

        // Store the chat_id mapping so attestation service can find the provider
        // (same pattern as image_generation)
        let image_id = response.response.id.clone();
        tracing::info!(
            image_id = %image_id,
            "Storing chat_id mapping for image edit"
        );
        self.store_chat_id_mapping(image_id, provider).await;

        Ok(AttributedImageEdit {
            response,
            provider_attribution,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "provider loop with rerank-specific error mapping"
    )]
    pub async fn rerank(&self, params: RerankParams) -> Result<RerankResponse, RerankError> {
        let model_id = params.model.clone();
        let model_pub_key = params
            .extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str());
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");

        tracing::debug!(
            model = %model_id,
            document_count = params.documents.len(),
            "Starting rerank request"
        );

        let ephemeral = params
            .extra
            .get(encryption_headers::KEY_MODE)
            .and_then(|mode| mode.as_str())
            == Some("ephemeral");
        let providers = match self
            .non_chat_providers(&model_id, model_pub_key, ephemeral)
            .await
            .map_err(|(status_code, message)| RerankError::HttpError {
                status_code,
                message,
            })? {
            Some(p) => p,
            None => {
                if model_pub_key.is_some() {
                    return Err(RerankError::HttpError {
                        status_code: 421,
                        message: "The encryption key is no longer valid. Please refresh your attestation report and retry.".to_string(),
                    });
                }
                return Err(RerankError::GenerationError(format!(
                    "Model '{}' not found in provider pool",
                    model_id
                )));
            }
        };

        // Try reranking with each provider (with fallback)
        let mut last_error: Option<RerankError> = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                |seconds| RerankError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.rerank(params.clone()),
            )
            .await
            {
                Ok(response) => {
                    if ephemeral {
                        self.store_chat_id_mapping(response.id.clone(), provider.clone())
                            .await;
                    }

                    tracing::info!(
                        model = %model_id,
                        result_count = response.results.len(),
                        "Rerank completed successfully"
                    );
                    return Ok(response);
                }
                Err(e) => {
                    let replay_message = match &e {
                        RerankError::E2eeReplay(message) => Some(message.as_str()),
                        RerankError::HttpError {
                            status_code: 400,
                            message,
                        } if inference_providers::extract_error_code(message).as_deref()
                            == Some("e2ee_replay") =>
                        {
                            Some(message.as_str())
                        }
                        _ => None,
                    };
                    if let Some(replay_msg) = replay_message {
                        if let Some(prior) = last_error.take() {
                            if !is_e2ee_v4 {
                                return Err(RerankError::GenerationError(
                                    Self::sanitize_error_message(&prior.to_string()),
                                ));
                            }
                            return Err(match prior {
                                RerankError::HttpError {
                                    status_code,
                                    message,
                                } => RerankError::HttpError {
                                    status_code,
                                    message: Self::sanitize_error_message(&message),
                                },
                                RerankError::E2eeReplay(msg) => {
                                    RerankError::E2eeReplay(Self::sanitize_error_message(&msg))
                                }
                                RerankError::GenerationError(msg) => {
                                    RerankError::GenerationError(Self::sanitize_error_message(&msg))
                                }
                            });
                        }
                        return Err(RerankError::E2eeReplay(Self::sanitize_error_message(
                            replay_msg,
                        )));
                    }
                    let (status_code, message) = match &e {
                        RerankError::HttpError {
                            status_code,
                            message,
                        } => (Some(*status_code), message.as_str()),
                        RerankError::E2eeReplay(message) => (Some(400), message.as_str()),
                        RerankError::GenerationError(message) => (None, message.as_str()),
                    };
                    tracing::warn!(
                        model = %model_id,
                        status_code,
                        error_category = Self::provider_error_category(status_code),
                        error_message_len = message.len(),
                        "Rerank failed with provider"
                    );
                    // Under E2EE v4, only fail over across providers on
                    // guaranteed pre-execution 429/503. Preserve legacy
                    // multi-provider fallback for plaintext and v1-v3 requests.
                    if is_e2ee_v4 && !matches!(status_code, Some(429) | Some(503)) {
                        return Err(match e {
                            RerankError::HttpError {
                                status_code,
                                message,
                            } => RerankError::HttpError {
                                status_code,
                                message: Self::sanitize_error_message(&message),
                            },
                            RerankError::E2eeReplay(msg) => {
                                RerankError::E2eeReplay(Self::sanitize_error_message(&msg))
                            }
                            RerankError::GenerationError(msg) => {
                                RerankError::GenerationError(Self::sanitize_error_message(&msg))
                            }
                        });
                    }
                    last_error = Some(e);
                }
            }
        }

        if !is_e2ee_v4 {
            // Preserve the legacy pre-v4 contract: exhausted provider attempts
            // return GenerationError (surfaced as a generic HTTP 502).
            let error_msg = last_error
                .map(|e| Self::sanitize_error_message(&e.to_string()))
                .unwrap_or_else(|| "No providers available for reranking".to_string());
            return Err(RerankError::GenerationError(error_msg));
        }

        // Under E2EE v4, preserve HttpError status code instead of masking as 502.
        Err(match last_error {
            Some(RerankError::HttpError {
                status_code,
                message,
            }) => RerankError::HttpError {
                status_code,
                message: Self::sanitize_error_message(&message),
            },
            Some(RerankError::E2eeReplay(msg)) => {
                RerankError::E2eeReplay(Self::sanitize_error_message(&msg))
            }
            Some(RerankError::GenerationError(msg)) => {
                RerankError::GenerationError(Self::sanitize_error_message(&msg))
            }
            None => {
                RerankError::GenerationError("No providers available for reranking".to_string())
            }
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "provider loop with embeddings-specific error mapping"
    )]
    pub async fn embeddings(
        &self,
        model: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::EmbeddingError> {
        let model_pub_key = extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str());
        let is_e2ee_v4 = extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");
        tracing::debug!(model = %model, "Starting embeddings request");

        let ephemeral = extra
            .get(encryption_headers::KEY_MODE)
            .and_then(|mode| mode.as_str())
            == Some("ephemeral");
        let providers = match self
            .non_chat_providers(model, model_pub_key, ephemeral)
            .await
            .map_err(
                |(status_code, message)| inference_providers::EmbeddingError::HttpError {
                    status_code,
                    message,
                },
            )? {
            Some(p) => p,
            None => {
                if model_pub_key.is_some() {
                    return Err(inference_providers::EmbeddingError::HttpError {
                        status_code: 421,
                        message: "The encryption key is no longer valid. Please refresh your attestation report and retry.".to_string(),
                    });
                }
                return Err(inference_providers::EmbeddingError::RequestFailed(format!(
                    "Model '{}' not found in provider pool",
                    model
                )));
            }
        };

        // Try with each provider (with fallback)
        let mut last_error: Option<inference_providers::EmbeddingError> = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                |seconds| inference_providers::EmbeddingError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.embeddings_raw(body.clone(), extra.clone()),
            )
            .await
            {
                Ok(response) => {
                    if ephemeral {
                        let pq = is_e2ee_v4
                            && matches!(
                                extra
                                    .get(encryption_headers::SIGNING_ALGO)
                                    .and_then(|v| v.as_str()),
                                Some("ml-dsa-65" | "ml-dsa-87")
                            );
                        match inference_providers::v4_receipt_id(&response) {
                            Ok(id) => self.store_chat_id_mapping(id, provider.clone()).await,
                            // A completed PQ response is still billable without a receipt.
                            Err(_) if pq => {}
                            Err(error) => {
                                return Err(inference_providers::EmbeddingError::RequestFailed(
                                    error,
                                ))
                            }
                        }
                    } else if let Some(embedding_id) =
                        inference_providers::extract_json_response_id(&response)
                    {
                        self.store_chat_id_mapping(embedding_id, provider).await;
                    }
                    tracing::info!(model = %model, "Embeddings completed successfully");
                    return Ok(response);
                }
                Err(e) => {
                    let replay_message = match &e {
                        inference_providers::EmbeddingError::E2eeReplay(message) => {
                            Some(message.as_str())
                        }
                        inference_providers::EmbeddingError::HttpError {
                            status_code: 400,
                            message,
                        } if inference_providers::extract_error_code(message).as_deref()
                            == Some("e2ee_replay") =>
                        {
                            Some(message.as_str())
                        }
                        _ => None,
                    };
                    if let Some(replay_msg) = replay_message {
                        if let Some(prior) = last_error.take() {
                            return Err(match prior {
                                inference_providers::EmbeddingError::HttpError {
                                    status_code,
                                    message,
                                } => inference_providers::EmbeddingError::HttpError {
                                    status_code,
                                    message: Self::sanitize_error_message(&message),
                                },
                                inference_providers::EmbeddingError::E2eeReplay(msg) => {
                                    inference_providers::EmbeddingError::E2eeReplay(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                                inference_providers::EmbeddingError::RequestFailed(msg) => {
                                    inference_providers::EmbeddingError::RequestFailed(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                            });
                        }
                        return Err(inference_providers::EmbeddingError::E2eeReplay(
                            Self::sanitize_error_message(replay_msg),
                        ));
                    }
                    let (status_code, message) = match &e {
                        inference_providers::EmbeddingError::HttpError {
                            status_code,
                            message,
                        } => (Some(*status_code), message.as_str()),
                        inference_providers::EmbeddingError::E2eeReplay(message) => {
                            (Some(400), message.as_str())
                        }
                        inference_providers::EmbeddingError::RequestFailed(message) => {
                            (None, message.as_str())
                        }
                    };
                    tracing::warn!(
                        model = %model,
                        status_code,
                        error_category = Self::provider_error_category(status_code),
                        error_message_len = message.len(),
                        "Embeddings failed with provider"
                    );
                    // Under E2EE v4, only fail over across providers on
                    // guaranteed pre-execution 429/503. Preserve legacy
                    // multi-provider fallback for plaintext and v1-v3 requests.
                    if is_e2ee_v4 && !matches!(status_code, Some(429) | Some(503)) {
                        return Err(match e {
                            inference_providers::EmbeddingError::HttpError {
                                status_code,
                                message,
                            } => inference_providers::EmbeddingError::HttpError {
                                status_code,
                                message: Self::sanitize_error_message(&message),
                            },
                            inference_providers::EmbeddingError::E2eeReplay(msg) => {
                                inference_providers::EmbeddingError::E2eeReplay(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                            inference_providers::EmbeddingError::RequestFailed(msg) => {
                                inference_providers::EmbeddingError::RequestFailed(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                        });
                    }
                    last_error = Some(e);
                }
            }
        }

        // Preserve the HttpError variant so the caller can see the upstream
        // status code and propagate a meaningful response (e.g. 400 for a
        // client-side parameter error). Collapsing to RequestFailed loses the
        // status code and forces every upstream error to surface as 502.
        Err(match last_error {
            Some(inference_providers::EmbeddingError::HttpError {
                status_code,
                message,
            }) => inference_providers::EmbeddingError::HttpError {
                status_code,
                message: Self::sanitize_error_message(&message),
            },
            Some(inference_providers::EmbeddingError::E2eeReplay(msg)) => {
                inference_providers::EmbeddingError::E2eeReplay(Self::sanitize_error_message(&msg))
            }
            Some(inference_providers::EmbeddingError::RequestFailed(msg)) => {
                inference_providers::EmbeddingError::RequestFailed(Self::sanitize_error_message(
                    &msg,
                ))
            }
            None => inference_providers::EmbeddingError::RequestFailed(
                "No providers available for embeddings".to_string(),
            ),
        })
    }

    /// Dispatch native Responses once, without falling back to Chat Completions.
    pub async fn responses_raw(
        &self,
        model: &str,
        body: serde_json::Value,
    ) -> Result<
        (
            inference_providers::responses_raw::ResponsesRawResponse,
            crate::usage::ProviderAttribution,
        ),
        CompletionError,
    > {
        let providers = self
            .get_providers_with_fallback(model, None, &ChatRoutingHints::default())
            .await
            .ok_or_else(|| {
                CompletionError::CompletionError("No native Responses provider".into())
            })?;
        let provider = providers
            .into_iter()
            .find(|p| p.supports_responses_raw())
            .ok_or_else(|| {
                CompletionError::CompletionError("No native Responses provider".into())
            })?;
        let attribution = served_provider_attribution(provider.as_ref(), false);
        crate::usage_sink::sent_to(provider.provider_source());
        let response = route_limits::bound_attempt(
            crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
            |seconds| route_limits::completion_timeout("responses_raw", seconds),
            provider.responses_raw(body),
        )
        .await;
        let response = response?;
        Ok((response, attribution))
    }

    /// Dispatch one native Anthropic request without retrying or crossing
    /// protocol/provider boundaries.
    pub async fn anthropic_raw(
        &self,
        model: &str,
        request: AnthropicRawRequest,
    ) -> Result<AttributedAnthropicRawResponse, AnthropicRawError> {
        tracing::debug!(model = %model, endpoint = ?request.endpoint, "Starting native Anthropic request");

        let providers = self
            .get_providers_with_fallback(model, None, &ChatRoutingHints::default())
            .await
            .ok_or(AnthropicRawError::UnsupportedProvider)?;
        let provider = providers
            .into_iter()
            .find(|provider| provider.supports_anthropic_raw())
            .ok_or(AnthropicRawError::UnsupportedProvider)?;

        let provider_attribution = served_provider_attribution(provider.as_ref(), false);
        crate::usage_sink::sent_to(provider.provider_source());
        let response = route_limits::bound_attempt(
            crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
            |seconds| AnthropicRawError::Transport(route_limits::timeout_message(seconds)),
            provider.anthropic_raw(request),
        )
        .await;
        let response = response?;

        Ok(AttributedAnthropicRawResponse {
            response,
            provider_attribution,
        })
    }

    pub async fn privacy_classify(
        &self,
        model: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::PrivacyClassifyError> {
        tracing::debug!(model = %model, "Starting privacy classify request");

        let providers = match self
            .get_providers_with_fallback(model, None, &ChatRoutingHints::default())
            .await
        {
            Some(p) => p,
            None => {
                return Err(inference_providers::PrivacyClassifyError::RequestFailed(
                    format!("Model '{}' not found in provider pool", model),
                ));
            }
        };

        // Each provider is tried at most once. An overloaded (503) provider
        // did not process the request, so the next provider may serve it; if
        // none does, the overload is reported (with its Retry-After) rather
        // than a later provider's server or connection failure. A client 4xx
        // still wins, since retrying the same payload cannot succeed. A 504
        // means the work may still be running upstream, so it is returned
        // without trying others.
        let mut last_error = None;
        let mut overloaded = None;
        let mut client_error = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                |seconds| inference_providers::PrivacyClassifyError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.privacy_classify_raw(body.clone(), extra.clone()),
            )
            .await
            {
                Ok(response) => {
                    tracing::debug!(model = %model, "Privacy classify completed successfully");
                    return Ok(response);
                }
                Err(e) => {
                    // Privacy-filter error messages may embed the upstream
                    // response body (HttpError carries the verbatim text).
                    // A misbehaving filter that echoes its input would
                    // route customer PII straight to application logs.
                    // Log only the category + status code.
                    let error_category = Self::privacy_classify_error_category(&e);
                    match e {
                        inference_providers::PrivacyClassifyError::HttpError {
                            status_code: 504,
                            ..
                        } => {
                            tracing::warn!(
                                model = %model,
                                error_category,
                                "Privacy classify timed out upstream, not retrying"
                            );
                            return Err(Self::sanitize_privacy_classify_error(e));
                        }
                        inference_providers::PrivacyClassifyError::Overloaded { .. } => {
                            overloaded = Some(e);
                        }
                        // Kept apart so a later provider's failure cannot
                        // replace it.
                        inference_providers::PrivacyClassifyError::HttpError {
                            status_code: 400..=499,
                            ..
                        } => {
                            client_error.get_or_insert(e);
                        }
                        _ => last_error = Some(e),
                    }
                    tracing::warn!(
                        model = %model,
                        error_category,
                        "Privacy classify failed with provider, trying next"
                    );
                }
            }
        }

        Err(match client_error.or(overloaded).or(last_error) {
            Some(e) => Self::sanitize_privacy_classify_error(e),
            None => inference_providers::PrivacyClassifyError::RequestFailed(
                "No providers available for privacy classify".to_string(),
            ),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "provider loop with score-specific error mapping"
    )]
    pub async fn score(
        &self,
        params: inference_providers::ScoreParams,
        request_hash: String,
    ) -> Result<inference_providers::ScoreResponse, inference_providers::ScoreError> {
        let model_id = params.model.clone();
        let model_pub_key = params
            .extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str());
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");

        tracing::debug!(model = %model_id, "Starting score request");

        let ephemeral = params
            .extra
            .get(encryption_headers::KEY_MODE)
            .and_then(|mode| mode.as_str())
            == Some("ephemeral");
        let providers = match self
            .non_chat_providers(&model_id, model_pub_key, ephemeral)
            .await
            .map_err(
                |(status_code, message)| inference_providers::ScoreError::HttpError {
                    status_code,
                    message,
                },
            )? {
            Some(p) => p,
            None => {
                if model_pub_key.is_some() {
                    return Err(inference_providers::ScoreError::HttpError {
                        status_code: 421,
                        message: "The encryption key is no longer valid. Please refresh your attestation report and retry.".to_string(),
                    });
                }
                return Err(inference_providers::ScoreError::GenerationError(format!(
                    "Model '{}' not found in provider pool",
                    model_id
                )));
            }
        };

        // Try scoring with each provider (with fallback)
        let mut last_error: Option<inference_providers::ScoreError> = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                |seconds| inference_providers::ScoreError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.score(params.clone(), request_hash.clone()),
            )
            .await
            {
                Ok(response) => {
                    if ephemeral {
                        self.store_chat_id_mapping(response.id.clone(), provider.clone())
                            .await;
                    }

                    tracing::info!(
                        model = %model_id,
                        "Score completed successfully"
                    );
                    return Ok(response);
                }
                Err(e) => {
                    let replay_message = match &e {
                        inference_providers::ScoreError::E2eeReplay(message) => {
                            Some(message.as_str())
                        }
                        inference_providers::ScoreError::HttpError {
                            status_code: 400,
                            message,
                        } if inference_providers::extract_error_code(message).as_deref()
                            == Some("e2ee_replay") =>
                        {
                            Some(message.as_str())
                        }
                        _ => None,
                    };
                    if let Some(replay_msg) = replay_message {
                        if let Some(prior) = last_error.take() {
                            if !is_e2ee_v4 {
                                return Err(inference_providers::ScoreError::GenerationError(
                                    Self::sanitize_error_message(&prior.to_string()),
                                ));
                            }
                            return Err(match prior {
                                inference_providers::ScoreError::HttpError {
                                    status_code,
                                    message,
                                } => inference_providers::ScoreError::HttpError {
                                    status_code,
                                    message: Self::sanitize_error_message(&message),
                                },
                                inference_providers::ScoreError::E2eeReplay(msg) => {
                                    inference_providers::ScoreError::E2eeReplay(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                                inference_providers::ScoreError::GenerationError(msg) => {
                                    inference_providers::ScoreError::GenerationError(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                            });
                        }
                        return Err(inference_providers::ScoreError::E2eeReplay(
                            Self::sanitize_error_message(replay_msg),
                        ));
                    }
                    let (status_code, message) = match &e {
                        inference_providers::ScoreError::HttpError {
                            status_code,
                            message,
                        } => (Some(*status_code), message.as_str()),
                        inference_providers::ScoreError::E2eeReplay(message) => {
                            (Some(400), message.as_str())
                        }
                        inference_providers::ScoreError::GenerationError(message) => {
                            (None, message.as_str())
                        }
                    };
                    tracing::warn!(
                        model = %model_id,
                        status_code,
                        error_category = Self::provider_error_category(status_code),
                        error_message_len = message.len(),
                        "Score failed with provider"
                    );
                    // Under E2EE v4, only fail over across providers on
                    // guaranteed pre-execution 429/503. Preserve legacy
                    // multi-provider fallback for plaintext and v1-v3 requests.
                    if is_e2ee_v4 && !matches!(status_code, Some(429) | Some(503)) {
                        return Err(match e {
                            inference_providers::ScoreError::HttpError {
                                status_code,
                                message,
                            } => inference_providers::ScoreError::HttpError {
                                status_code,
                                message: Self::sanitize_error_message(&message),
                            },
                            inference_providers::ScoreError::E2eeReplay(msg) => {
                                inference_providers::ScoreError::E2eeReplay(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                            inference_providers::ScoreError::GenerationError(msg) => {
                                inference_providers::ScoreError::GenerationError(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                        });
                    }
                    last_error = Some(e);
                }
            }
        }

        if !is_e2ee_v4 {
            // Preserve the legacy pre-v4 contract: exhausted provider attempts
            // return GenerationError (surfaced as a generic HTTP 502).
            let error_msg = last_error
                .map(|e| Self::sanitize_error_message(&e.to_string()))
                .unwrap_or_else(|| "No providers available for scoring".to_string());
            return Err(inference_providers::ScoreError::GenerationError(error_msg));
        }

        // Under E2EE v4, preserve HttpError status code instead of masking as 502.
        Err(match last_error {
            Some(inference_providers::ScoreError::HttpError {
                status_code,
                message,
            }) => inference_providers::ScoreError::HttpError {
                status_code,
                message: Self::sanitize_error_message(&message),
            },
            Some(inference_providers::ScoreError::E2eeReplay(msg)) => {
                inference_providers::ScoreError::E2eeReplay(Self::sanitize_error_message(&msg))
            }
            Some(inference_providers::ScoreError::GenerationError(msg)) => {
                inference_providers::ScoreError::GenerationError(Self::sanitize_error_message(&msg))
            }
            None => inference_providers::ScoreError::GenerationError(
                "No providers available for scoring".to_string(),
            ),
        })
    }
}
