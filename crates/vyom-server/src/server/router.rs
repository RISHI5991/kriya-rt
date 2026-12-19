//! Axum HTTP Router definition decoupled from listener binding.

use crate::server::admission::ServerHandle;
use crate::server::anthropic_api::{anthropic_count_tokens_handler, anthropic_messages_handler};
use crate::server::handlers::{
    chat_completions_handler, completions_handler, dashboard_handler, health_handler,
    metrics_handler, models_handler, telemetry_handler,
};
use crate::server::responses_api::responses_handler;
use axum::{
    Router,
    routing::{get, post},
};

/// Constructs the complete production Axum Router for Vyom.
///
/// This function decouples router definition and middleware configuration from
/// server socket binding, enabling comprehensive in-process testing of the actual
/// production routes and admission controllers.
pub fn create_app(handle: ServerHandle) -> Router {
    Router::new()
        .route("/", get(dashboard_handler))
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/telemetry", get(telemetry_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic_count_tokens_handler),
        )
        .layer(axum::extract::DefaultBodyLimit::max(8 * 1024 * 1024))
        .with_state(handle)
}
