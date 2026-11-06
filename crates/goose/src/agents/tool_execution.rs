use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use std::path::PathBuf;

use crate::agents::container::Container;
pub use crate::agents::extension_runtime::{ToolCallNotificationEmitter, ToolCallResult};

#[cfg(feature = "code-mode")]
#[async_trait::async_trait]
pub(crate) trait ToolAccess: Send + Sync {
    async fn tools(&self) -> Vec<rmcp::model::Tool>;
    async fn call(
        &self,
        call: rmcp::model::CallToolRequestParams,
        request: crate::agents::extension_manager::CallRequest,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<ToolCallResult, rmcp::model::ErrorData>;
}

/// Context passed through the tool call dispatch chain.
#[derive(Clone)]
pub struct ToolCallContext {
    pub session_id: String,
    pub working_dir: Option<PathBuf>,
    pub tool_call_request_id: Option<String>,
    container: Option<Container>,
    tool_snapshot: Option<Arc<ToolSnapshot>>,
    notification_emitter: Option<ToolCallNotificationEmitter>,
    services: Option<Arc<StateMachineServices>>,
}

impl ToolCallContext {
    pub fn new(
        session_id: String,
        working_dir: Option<PathBuf>,
        tool_call_request_id: Option<String>,
    ) -> Self {
        Self {
            session_id,
            working_dir,
            tool_call_request_id,
            container: None,
            tool_snapshot: None,
            services: None,
            notification_emitter: None,
        }
    }

    pub(crate) fn with_container(mut self, container: Option<Container>) -> Self {
        self.container = container;
        self
    }

    pub(crate) fn container(&self) -> Option<&Container> {
        self.container.as_ref()
    }

    pub(crate) fn with_services(mut self, services: Arc<StateMachineServices>) -> Self {
        self.services = Some(services);
        self
    }

    pub(crate) fn with_tool_snapshot(mut self, tool_snapshot: Arc<ToolSnapshot>) -> Self {
        self.tool_snapshot = Some(tool_snapshot);
        self
    }

    pub(crate) fn tool_snapshot(&self) -> Option<&Arc<ToolSnapshot>> {
        self.tool_snapshot.as_ref()
    }

    #[cfg(feature = "code-mode")]
    pub(crate) fn tools(&self) -> &dyn ToolAccess {
        self
    }

    pub fn working_dir_str(&self) -> Option<&str> {
        self.working_dir.as_ref().and_then(|p| p.to_str())
    }

    pub(crate) fn with_notification_emitter(
        mut self,
        notification_emitter: ToolCallNotificationEmitter,
    ) -> Self {
        self.notification_emitter = Some(notification_emitter);
        self
    }

    pub(crate) fn notification_emitter(&self) -> Option<&ToolCallNotificationEmitter> {
        self.notification_emitter.as_ref()
    }
}

impl From<&ToolCallContext> for crate::agents::extension_manager::CallRequest {
    fn from(ctx: &ToolCallContext) -> Self {
        Self {
            tool_call_id: ctx.tool_call_request_id.clone(),
            notification_emitter: ctx.notification_emitter().cloned(),
            container: ctx.container().cloned(),
        }
    }
}

use crate::agents::tool_snapshot::ToolSnapshot;
use crate::agents::StateMachineServices;

pub const DECLINED_RESPONSE: &str = "The user has declined to run this tool. \
    DO NOT attempt to call this tool again. \
    If there are no alternative methods to proceed, clearly explain the situation and STOP.";

#[cfg(feature = "code-mode")]
#[async_trait::async_trait]
impl ToolAccess for ToolCallContext {
    async fn tools(&self) -> Vec<rmcp::model::Tool> {
        self.tool_snapshot
            .as_ref()
            .expect("platform calls carry a snapshot")
            .tools()
            .await
    }

    async fn call(
        &self,
        call: rmcp::model::CallToolRequestParams,
        request: crate::agents::extension_manager::CallRequest,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<ToolCallResult, rmcp::model::ErrorData> {
        let services = self
            .services
            .as_ref()
            .expect("platform calls carry services");
        self.tool_snapshot
            .as_ref()
            .expect("platform calls carry a snapshot")
            .call(call, request, cancellation, services)
            .await
    }
}

/// Why an ACP client refused a tool call, by session and tool request id, kept until the refusal
/// becomes the tool's result or the session ends. A client's refusal is not always the user's:
/// Intent's gate refuses some calls by policy and says why, and "the user has declined" would then
/// be untrue (centaur-core #2106). Request ids are the model's and can repeat across sessions, so
/// one session's reason never answers another's call.
static CLIENT_REFUSAL_REASONS: LazyLock<Mutex<HashMap<(String, String), String>>> =
    LazyLock::new(Default::default);

fn client_refusal_reasons() -> MutexGuard<'static, HashMap<(String, String), String>> {
    CLIENT_REFUSAL_REASONS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn refusal_key(session_id: &str, request_id: &str) -> (String, String) {
    (session_id.to_string(), request_id.to_string())
}

pub fn record_client_refusal_reason(session_id: &str, request_id: &str, reason: String) {
    client_refusal_reasons().insert(refusal_key(session_id, request_id), reason);
}

pub fn take_client_refusal_reason(session_id: &str, request_id: &str) -> Option<String> {
    client_refusal_reasons().remove(&refusal_key(session_id, request_id))
}

/// Drops every reason recorded for a session, when it ends.
pub fn forget_client_refusal_reasons(session_id: &str) {
    client_refusal_reasons().retain(|(session, _), _| session != session_id);
}

#[cfg(test)]
mod client_refusal_reason_tests {
    use super::*;

    // The map is process-wide and tests run in parallel, so each test uses its own session ids.

    #[test]
    fn a_reason_answers_only_its_own_sessions_call_and_only_once() {
        record_client_refusal_reason("same-id-a", "call_0", "policy".to_string());

        assert_eq!(take_client_refusal_reason("same-id-b", "call_0"), None);
        assert_eq!(
            take_client_refusal_reason("same-id-a", "call_0").as_deref(),
            Some("policy")
        );
        assert_eq!(take_client_refusal_reason("same-id-a", "call_0"), None);
    }

    #[test]
    fn ending_a_session_forgets_its_reasons_and_no_others() {
        record_client_refusal_reason("close-a", "call_0", "a0".to_string());
        record_client_refusal_reason("close-a", "call_1", "a1".to_string());
        record_client_refusal_reason("close-b", "call_0", "b0".to_string());

        forget_client_refusal_reasons("close-a");

        assert_eq!(take_client_refusal_reason("close-a", "call_0"), None);
        assert_eq!(take_client_refusal_reason("close-a", "call_1"), None);
        assert_eq!(
            take_client_refusal_reason("close-b", "call_0").as_deref(),
            Some("b0")
        );
    }
}
