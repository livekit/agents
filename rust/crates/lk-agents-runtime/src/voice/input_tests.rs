use super::*;
use lk_agents_abi::a2a::remote::{RemoteInputFailure, RemoteResponseClaim, RemoteTaskDriver};
use lk_agents_abi::delegation::remote::{
    InputRequest, RemoteAgentState, RemoteRequestState, RemoteTaskRef, RemoteTaskState,
};
use lk_agents_abi::session::{InputRequestState, SessionInputCommand, ToolCallRef};
use lk_agents_abi::voice::store::VoiceHistory;
use lk_agents_abi::{ChatItem, Role};
use lk_agents_net::signal;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

const REMOTE: &str = "https://travel.test";

/// Holds a send before its Prepare, then refuses it.
struct RefusedSend {
    held: signal::Producer<bool>,
    release: signal::Cell<bool>,
}

impl RemoteTaskDriver for RefusedSend {
    fn same_configuration(&self, _: &dyn RemoteTaskDriver) -> bool {
        true
    }

    fn is_live(&self) -> bool {
        true
    }

    fn call_id(&self) -> &str {
        "original"
    }

    fn input<'a>(
        &'a self,
        _: Option<&'a str>,
        _: RemoteTaskRef,
        _: DelegationInput,
        _: Option<Arc<RemoteResponseClaim>>,
        _: Option<ToolCallRef>,
    ) -> BoxFuture<'a, Result<(), RemoteInputFailure>> {
        Box::pin(async move {
            self.held.set(true);
            let _ = self.release.wait_map(|release| release.then_some(())).await;
            Err(RemoteInputFailure {
                error: AgentClientError::Protocol("refused".into()),
                not_taken: true,
                ended: false,
            })
        })
    }

    fn resume<'a>(
        &'a self,
        _: &'a str,
        _: String,
        _: Box<lk_agents_abi::a2a::protocol::SendMessageRequest>,
        _: bool,
        _: Option<InputRequestRef>,
        _: Option<ToolCallRef>,
    ) -> BoxFuture<'a, Result<(), AgentClientError>> {
        unreachable!("the test only sends an answer")
    }

    fn cancellation(
        &self,
        _: RemoteTaskRef,
        _: Option<String>,
    ) -> Arc<dyn lk_agents_abi::session::control::RemoteCancellation> {
        unreachable!("the test only sends an answer")
    }

    fn reconcile(&self) -> BoxFuture<'_, ()> {
        unreachable!("the test only sends an answer")
    }
}

/// The remote task "booking" asked "question", and the person heard it.
fn asking(task: &RemoteTaskRef) -> RemoteAgentState {
    let mut remote = RemoteAgentState::new(REMOTE.into());
    let request = RemoteRequestState {
        method: "message/send".into(),
        request_event: 0,
        dispatch_started: true,
        ended: true,
        task: Some(task.clone()),
        origin: None,
        input_request: None,
        control_scope: None,
    };
    remote.requests.insert("original".into(), request);
    let saved = serde_json::from_value(serde_json::json!({
        "id": task.task_id, "contextId": task.context_id,
        "status": {"state": "TASK_STATE_INPUT_REQUIRED"},
    }));
    let question = InputRequest {
        state: InputRequestState::Open,
        source_message_id: None,
        response_message_id: None,
        presented_message_id: Some("question".into()),
        human_response_id: None,
    };
    let saved = RemoteTaskState {
        task: saved.unwrap(),
        input_requests: BTreeMap::from([("input_0".into(), question)]),
        cancel_requested: false,
        next_input: 1,
        terminal_event: None,
        artifact_sources: BTreeMap::new(),
    };
    remote.tasks.insert(task.task_id.clone(), saved);
    remote
}

/// The person says "Please go ahead." while their "Yes." is still being sent. The new answer
/// is sent in its place, so the refused one is not a failure that the model must hear of.
#[tokio::test(start_paused = true)]
async fn only_an_answer_that_no_other_replaced_fails() {
    for replaced in [false, true] {
        let (mut runtime, _handle, _steps) = crate::voice::tests::session("replaced-answer").await;
        let said = |id: &str, role, text: &str| ChatMessage::text(id, role, text, UNIX_EPOCH);
        let first = said("first", Role::User, "Yes.");
        let history: Vec<ChatItem> = vec![
            said("question", Role::Assistant, "Shall I book it?").into(),
            first.clone().into(),
            said("second", Role::User, "Please go ahead.").into(),
        ];
        let history = VoiceHistory {
            items: history.clone(),
            stored: history,
            revision: (1, 1),
            ..Default::default()
        };
        let reloaded = VoiceEvent::StorageReloaded { read: Vec::new(), history };
        runtime.handle(reloaded.into(), runtime.shared.time.read());

        let task = RemoteTaskRef { context_id: "trip".into(), task_id: "booking".into() };
        let request = InputRequestRef::RemoteTask {
            remote_id: REMOTE.into(),
            task: task.clone(),
            request_id: "input_0".into(),
        };
        let stage = |runtime: &VoiceRuntime, command| {
            let mut state = runtime.conversation_snapshot().unwrap();
            state.remote_agents.entry(REMOTE.into()).or_insert_with(|| asking(&task));
            input::apply(&mut state, vec![command]).unwrap();
            runtime.session_sink.as_ref().unwrap().stage_voice(state).unwrap();
        };
        let requests = vec![request.clone()];
        stage(&runtime, SessionInputCommand::Respond { requests, message_id: "first".into() });

        let (held, sending) = signal::signal(false);
        let (release, released) = signal::signal(false);
        let driver: Arc<dyn RemoteTaskDriver> = Arc::new(RefusedSend { held, release: released });
        let drivers = &runtime.conversation_port.drivers;
        drivers.register(REMOTE, REMOTE, "original", Arc::downgrade(&driver));
        while runtime.queue.try_recv().is_ok() {}
        runtime.forward_remote_response(request.clone(), first);
        sending.wait_map(|held| held.then_some(())).await.unwrap();
        if replaced {
            let correction = SessionInputCommand::Correct {
                request,
                previous_message_id: "first".into(),
                message_id: "second".into(),
            };
            stage(&runtime, correction);
        }
        release.finish(true);
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;

        let mut failed = 0;
        while let Ok(event) = runtime.queue.try_recv() {
            failed += usize::from(matches!(
                event,
                crate::voice::VoiceRuntimeEvent::Input(VoiceEvent::RemoteResponseFailed { .. })
            ));
        }
        assert_eq!(failed, usize::from(!replaced), "replaced: {replaced}");
    }
}
