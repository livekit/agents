use super::*;
use crate::delegation::remote::facts::ALREADY_TRACKED;
use lk_agents_abi::delegation::remote::RemoteTaskRef;
use lk_agents_abi::session::{InputCandidate, InputRequestRef};
use lk_agents_abi::{ChatMessage, Role};
use serde_json::json;
use std::time::SystemTime;

fn item(id: &str, arguments: Value) -> FunctionCall {
    FunctionCall {
        id: id.into(),
        call_id: id.into(),
        name: "lookup".into(),
        arguments: arguments.to_string(),
        created_at: SystemTime::UNIX_EPOCH,
        extra: Default::default(),
        group_id: None,
    }
}

fn tool(mode: DuplicateMode, scope: DuplicateScope) -> FunctionToolInfo {
    FunctionToolInfo {
        spec: ToolSpec {
            provider_tool: None,
            name: "lookup".into(),
            description: "Look up a record".into(),
            json_schema: json!({"type": "object", "properties": {"id": {"type": "string"}}}),
            flags: Default::default(),
        },
        raw_schema: false,
        needs_approval: None,
        on_duplicate: mode,
        duplicate_scope: scope,
        retries: None,
        remote: None,
        local_agent: None,
    }
}

fn body(execution: u64, id: &str, identity: Value) -> RunningToolExecution {
    RunningToolExecution {
        execution,
        // The model's spelling is not the prepared identity used for duplicate comparison.
        call: item(id, json!({})),
        identity: ArgumentIdentity::Json(identity),
    }
}

fn prepare(
    tools: &[FunctionToolInfo],
    arguments: Value,
    identity: Value,
    running: &[RunningToolExecution],
) -> (ToolCalls, Vec<ToolCallEffect>) {
    let mut calls = ToolCalls::new(BTreeSet::new());
    let mut fx = Vec::new();
    calls.add(CallId(1), item("new", arguments), tools, &mut fx);
    fx.clear();
    assert!(calls.prepared(
        CallId(1),
        (ResourceId(9), ArgumentIdentity::Json(identity)),
        tools,
        std::iter::empty(),
        running,
        &mut fx,
    ));
    (calls, fx)
}

#[test]
fn detached_execution_rejects_a_new_steps_duplicate_using_prepared_identity() {
    let tools = [tool(DuplicateMode::Reject, DuplicateScope::NameAndArgs)];
    let running = [body(41, "earlier-step", json!({"id": "same"}))];
    let (_, fx) = prepare(&tools, json!({}), json!({"id": "same"}), &running);
    assert!(fx.contains(&ToolCallEffect::ReleaseArguments { prepared: ResourceId(9) }));
    let template = fx.iter().find_map(|e| match e {
        ToolCallEffect::RenderToolHandlingTemplate { template, .. } => Some(template),
        _ => None,
    });
    let Some(ToolTemplate::DuplicateReject { fnc_calls_text, .. }) = template else {
        panic!("expected duplicate rejection, got {fx:?}")
    };
    assert!(fnc_calls_text.contains("earlier-step"));
    assert!(!fx.iter().any(|e| matches!(e, ToolCallEffect::Execute { .. })));
}

#[test]
fn argument_scope_permits_a_different_identity_but_name_scope_does_not() {
    let running = [body(41, "other-reply", json!({"id": "old"}))];
    for (scope, executes) in [(DuplicateScope::NameAndArgs, true), (DuplicateScope::Name, false)] {
        let tools = [tool(DuplicateMode::Reject, scope)];
        let (_, fx) = prepare(&tools, json!({"id": "new"}), json!({"id": "new"}), &running);
        assert_eq!(fx.iter().any(|e| matches!(e, ToolCallEffect::Execute { .. })), executes);
    }
}

#[test]
fn replace_cancels_each_matching_execution_even_when_model_call_ids_repeat() {
    let tools = [tool(DuplicateMode::Replace, DuplicateScope::NameAndArgs)];
    let running = [
        body(41, "reused-model-id", json!({"id": "same"})),
        body(42, "reused-model-id", json!({"id": "same"})),
        body(43, "unrelated", json!({"id": "different"})),
    ];
    let (_, fx) = prepare(&tools, json!({"id": "same"}), json!({"id": "same"}), &running);
    let cancelled: Vec<u64> = fx
        .iter()
        .filter_map(|e| match e {
            ToolCallEffect::CancelExecution { execution } => Some(*execution),
            _ => None,
        })
        .collect();
    assert_eq!(cancelled, [41, 42]);
    assert!(fx.iter().any(|e| matches!(e, ToolCallEffect::Execute { .. })));
}

#[test]
fn confirm_checks_live_execution_until_explicitly_reasserted() {
    let tools = [tool(DuplicateMode::Confirm, DuplicateScope::Name)];
    let running = [body(41, "earlier-step", json!({"id": "same"}))];
    for confirmed in [false, true] {
        let arguments = json!({"id": "same", CONFIRM_DUPLICATE_PARAM: confirmed});
        let (_, fx) = prepare(&tools, arguments, json!({"id": "same"}), &running);
        assert_eq!(fx.iter().any(|e| matches!(e, ToolCallEffect::Execute { .. })), confirmed);
        assert_eq!(
            fx.iter().any(|e| matches!(
                e,
                ToolCallEffect::RenderToolHandlingTemplate {
                    template: ToolTemplate::DuplicateConfirm { .. },
                    ..
                }
            )),
            !confirmed
        );
    }
}

#[test]
fn ended_execution_is_not_retained_in_an_independent_duplicate_registry() {
    let tools = [tool(DuplicateMode::Reject, DuplicateScope::Name)];
    let running = [body(41, "earlier-step", json!({"id": "same"}))];
    let (_, blocked) = prepare(&tools, json!({}), json!({}), &running);
    assert!(!blocked.iter().any(|e| matches!(e, ToolCallEffect::Execute { .. })));
    let (_, next) = prepare(&tools, json!({}), json!({}), &[]);
    assert!(next.iter().any(|e| matches!(e, ToolCallEffect::Execute { .. })));
}

#[test]
fn cross_reply_requested_cancellation_does_not_become_an_unexpected_tool_cancel() {
    let tools = [tool(DuplicateMode::Allow, DuplicateScope::Name)];
    let (mut calls, mut fx) = prepare(&tools, json!({}), json!({}), &[]);
    calls.request_cancellation(CallId(1));
    assert!(!calls.body_settled(CallId(1), ToolOutcome::Cancelled.into(), &mut fx));
    assert!(calls.all_settled());
}

#[test]
fn requested_cancellation_does_not_authorize_a_sibling_with_a_reused_model_id() {
    let tools = [tool(DuplicateMode::Allow, DuplicateScope::Name)];
    let (mut calls, mut fx) = prepare(&tools, json!({}), json!({}), &[]);
    let mut sibling = item("new", json!({}));
    sibling.id = "another-item".into();
    calls.add(CallId(2), sibling, &tools, &mut fx);
    assert!(calls.prepared(
        CallId(2),
        (ResourceId(10), ArgumentIdentity::Json(json!({}))),
        &tools,
        std::iter::empty(),
        &[],
        &mut fx,
    ));
    calls.request_cancellation(CallId(1));
    assert!(!calls.body_settled(CallId(1), ToolOutcome::Cancelled.into(), &mut fx));
    assert!(calls.body_settled(CallId(2), ToolOutcome::Cancelled.into(), &mut fx));
}

fn remote_tool() -> FunctionToolInfo {
    let mut tool = tool(DuplicateMode::Allow, DuplicateScope::Name);
    tool.remote = Some("booking-service".into());
    tool
}

/// Makes the calls as one model step with the person's offered responses and prepares each the
/// host is asked to: the calls executed.
fn one_step(
    tool: FunctionToolInfo,
    arguments: &[&str],
    offered: &[InputCandidate],
) -> (ToolCalls, Vec<CallId>) {
    let tools = [tool];
    let mut calls = ToolCalls::new(BTreeSet::new());
    let mut fx = Vec::new();
    for (n, raw) in (0..).zip(arguments) {
        let mut call = item(&format!("c{n}"), json!({}));
        call.arguments = (*raw).into();
        calls.add_with_offers(CallId(n), call, &tools, Some(offered), &mut fx);
    }
    let prepares: Vec<(CallId, Map<String, Value>)> = fx
        .iter()
        .filter_map(|e| match e {
            ToolCallEffect::Prepare { call, arguments, .. } => Some((*call, arguments.clone())),
            _ => None,
        })
        .collect();
    for (call, arguments) in prepares {
        let identity = ArgumentIdentity::Json(Value::Object(arguments));
        calls.prepared(
            call,
            (ResourceId(call.0), identity),
            &tools,
            std::iter::empty(),
            &[],
            &mut fx,
        );
    }
    let executed = fx
        .iter()
        .filter_map(|e| match e {
            ToolCallEffect::Execute { call, .. } => Some(*call),
            _ => None,
        })
        .collect();
    (calls, executed)
}

#[test]
fn a_repeated_remote_call_in_one_step_settles_with_the_tracked_fact() {
    let (calls, executed) = one_step(remote_tool(), &[r#"{"id":"a"}"#, r#"{"id":"a"}"#], &[]);
    assert_eq!(executed, [CallId(0)]);
    let outcome = calls.settled(CallId(1)).map(|settled| &settled.outcome);
    assert!(
        matches!(outcome, Some(ToolOutcome::Value { text, .. }) if text == ALREADY_TRACKED),
        "{outcome:?}"
    );
}

#[test]
fn remote_arguments_are_compared_as_json_values() {
    let (_, executed) =
        one_step(remote_tool(), &[r#"{"id":"a","n":1}"#, r#"{ "n": 1, "id": "a" }"#], &[]);
    assert_eq!(executed, [CallId(0)]);
}

#[test]
fn a_remote_call_with_other_arguments_executes() {
    let (_, executed) = one_step(remote_tool(), &[r#"{"id":"a"}"#, r#"{"id":"b"}"#], &[]);
    assert_eq!(executed, [CallId(0), CallId(1)]);
}

#[test]
fn repeated_local_calls_in_one_step_both_execute() {
    let tool = tool(DuplicateMode::Allow, DuplicateScope::Name);
    let (_, executed) = one_step(tool, &[r#"{"id":"a"}"#, r#"{"id":"a"}"#], &[]);
    assert_eq!(executed, [CallId(0), CallId(1)]);
}

#[test]
fn a_repeat_of_a_refused_remote_call_is_not_tracked() {
    let tools = [remote_tool()];
    let mut calls = ToolCalls::new(BTreeSet::new());
    let mut fx = Vec::new();
    calls.add(CallId(0), item("c0", json!({"id": "a"})), &tools, &mut fx);
    let refused = PrepareFailure::Refused("unknown task_id".into());
    calls.prepare_failed(CallId(0), refused, &tools, std::iter::empty(), &[], &mut fx);
    fx.clear();
    calls.add(CallId(1), item("c1", json!({"id": "a"})), &tools, &mut fx);
    assert!(
        fx.iter().any(|e| matches!(e, ToolCallEffect::Prepare { call: CallId(1), .. })),
        "{fx:?}"
    );
}

#[test]
fn identical_remote_calls_with_offered_responses_are_each_routed() {
    let answer = |request: &str| InputCandidate {
        reference: InputRequestRef::RemoteTask {
            remote_id: "booking-service".into(),
            task: RemoteTaskRef { context_id: "ctx".into(), task_id: "booking".into() },
            request_id: request.into(),
        },
        question: "How many people?".into(),
        presentation: ChatMessage::text("q", Role::Assistant, "How many?", SystemTime::UNIX_EPOCH),
        response: Some(ChatMessage::text("h", Role::User, "Six", SystemTime::UNIX_EPOCH)),
    };
    let offered = [answer("friday"), answer("saturday")];
    let (_, executed) = one_step(remote_tool(), &[r#"{"id":"six"}"#, r#"{"id":"six"}"#], &offered);
    assert_eq!(executed, [CallId(0), CallId(1)]);
}
