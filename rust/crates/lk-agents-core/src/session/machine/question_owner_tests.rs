//! Which tasks a question was asked on, and so which messages can answer it.

use super::*;
use std::collections::BTreeSet;

/// A delegated message is offered only its own task's question; a direct one is offered every one.
#[test]
fn a_delegated_message_is_offered_only_the_questions_of_its_own_task() {
    let mut asked = Driver::new(config(true, ChatHistory::Fresh, false), None, "Book");
    asked.auto_release = false;
    asked.reply("", &[("book", json!({"nights":2}))]);
    asked.prepare(json!({"nights":2}));
    asked.present_text();
    let waiting = asked.turn().state;
    let cases = [(true, "task-42", true), (true, "task-43", false), (false, "task-43", true)];
    for (delegated, task, offered) in cases {
        let saved = serde_json::to_value(&waiting).unwrap();
        let input = SessionInput {
            task_id: Some(task.into()),
            delegated,
            ..super::input(Some(serde_json::from_value(saved).unwrap()))
        };
        let mut session = Session::new(asked.config.clone(), input).unwrap();
        let effects =
            session.handle(SessionEvent::Start(message("next", Role::User, "yes")), Ts::ZERO);
        let routed = effects.iter().any(|effect| matches!(effect, SessionEffect::RouteInput(_)));
        assert_eq!(routed, offered, "delegated: {delegated}, on {task}");
    }
}

/// A child agent asks on task 42, then a turn of task 43 ends it.
fn ended_by_another_task(asked: &Driver, waiting: SessionSnapshot) -> Session {
    let input = SessionInput {
        task_id: Some("task-43".into()),
        delegated: true,
        ..super::input(Some(waiting))
    };
    let session = Session::new(asked.config.clone(), input).unwrap();
    let mut other =
        Driver { session, config: asked.config.clone(), effects: Vec::new(), auto_release: true };
    other.send(SessionEvent::Start(message("other", Role::User, "What are your hours?")));
    other.accepted(json!({"reference":"nine"}));
    assert_eq!(other.session.state.active_frame_id, other.session.state.root_frame_id);
    other.session
}

/// The tasks that no longer wait on an open question of `before`.
fn ended_waits(before: &SessionSnapshot, now: &SessionSnapshot) -> Vec<String> {
    use crate::session::input;
    input::ended_waits(&input::waits(before), &input::waits(now), now).into_keys().collect()
}

fn asking_child() -> Driver {
    let mut asked = Driver::new(config(false, ChatHistory::Fresh, false), None, "Book");
    asked.auto_release = false;
    asked.reply("", &[("book", json!({"nights":2}))]);
    asked.prepare(json!({"nights":2}));
    let invocation_id = asked.invocation();
    asked.send(SessionEvent::InvocationReleased { invocation_id, delivered: Default::default() });
    asked
}

/// Adds the calls that were asked a remote question, each on its task, in the child agent or in
/// its parent; one message presents every question.
fn waiting_on_remote(
    asked: &mut Driver,
    calls: &[(&InputRequestRef, &str, bool)],
) -> SessionSnapshot {
    asked.reply("Which day?", &[]);
    asked.present_text();
    let mut waiting = asked.turn().state;
    let (child, root) = (waiting.active_frame_id.clone(), waiting.root_frame_id.clone());
    waiting.frames.get_mut(&child).unwrap().input_requests.clear();
    for (at, (question, task, in_child)) in calls.iter().enumerate() {
        let frame = waiting.frames.get_mut(if *in_child { &child } else { &root }).unwrap();
        let id = format!("asked-{at}");
        frame.history.push(function_call(&id).into());
        let requirement = asked_by(&id, Some((*question).clone()));
        let stamp = std::time::UNIX_EPOCH;
        crate::session::machine::continuation::retain_input(frame, &requirement, Some(task), stamp);
    }
    let requests: BTreeSet<_> = calls.iter().map(|(question, ..)| (*question).clone()).collect();
    let presented = SessionInputCommand::Presented {
        requests: requests.into_iter().collect(),
        message_id: waiting.chat_history.last().unwrap().id.clone(),
    };
    crate::session::input::apply(&mut waiting, vec![presented]).unwrap();
    waiting
}

/// A remote question outlives the child agent whose calls asked it, and so does every task it
/// was asked on, also when one message presented the questions of several tasks.
#[test]
fn a_remote_question_keeps_every_task_when_a_child_agent_that_asked_it_ends() {
    let mut asked = asking_child();
    let flight = question(&mut asked.session);
    let hotel = question_for(&mut asked.session, "again", "hotel", "hotel-question");
    let calls = [
        (&flight, "task-42", true),
        (&flight, "task-44", true),
        (&flight, "task-45", false),
        (&hotel, "task-46", true),
    ];
    let waiting = waiting_on_remote(&mut asked, &calls);
    let ended = ended_by_another_task(&asked, waiting.clone());
    let saved = serde_json::to_value(&ended.state).unwrap();
    let input = super::input(Some(serde_json::from_value(saved).unwrap()));
    let restored = Session::new(asked.config.clone(), input).unwrap();
    for (task, question) in [
        ("task-42", Some(&flight)),
        ("task-43", None),
        ("task-44", Some(&flight)),
        ("task-45", Some(&flight)),
        ("task-46", Some(&hotel)),
    ] {
        let offered = restored.offered(None, task, true);
        assert_eq!(offered.iter().map(|asked| &asked.reference).next(), question, "{task}");
        assert_eq!(offered.len(), usize::from(question.is_some()), "{task}");
    }
    let ended = ended_waits(&waiting, &ended.state);
    assert!(ended.is_empty(), "every task still waits on its remote question");
}

/// A remote question that no message presented is still owed to the tasks it was asked on.
#[test]
fn a_remote_question_not_presented_yet_keeps_its_tasks_when_its_child_agent_ends() {
    let mut asked = asking_child();
    let flight = question(&mut asked.session);
    let calls = [(&flight, "task-42", true), (&flight, "task-44", true)];
    let mut waiting = waiting_on_remote(&mut asked, &calls);
    let remote = waiting.remote_agents.get_mut("flights").unwrap();
    for input in remote.tasks.values_mut().flat_map(|task| task.input_requests.values_mut()) {
        input.presented_message_id = None;
    }
    let ended = ended_by_another_task(&asked, waiting);
    let tasks = crate::session::input::asked_by(&ended.state, &flight);
    assert_eq!(tasks, ["task-42".to_owned(), "task-44".to_owned()].into());
}

/// A call saves its own copy of the message that keeps the tasks of an ended child's question.
#[test]
fn a_call_keeps_the_tasks_of_a_remote_question_whose_child_agent_ended() {
    let mut asked = asking_child();
    let flight = question(&mut asked.session);
    let waiting = waiting_on_remote(&mut asked, &[(&flight, "task-42", true)]);
    let ended = ended_by_another_task(&asked, waiting).state;
    let mut heard = ended.chat_history.clone();
    heard.iter_mut().for_each(|message| message.extra.clear());
    let desk = ended.frames[&ended.root_frame_id].agent_name.clone();
    let heard = heard.into_iter().map(ChatItem::Message).collect();
    let called = crate::session::history::voice(Some(ended), "call".into(), desk, heard).unwrap();
    let tasks = crate::session::input::asked_by(&called, &flight);
    assert_eq!(tasks, ["task-42".to_owned()].into());
}

/// The task's second child agent ends too, while the remote question of the first is still open.
#[test]
fn a_task_keeps_waiting_on_a_shared_remote_question_when_its_next_child_agent_ends() {
    let mut asked = asking_child();
    let flight = question(&mut asked.session);
    let calls = [(&flight, "task-42", true), (&flight, "task-44", true)];
    let waiting = waiting_on_remote(&mut asked, &calls);
    let state = ended_by_another_task(&asked, waiting).state;

    let input = SessionInput { task_id: Some("task-44".into()), ..super::input(Some(state)) };
    let session = Session::new(asked.config.clone(), input).unwrap();
    let config = asked.config.clone();
    let mut next = Driver { session, config, effects: Vec::new(), auto_release: false };
    next.send(SessionEvent::Start(message("hotel", Role::User, "Book a hotel")));
    if matches!(next.session.phase, Phase::Routing { .. }) {
        next.send(SessionEvent::InputRouted {
            request_id: routing_id(&next.session),
            result: Some(Ok(InputRoute::NoMatch)),
            usage: Default::default(),
        });
    }
    next.reply("", &[("book", json!({"nights":2}))]);
    next.prepare(json!({"nights":2}));
    let invocation_id = next.invocation();
    next.send(SessionEvent::InvocationReleased { invocation_id, delivered: Default::default() });
    next.reply("Which hotel?", &[]);
    next.present_text();
    let waiting = next.turn().state;
    let ended = ended_by_another_task(&next, waiting.clone());
    let ended = ended_waits(&waiting, &ended.state);
    assert!(ended.is_empty(), "task-44 still waits on the remote question");
}

/// A question that no task was asked, as in a call, is offered only to a direct message.
#[test]
fn a_question_asked_on_no_task_is_offered_to_no_delegated_message() {
    let mut driver = Driver::new(config(false, ChatHistory::Fresh, false), None, "Find flights");
    let asked = vec![question(&mut driver.session), local_question(&mut driver.session)];
    present_unasked(&mut driver, asked);
    assert!(driver.session.offered(None, "task-42", true).is_empty());
    assert_eq!(driver.session.offered(None, "task-42", false).len(), 2);
}

/// The waiting task's question went with the child, or another message answered it.
#[test]
fn a_task_whose_child_agent_ends_or_is_answered_waits_no_more() {
    let mut asked = asking_child();
    asked.reply("Which day?", &[]);
    asked.present_text();
    let waiting = asked.turn().state;
    let ended = ended_by_another_task(&asked, waiting.clone());
    assert_eq!(ended_waits(&waiting, &ended.state), ["task-42"]);

    let mut answered = waiting.clone();
    let child = answered.frames.get_mut(&answered.active_frame_id).unwrap();
    for input in child.input_requests.values_mut() {
        input.state = InputRequestState::Responded;
        input.response_message = Some(message("day", Role::User, "Friday"));
    }
    assert_eq!(ended_waits(&waiting, &answered), ["task-42"]);
}

/// A turn without a message, as after a child agent, is offered only its own task's questions.
#[test]
fn a_delegated_turn_without_a_message_is_offered_only_the_questions_of_its_own_task() {
    for (asked_on, offered) in [("task-42", 1), ("task-43", 0)] {
        let mut driver = Driver::new(config(false, ChatHistory::Fresh, false), None, "Book");
        let name = local_question(&mut driver.session);
        present(&mut driver, vec![name]);
        let session = &mut driver.session;
        let root = session.state.root_frame_id.clone();
        let input = session.state.frames.get_mut(&root).unwrap().input_requests.get_mut("name");
        agent_run::execution::record(&mut input.unwrap().source_message.extra, asked_on, None);
        session.state.execution_id = "task-42".into();
        session.delegated = true;
        session.phase = Phase::NotStarted;
        session.invoke(None, Ts::ZERO, &mut Vec::new());
        assert_eq!(session.phase.invocation().unwrap().run.input_offers().len(), offered);
    }
}

fn function_call(id: &str) -> lk_agents_abi::FunctionCall {
    lk_agents_abi::FunctionCall {
        id: id.into(),
        call_id: id.into(),
        name: "book".into(),
        arguments: "{}".into(),
        created_at: std::time::UNIX_EPOCH,
        extra: Default::default(),
        group_id: None,
    }
}

fn asked_by(
    id: &str,
    input_request: Option<InputRequestRef>,
) -> lk_agents_abi::agent::run::RunInputRequirement {
    lk_agents_abi::agent::run::RunInputRequirement {
        invocation_id: "run".into(),
        call: lk_agents_abi::a2a::turn::PendingCall {
            id: id.into(),
            name: "book".into(),
            call_id: id.into(),
        },
        question: "Which day?".into(),
        verbatim: false,
        input_request,
        presentation_message_id: None,
    }
}

/// Retaining the same question again, during another task's turn, keeps the task that asked it.
#[test]
fn a_replayed_question_keeps_the_task_that_asked_it() {
    let mut driver = Driver::new(config(false, ChatHistory::Fresh, false), None, "Find flights");
    let remote = question(&mut driver.session);
    for input_request in [None, Some(remote)] {
        let mut frame = driver.session.state.frames.values().next().unwrap().clone();
        frame.history.push(function_call("call").into());
        let unasked = frame.clone();
        let requirement = asked_by("call", input_request);
        let stamp = std::time::UNIX_EPOCH;
        crate::session::machine::continuation::retain_input(
            &mut frame,
            &requirement,
            Some("task-42"),
            stamp,
        );
        let first = frame.clone();
        assert_ne!(first, unasked);
        crate::session::machine::continuation::retain_input(
            &mut frame,
            &requirement,
            Some("task-43"),
            stamp,
        );
        assert_eq!(frame, first);
    }
}

/// Tasks 42 and 43 are asked the same question of one remote task, then 43 is asked a new one.
#[test]
fn a_remote_question_can_be_answered_on_every_task_it_was_asked_on_and_on_no_other() {
    let mut driver = Driver::new(config(false, ChatHistory::Fresh, false), None, "Find flights");
    let first = question(&mut driver.session);
    let mut second = first.clone();
    if let InputRequestRef::RemoteTask { request_id, .. } = &mut second {
        *request_id = "flight/input_1".into();
    }
    let state = &mut driver.session.state;
    let frame = state.frames.values_mut().next().unwrap();
    let day = "Which day?";
    let asks = [
        ("a", "task-42", &first, day),
        ("b", "task-43", &first, day),
        ("c", "task-43", &second, day),
        ("told nothing", "task-44", &first, ""),
    ];
    for (id, task, asked, question) in asks {
        frame.history.push(function_call(id).into());
        let requirement = lk_agents_abi::agent::run::RunInputRequirement {
            question: question.into(),
            ..asked_by(id, Some(asked.clone()))
        };
        let stamp = std::time::UNIX_EPOCH;
        crate::session::machine::continuation::retain_input(frame, &requirement, Some(task), stamp);
    }
    let on = |reference: &InputRequestRef, task| {
        crate::session::input::asked_by(state, reference).contains(task)
    };
    assert_eq!(["task-42", "task-43", "task-44"].map(|task| on(&first, task)), [true, true, false]);
    assert_eq!(
        ["task-42", "task-43", "task-44"].map(|task| on(&second, task)),
        [false, true, false]
    );
}

/// The task that a tool's remote question was asked on is saved, also when the model failed after
/// the tool had asked.
#[test]
fn a_remote_question_keeps_its_task_when_the_model_fails() {
    for model_fails in [false, true] {
        let mut cfg = config(false, ChatHistory::Fresh, false);
        cfg.agents.get_mut("desk").unwrap().agent_tools.clear(); // `book` is a plain local tool
        let mut driver = Driver::new(cfg, None, "Find flights");
        let remote = question(&mut driver.session);
        let (request, _) = driver.request();
        driver.stream("", &[("book", json!({"nights": 2}))]);
        driver.prepare(json!({"nights": 2}));
        let call = driver.effects.iter().find_map(|effect| match effect {
            SessionEffect::Run {
                effect: agent_run::AgentRunEffect::ToolPrepare { call, .. },
                ..
            } => Some(*call),
            _ => None,
        });
        let report = lk_agents_abi::llm::tool_executor::ToolReport {
            outcome: lk_agents_abi::llm::tool_executor::ToolOutcome::InputRequired {
                question: "Which day?".into(),
                verbatim: false,
            },
            input_request: Some(Box::new(remote.clone())),
            transition: None,
        };
        driver.run(agent_run::AgentRunEvent::ToolSettled { call: call.unwrap(), report });
        driver.run(if model_fails {
            let kind = lk_agents_abi::errors::ErrorKind::Server;
            let error = lk_agents_abi::errors::ApiError::new(kind, "the provider failed");
            agent_run::AgentRunEvent::LlmFailed { request, error: error.into() }
        } else {
            agent_run::AgentRunEvent::LlmEnded { request }
        });
        let owners = crate::session::input::asked_by(&driver.session.state, &remote);
        assert_eq!(owners, BTreeSet::from(["task-42".into()]), "model fails: {model_fails}");
    }
}
