use super::*;
use crate::drive::{Ending, simulate};
use crate::input::ToolArgs;
use lk_agents_voice::events::SessionEvent;

async fn apply(talk: &mut Talk, input: Input) {
    talk.apply(input).await.unwrap_or_else(|_| panic!("the authored tool scenario must progress"));
}

async fn started(name: &str, args: &str) -> Talk {
    started_with_policy(name, args, Policy::Arrival).await
}

async fn started_with_policy(name: &str, args: &str, policy: Policy) -> Talk {
    let setup = Setup { stt: true, vad: true, tools: vec![name.into()], ..Setup::default() };
    let mut talk = Talk::start(setup, 0, 2_000, Dials::conversation(), policy).await;
    talk.host.during = 0;
    talk.host.speaking = 0;
    talk.host.fillers = 0;
    talk.host.voice_tasks = 0;
    talk.host.tool_calls = 0;
    talk.providers.llm_fails = 0;
    talk.planned.insert(0);
    for input in [
        Input::GenerateReply { user_input: None, instructions: None, allow: None },
        Input::Advance { ms: Millis(100) },
        Input::LlmToolCall { chat: Ref::new(0), name: name.into(), args: ToolArgs(args.into()) },
        Input::LlmEnd { chat: Ref::new(0) },
        Input::Advance { ms: Millis(100) },
    ] {
        apply(&mut talk, input).await;
    }
    talk
}

async fn finish(mut talk: Talk) {
    apply(&mut talk, Input::Close { drain: false }).await;
    apply(&mut talk, Input::AwaitExit {}).await;
    let outcome = crate::drive::finish(talk.run, talk.outcome).await;
    assert!(outcome.ok(), "{:#?}", outcome.failures);
    assert!(matches!(outcome.ending, Ending::Completed));
}

#[test]
fn adversarial_search_does_not_move_scheduled_tool_updates_off_their_timeline() {
    for policy in [Policy::Arrival, Policy::BasicPos, Policy::TaskBridge] {
        simulate(async {
            let mut talk = started_with_policy(
                TRACK_DELIVERY_TOOL,
                r#"{"tracking_number":"PKG1042"}"#,
                policy,
            )
            .await;
            let opened = talk.run.record.resource(Kind::Tool, 0).unwrap().opened_at().at_ms;
            let events = talk.tool_schedule(0, TRACK_DELIVERY_TOOL, opened, ToolMode::Updates);
            talk.tool_events.insert(0, events);
            // Stray inputs belong between actor steps; a clock wait must still deliver each
            // independent external event when due, even with aggressive adversarial exploration.
            talk.randomness = 1_000.0;
            talk.advance(opened + 5_100 - talk.now_ms())
                .await
                .unwrap_or_else(|_| panic!("tool timeline must progress"));
            let reports: Vec<_> = talk.run.record.applied().iter().filter(|a| matches!(a.input,
                Input::ToolAnswered { tool, .. } | Input::ToolUpdate { tool, .. } if tool.nth == 0
            )).map(|a| (a.at.at_ms - opened, a.accepted)).collect();
            assert_eq!(reports, [(1_000, true), (3_000, true), (5_000, true)]);
            assert_eq!(talk.run.record.tool_activity().num_updates, 2);
            talk.randomness = 0.0;
            finish(talk).await;
        });
    }
}

#[test]
fn concrete_tool_validation_admits_only_matching_arguments() {
    simulate(async {
        let invalid = started(ORDER_LOOKUP_TOOL, r#"{"order_id":17}"#).await;
        assert!(invalid.run.record.host_view().tools_run().is_empty());
        finish(invalid).await;
        let valid = started(ORDER_LOOKUP_TOOL, r#"{"order_id":"A1042"}"#).await;
        assert_eq!(valid.run.record.host_view().tools_run().len(), 1);
        finish(valid).await;
    });
}

#[test]
fn a_slow_tool_runs_across_agent_speech_user_speech_and_interruption() {
    simulate(async {
        let mut talk = started(ORDER_LOOKUP_TOOL, r#"{"order_id":"A1042"}"#).await;
        let opened = talk.run.record.resource(Kind::Tool, 0).unwrap().opened_at().at_ms;
        let events = talk.tool_schedule(0, ORDER_LOOKUP_TOOL, opened, ToolMode::Slow);
        let due = events.front().unwrap().0;
        talk.tool_events.insert(0, events);
        apply(
            &mut talk,
            Input::FillerStart {
                tool: Ref::new(0),
                speech: Ref::new(0),
                delay: Millis(0),
                interval: None,
                text: Some(AgentText(READ_OUT.into())),
            },
        )
        .await;
        talk.advance(1_000).await.unwrap_or_else(|_| panic!("filler must start"));
        talk.hear().await.unwrap_or_else(|_| panic!("the speaker must start"));
        assert!(talk.hearing(), "a filler must play while the tool waits");
        for input in [
            Input::MicFrames { mic: Ref::new(0), chunks: Count(10) },
            Input::VadStart { vad: Ref::new(0), speech_ms: Millis(1_000) },
            Input::Interrupt { force: true, wait: false },
        ] {
            apply(&mut talk, input).await;
        }
        assert!(
            talk.run.record.live().has(Kind::Tool, 0),
            "speech interruption must preserve the body"
        );
        talk.advance(due.saturating_sub(talk.now_ms()) + 100)
            .await
            .unwrap_or_else(|_| panic!("the slow result must arrive"));
        let answer = talk
            .run
            .record
            .applied()
            .iter()
            .find(|a| {
                matches!(a.input,
            Input::ToolAnswered { tool, .. } if tool.nth == 0)
            })
            .unwrap();
        assert!(answer.accepted && answer.at.at_ms >= opened + 4_000);
        assert!(talk.run.record.host_view().events().iter().any(|(_, event)| matches!(
            event,
            SessionEvent::UserStateChanged {
                new: lk_agents_abi::voice::events::UserState::Speaking,
                ..
            }
        )));
        let activity = talk.run.record.tool_activity();
        assert_eq!(activity.num_slow, 1);
        assert_eq!(activity.num_with_agent_speech, 1);
        assert_eq!(activity.num_with_user_speech, 1);
        finish(talk).await;
    });
}

#[test]
fn an_async_tool_sends_ordered_updates_then_finishes_on_its_own_timeline() {
    simulate(async {
        let mut talk = started(TRACK_DELIVERY_TOOL, r#"{"tracking_number":"PKG1042"}"#).await;
        let opened = talk.run.record.resource(Kind::Tool, 0).unwrap().opened_at().at_ms;
        let events = talk.tool_schedule(0, TRACK_DELIVERY_TOOL, opened, ToolMode::Updates);
        let end = events.back().unwrap().0;
        let first = events.front().unwrap().0;
        talk.tool_events.insert(0, events);
        talk.advance(first - talk.now_ms() + 100)
            .await
            .unwrap_or_else(|_| panic!("the first progress update must arrive"));
        assert!(talk.run.tool_detached(0));
        apply(&mut talk, Input::Interrupt { force: true, wait: false }).await;
        assert!(talk.run.record.live().has(Kind::Tool, 0));
        talk.advance(end - talk.now_ms() + 200)
            .await
            .unwrap_or_else(|_| panic!("the update sequence must finish"));
        let deliveries: Vec<_> = talk
            .run
            .record
            .applied()
            .iter()
            .filter(|a| matches!(a.input, Input::ToolAnswered { .. } | Input::ToolUpdate { .. }))
            .collect();
        assert_eq!(deliveries.len(), 3);
        assert!(deliveries.iter().all(|a| a.accepted));
        assert!(matches!(
            deliveries[0].input,
            Input::ToolAnswered { answer: ToolAnswer::Detached, .. }
        ));
        assert!(matches!(deliveries[1].input, Input::ToolUpdate { progress: Some(_), .. }));
        assert!(matches!(deliveries[2].input, Input::ToolUpdate { progress: None, .. }));
        assert!(deliveries[0].at.at_ms < deliveries[1].at.at_ms);
        assert!(deliveries[1].at.at_ms < deliveries[2].at.at_ms);
        assert!(deliveries[2].at.at_ms >= opened + 5_000);
        assert_eq!(talk.run.record.tool_activity().num_updates, 2);
        finish(talk).await;
    });
}

#[test]
fn shutdown_cancels_a_stalled_body_and_discards_its_pending_events() {
    simulate(async {
        let mut talk = started(ORDER_LOOKUP_TOOL, r#"{"order_id":"A1042"}"#).await;
        let events = talk.tool_schedule(0, ORDER_LOOKUP_TOOL, talk.now_ms(), ToolMode::Stalled);
        talk.tool_events.insert(0, events);
        talk.advance(5_000)
            .await
            .unwrap_or_else(|_| panic!("a stalled body must allow time to pass"));
        assert!(talk.run.record.live().has(Kind::Tool, 0));
        assert!(
            !talk
                .run
                .record
                .applied()
                .iter()
                .any(|a| matches!(a.input, Input::ToolAnswered { .. }))
        );
        apply(&mut talk, Input::Close { drain: false }).await;
        apply(&mut talk, Input::AwaitExit {}).await;
        assert!(
            !talk.run.record.live().has(Kind::Tool, 0),
            "phase {:?}, finished {}, hooks {:?}, recent {:?}",
            talk.run.record.phase(),
            talk.run.record.driver_finished(),
            talk.run.record.live().of(Kind::Hook),
            talk.run.record.journal().iter().rev().take(12).collect::<Vec<_>>()
        );
        talk.plan_tools();
        assert!(talk.tool_events.is_empty());
        finish(talk).await;
    });
}

#[test]
fn closing_after_an_update_cancels_the_remaining_background_work() {
    simulate(async {
        let mut talk = started(TRACK_DELIVERY_TOOL, r#"{"tracking_number":"PKG1042"}"#).await;
        let opened = talk.run.record.resource(Kind::Tool, 0).unwrap().opened_at().at_ms;
        let events = talk.tool_schedule(0, TRACK_DELIVERY_TOOL, opened, ToolMode::Updates);
        let first = events.front().unwrap().0;
        talk.tool_events.insert(0, events);
        talk.advance(first - talk.now_ms() + 100)
            .await
            .unwrap_or_else(|_| panic!("the first update must arrive"));
        assert!(talk.run.tool_detached(0));
        apply(&mut talk, Input::Close { drain: false }).await;
        apply(&mut talk, Input::AwaitExit {}).await;
        talk.plan_tools();
        assert!(talk.tool_events.is_empty());
        assert!(
            !talk
                .run
                .record
                .applied()
                .iter()
                .any(|a| matches!(a.input, Input::ToolUpdate { progress: None, .. }))
        );
        finish(talk).await;
    });
}

#[test]
fn updates_during_speech_wait_and_are_batched_after_natural_playout() {
    use lk_agents_voice::trace::{PlayoutStep, Step, ToolStep};

    for policy in [Policy::Arrival, Policy::BasicPos, Policy::TaskBridge] {
        simulate(async {
            let mut talk = started_with_policy(
                TRACK_DELIVERY_TOOL,
                r#"{"tracking_number":"PKG1042"}"#,
                policy,
            )
            .await;
            talk.providers.sink_resets = 0;
            let opened = talk.run.record.resource(Kind::Tool, 0).unwrap().opened_at().at_ms;
            let events = talk.tool_schedule(0, TRACK_DELIVERY_TOOL, opened, ToolMode::Updates);
            let first = events.front().unwrap().0;
            let final_at = events.back().unwrap().0;
            talk.tool_events.insert(0, events);
            // The first progress detaches the body. Supply a long model reply explicitly so later
            // progress and the final result both arrive while a real audio segment is playing.
            let until_first = first - talk.now_ms();
            apply(&mut talk, Input::Advance { ms: Millis(until_first) }).await;
            talk.deliver_tool_due()
                .await
                .unwrap_or_else(|_| panic!("the first update must arrive"));
            apply(&mut talk, Input::Advance { ms: Millis(100) }).await;
            let chat = talk
                .run
                .record
                .live()
                .of(Kind::Chat)
                .into_iter()
                .next()
                .expect("the first update must allow a model reply");
            talk.planned.insert(chat);
            for input in [
                Input::LlmText { chat: Ref::new(chat), text: AgentText(READ_OUT.into()) },
                Input::LlmEnd { chat: Ref::new(chat) },
                Input::Advance { ms: Millis(100) },
            ] {
                apply(&mut talk, input).await;
            }
            talk.hear().await.unwrap_or_else(|_| panic!("the long reply must start playing"));
            talk.advance(20)
                .await
                .unwrap_or_else(|_| panic!("the playback receipt must reach production"));
            assert!(talk.hearing());
            let (playing_at, original) = talk
                .run
                .record
                .journal()
                .iter()
                .rev()
                .find_map(|(at, step)| match step {
                    Step::Playout(PlayoutStep::PlaybackStarted { speech }) => {
                        Some((at.at_ms, speech.0))
                    }
                    _ => None,
                })
                .expect("the original speech started playing");
            let num_replies_before = talk
                .run
                .record
                .journal()
                .iter()
                .filter(|(_, step)| matches!(step, Step::Tool(ToolStep::ReplyScheduled { .. })))
                .count();
            let segment = talk.first(Kind::Segment).expect("the original speech has audio");
            let length = talk.segment_ms(segment).expect("the output received audio frames");
            assert!(playing_at + length > final_at + 200, "the speech must span all tool events");

            talk.advance(final_at - talk.now_ms() + 200)
                .await
                .unwrap_or_else(|_| panic!("updates must arrive while the speech continues"));
            let deliveries: Vec<_> = talk
                .run
                .record
                .applied()
                .iter()
                .filter(|a| matches!(a.input, Input::ToolUpdate { .. }))
                .collect();
            assert_eq!(deliveries.len(), 2);
            assert!(deliveries.iter().all(|a| a.accepted && a.at.at_ms < playing_at + length));
            let speech = talk.run.record.host_view().speech(original);
            assert!(speech.done_announcements().is_empty());
            let num_replies_during = talk
                .run
                .record
                .journal()
                .iter()
                .filter(|(_, step)| matches!(step, Step::Tool(ToolStep::ReplyScheduled { .. })))
                .count();
            assert_eq!(
                num_replies_during, num_replies_before,
                "progress and final results must wait behind the current speech"
            );

            // Finish exactly the audio that was supplied, then allow the queued summary to run.
            talk.advance((playing_at + length).saturating_sub(talk.now_ms()))
                .await
                .unwrap_or_else(|_| panic!("the original audio must play to its end"));
            apply(
                &mut talk,
                Input::PlayoutProgressed { segment: Ref::new(segment), ms: Millis(length) },
            )
            .await;
            apply(&mut talk, Input::PlayoutFinished { segment: Ref::new(segment) }).await;
            talk.advance(100)
                .await
                .unwrap_or_else(|_| panic!("natural completion must release the summary"));
            let speech = talk.run.record.host_view().speech(original);
            let announcements = speech.done_announcements();
            assert_eq!(announcements.len(), 1, "the original speech must finish exactly once");
            let (done, outcome) = announcements[0];
            assert_eq!(
                outcome,
                lk_agents_voice::events::SpeechOutcome::Completed,
                "tool updates must not cut the original speech"
            );
            let replies: Vec<_> = talk
                .run
                .record
                .journal()
                .iter()
                .filter_map(|(at, step)| match step {
                    Step::Tool(ToolStep::ReplyScheduled { speech, update_ids, .. }) => {
                        Some((*at, *speech, update_ids.clone()))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                replies.len(),
                num_replies_before + 1,
                "updates ready together should produce one follow-up"
            );
            let (scheduled, reply, ids) = replies.last().unwrap();
            let playout_finished = talk
                .run
                .record
                .applied()
                .iter()
                .find(|a| {
                    a.accepted
                        && matches!(
                            a.input, Input::PlayoutFinished { segment: s } if s.nth == segment
                        )
                })
                .expect("the original playback completed")
                .at;
            assert!(scheduled.seq > playout_finished.seq && scheduled.at_ms >= done.at_ms);
            let updates: Vec<_> = talk
                .run
                .record
                .journal()
                .iter()
                .filter_map(|(_, step)| match step {
                    Step::Tool(ToolStep::Updated { id, .. }) => Some(id.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(*ids, updates, "the summary must retain both progress and the final result");
            assert!(
                talk.run.record.resources(Kind::Chat).any(|r| match r.detail() {
                    Detail::Chat { ctx_ids, .. } if r.opened_at().seq > playout_finished.seq =>
                        ids.iter().all(|id| ctx_ids.contains(id)),
                    _ => false,
                }),
                "the follow-up model request must actually receive the pending updates"
            );
            for _ in 0..100 {
                talk.advance(100)
                    .await
                    .unwrap_or_else(|_| panic!("the summary must generate audio"));
                talk.hear().await.unwrap_or_else(|_| panic!("the summary must start playing"));
                if talk.run.record.journal().iter().any(|(_, step)| {
                    matches!(step,
                Step::Playout(PlayoutStep::PlaybackStarted { speech }) if speech == reply)
                }) {
                    break;
                }
            }
            assert!(talk.run.record.journal().iter().any(|(at, step)| matches!(step,
            Step::Playout(PlayoutStep::PlaybackStarted { speech }) if speech == reply && at.seq > playout_finished.seq)));
            finish(talk).await;
        });
    }
}
