mod console_reply_plays_out {
    //! A console reply settles on the CLI's playback receipt.
    use lk_agents_fuzz::drive::{Case, Setup, run};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, SayInput};

    // Catches: the console refusing the CLI's unkeyed `AudioPlaybackFinished`, so every spoken reply
    // waited out its playback deadline. The CLI acks each flush it plays.
    #[test]
    fn a_console_say_finishes_on_the_cli_receipt() {
        let setup = Setup { console: true, ..Setup::default() };
        let say = |text: &str| Input::Say {
            text: AgentText(text.into()),
            input: SayInput::Words,
            allow: None,
            to_ctx: true,
        };
        let inputs = vec![
            Input::Advance { ms: Millis(100) },
            say("Hello from the console."),
            Input::Advance { ms: Millis(5_000) },
            say("And a second reply."),
            Input::Advance { ms: Millis(5_000) },
        ];
        let outcome = run(Case { setup, inputs, ..Case::default() });
        assert!(outcome.failures.is_empty(), "{:#?}", outcome.failures);
    }
}

mod cut_reply_keeps_heard_words {
    //! A reply cut mid-playout is committed as the words heard when the output reports the cut late.
    use lk_agents_abi::{ChatItem, Role};
    use lk_agents_core::markup::ChatMessageExt;
    use lk_agents_fuzz::drive::{Run, Setup, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref, SayInput};
    use lk_agents_voice::events::SessionEvent;

    const TEXT: &str = "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve.";

    // Catches: a cut speech reading the synchroniser's words only if the output's report of the cut
    // landed within a few scheduler hops; a host audio source reports later, so interrupted replies
    // were committed whole with words the caller never heard.
    #[test]
    fn a_cut_reply_is_committed_as_heard() {
        let setup = Setup { sync_transcription: true, lagging_output: true, ..Setup::default() };
        let inputs = [
            Input::Say {
                text: AgentText(TEXT.into()),
                input: SayInput::Words,
                allow: None,
                to_ctx: true,
            },
            Input::Advance { ms: Millis(20) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::Advance { ms: Millis(1_000) },
            Input::Interrupt { force: true, wait: false },
            Input::Advance { ms: Millis(2_000) },
        ];
        let run = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let said: Vec<String> = run
            .record
            .host_view()
            .events()
            .into_iter()
            .filter_map(|(_, ev)| match ev {
                SessionEvent::ConversationItemAdded { item, .. } => match item.as_ref() {
                    ChatItem::Message(m) if m.role == Role::Assistant => m.text_content(),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        // The fake's audio is one short chunk and no progress was reported: nothing was heard.
        assert!(
            said.iter().all(|t| TEXT.starts_with(t.trim_end()) && t.len() < TEXT.len()),
            "{said:?}"
        );
    }
}

mod host_interrupt_lands_on_every_end {
    //! A host `interrupt()` lands on the speech it was asked of however that speech ends, and one
    //! asked of a speech that never ran lands nowhere: a done handle reads the core's verdict.
    use lk_agents_fuzz::check::check_all;
    use lk_agents_fuzz::drive::{Run, Setup, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref, SayInput};

    // Catches: an `interrupt()` asked of a `say()` handle before its speech existed was held by the
    // handle and sent once the loop created the speech, which the loop had created done (`say()` with
    // no TTS is refused): the host read the speech interrupted forever while the core had journalled
    // no interruption (`interrupted_handle_is_journalled`, survey seed 453).
    #[test]
    fn an_interrupt_of_a_speech_created_done_lands_nowhere() {
        let inputs = [
            Input::Advance { ms: Millis(100) },
            Input::Say {
                text: AgentText("Hello there.".into()),
                input: SayInput::Words,
                allow: None,
                to_ctx: true,
            },
            Input::InterruptSpeech { speech: Ref::new(0), force: true },
            Input::Advance { ms: Millis(5_000) },
        ];
        let run = simulate(async {
            let mut run =
                Run::start(&Setup { tts: false, ..Setup::default() }, 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        assert!(run.record.applied()[2].accepted, "the scenario: the uncreated handle interrupted");
        let speeches = run.record.host_view().speeches();
        let [speech] = &speeches[..] else { panic!("one speech, got {}", speeches.len()) };
        assert!(speech.is_done() && speech.error().is_some(), "the scenario: the say was refused");
        assert!(!speech.is_interrupted(), "{speech:?}");
        let (failures, _) = check_all(&run.record);
        assert!(failures.is_empty(), "{failures:#?}");
    }
}

mod lost_voice_ends_its_audio_once {
    //! A voice lost after its audio played ends the segment's audio leg once.
    use lk_agents_fuzz::drive::{Outcome, Run, Setup, finish, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref, SayInput};
    use lk_agents_voice::events::{ErrorSource, SessionEvent};
    use lk_agents_voice::trace::{PlayoutStep, Step};

    // Catches: a synthesis failing after its audio played reported its segment as heard with no audio,
    // so the segment ended its audio leg a second time as an unvoiced one; the synchroniser paired the
    // next speech's words with that empty audio and showed them all before any of their audio played
    // (`transcript_follows_audio`, campaign seed 20655).
    #[test]
    fn the_next_speech_words_follow_its_own_audio() {
        let text = |t: &str| AgentText(t.into());
        let setup = Setup { sync_transcription: true, ..Setup::default() };
        simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in [
                Input::GenerateReply { user_input: None, instructions: None, allow: None },
                Input::Advance { ms: Millis(20) },
                // the next text decides the first sentence, which goes to the voice on its own
                Input::LlmText { chat: Ref::new(0), text: text("Let me check that for you.") },
                Input::LlmText { chat: Ref::new(0), text: text(" One") },
                Input::Advance { ms: Millis(20) },
                Input::PlayoutStarted { segment: Ref::new(0) },
                // The voice fails after its audio reached the speaker, which then plays it all.
                Input::TtsFail { tts: Ref::new(0) },
                Input::Advance { ms: Millis(20) },
                Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(5_000) },
                Input::PlayoutFinished { segment: Ref::new(0) },
                Input::Advance { ms: Millis(500) },
                Input::Say {
                    text: text("Anything else?"),
                    input: SayInput::Words,
                    allow: None,
                    to_ctx: true,
                },
                Input::Advance { ms: Millis(5_000) },
            ] {
                run.apply(&input).await;
            }
            let at = |step: fn(&Step) -> bool| {
                run.record.journal().iter().position(|(_, s)| step(s)).expect("the scenario")
            };
            // Audio came first, so the request gives up at once rather than replay it.
            at(|s| {
                matches!(s, Step::Playout(PlayoutStep::PlaybackFinished { interrupted: false, .. }))
            });
            at(|s| {
                matches!(s, Step::Emitted(SessionEvent::Error(e))
                    if e.source == ErrorSource::Tts && !e.recoverable)
            });
            let outcome = finish(run, Outcome::default()).await;
            assert!(outcome.failures.is_empty(), "{:#?}", outcome.failures);
        });
    }
}

mod lost_voice_words_shown_whole {
    //! A reply whose voice is lost before any audio shows its words whole, not paced by the next
    //! reply's audio.
    use lk_agents_fuzz::drive::{Outcome, Run, Setup, TtsAlignment, finish, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref};
    use lk_agents_fuzz::record::Sink;
    use lk_agents_voice::trace::{GenerationStep, Step};

    // Catches: with the voice down from the start, the segment's binding was activated only as its
    // queued words were forwarded, after the segment had decided against ending its audio leg (no
    // transcript chain open yet); the synchroniser kept the words until the next reply's audio paced
    // them (`aligned_transcript_follows_tts`, survey seed 27391).
    #[test]
    fn a_reply_whose_voice_was_down_shows_its_words_before_the_next_reply() {
        let text = |t: &str| AgentText(t.into());
        let setup = Setup {
            sync_transcription: true,
            tts_alignment: TtsAlignment::Words,
            ..Setup::default()
        };
        simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in [
                Input::TtsOutage { down: true },
                Input::GenerateReply { user_input: None, instructions: None, allow: None },
                Input::Advance { ms: Millis(20) },
                Input::LlmText { chat: Ref::new(0), text: text("I'm sorry, I didn't catch that.") },
                Input::LlmEnd { chat: Ref::new(0) },
                Input::Advance { ms: Millis(10_000) },
                Input::TtsOutage { down: false },
                Input::GenerateReply { user_input: None, instructions: None, allow: None },
                Input::Advance { ms: Millis(20) },
                Input::LlmText {
                    chat: Ref::new(1),
                    text: text("Done, your refund is on its way."),
                },
                Input::LlmEnd { chat: Ref::new(1) },
                Input::Advance { ms: Millis(5_000) },
            ] {
                run.apply(&input).await;
            }
            // The first reply's words reached the text output before the next reply's synthesis.
            let next = run.record.journal().iter().find_map(|(at, s)| match s {
                Step::Generation(GenerationStep::TtsRequested { text, .. })
                    if text.contains("refund") =>
                {
                    Some(*at)
                }
                _ => None,
            });
            let next = next.expect("the second reply was synthesised");
            let shown = run.record.sink().iter().any(|(at, call)| {
                *at < next && matches!(call, Sink::Text { text, .. } if text.contains("catch"))
            });
            assert!(shown, "the lost voice's words waited for the next reply's audio");
            let outcome = finish(run, Outcome::default()).await;
            assert!(outcome.failures.is_empty(), "{:#?}", outcome.failures);
        });
    }
}

mod playout_finish_lost {
    //! A playout whose finish the output never reports settles once the output played all of it.
    use lk_agents_fuzz::drive::{Case, Run, Setup, run, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref, SayInput};

    // Catches: an output that played the speech's audio and lost its "playback finished" report (a
    // transport drops it) held the speech waiting on its playout until the session closed, and every
    // speech queued behind it (DST seeds 229, 803 with the lost-finish fault).
    #[test]
    fn a_lost_finish_releases_the_speech_after_its_audio() {
        let inputs = [
            Input::Say {
                text: AgentText("Hello there.".into()),
                input: SayInput::Words,
                allow: None,
                to_ctx: true,
            },
            Input::Advance { ms: Millis(100) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(10_000) },
            Input::Advance { ms: Millis(30_000) },
        ];
        let run = simulate(async {
            let mut run = Run::start(&Setup::default(), 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let host = run.record.host_view();
        let speeches = host.speeches();
        let [speech] = &speeches[..] else { panic!("one speech, got {}", speeches.len()) };
        assert!(speech.is_done(), "the speech still waits on a finish the output lost");
    }

    // Catches: a reply whose model failed after its words and a tool call, its words still played,
    // then cut with the cut's report lost, ended its agent_turn interrupted with no
    // lk.playout.position: the failed step reported itself spoken without where its audio stopped
    // (`spans_nest_and_end`, survey seed 544).
    #[test]
    fn a_cut_turn_whose_model_failed_reports_where_its_audio_stopped() {
        use lk_agents_abi::telemetry::record::{Record, Value};
        use lk_agents_fuzz::input::ToolArgs;
        use lk_agents_voice::events::SessionEvent;
        let inputs = [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(20) },
            Input::LlmText { chat: Ref::new(0), text: AgentText("Let me look that up.".into()) },
            Input::LlmToolCall {
                chat: Ref::new(0),
                name: "lookup".into(),
                args: ToolArgs("{}".into()),
            },
            Input::LlmFail { chat: Ref::new(0) },
            Input::Advance { ms: Millis(20) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(1_000) },
            // The output reports nothing more of this segment, the cut's receipt included.
            Input::PlayoutFinishLost { segment: Ref::new(0) },
            Input::Advance { ms: Millis(100) },
            Input::Interrupt { force: true, wait: false },
            Input::Advance { ms: Millis(5_000) },
            Input::Close { drain: false },
            Input::AwaitExit {},
        ];
        let run = simulate(async {
            let mut run = Run::start(&Setup::default(), 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let turns: Vec<_> = run
            .record
            .host_view()
            .events()
            .iter()
            .filter_map(|(_, event)| match event {
                SessionEvent::Telemetry(records) => Some(records.iter()),
                _ => None,
            })
            .flatten()
            .filter_map(|record| match record {
                Record::Span(span) if span.name == "agent_turn" => Some(span.attributes.clone()),
                _ => None,
            })
            .collect();
        let [turn] = &turns[..] else { panic!("one agent_turn, got {}", turns.len()) };
        let interrupted =
            turn.iter().any(|(k, v)| k == "lk.interrupted" && *v == Value::Bool(true));
        assert!(interrupted, "the scenario: the turn was cut, {turn:?}");
        let position = turn.iter().find_map(|(k, v)| match v {
            Value::Double(seconds) if k == "lk.playout.position" => Some(*seconds),
            _ => None,
        });
        assert!(position.is_some_and(|seconds| seconds > 0.0), "{turn:?}");
    }

    // Catches: a realtime reply cut while its output had lost the playout's reports, the cut's
    // receipt included, ended its agent_turn interrupted with no lk.playout.position
    // (`spans_nest_and_end`, survey seed 378). An unreported cut reports the confirmed progress, a
    // lower bound.
    #[test]
    fn a_realtime_turn_cut_without_its_receipt_reports_the_confirmed_position() {
        use lk_agents_abi::telemetry::record::{Record, Value};
        use lk_agents_fuzz::drive::RealtimeSetup;
        use lk_agents_voice::events::SessionEvent;
        let setup = Setup {
            realtime: Some(RealtimeSetup { turn_detection: false, ..RealtimeSetup::default() }),
            ..Setup::default()
        };
        let inputs = [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(3_000) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(500) },
            Input::PlayoutFinishLost { segment: Ref::new(0) },
            Input::Advance { ms: Millis(100) },
            Input::Interrupt { force: true, wait: false },
            Input::Advance { ms: Millis(5_000) },
            Input::Close { drain: false },
            Input::AwaitExit {},
        ];
        let run = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let turns: Vec<_> = run
            .record
            .host_view()
            .events()
            .iter()
            .filter_map(|(_, event)| match event {
                SessionEvent::Telemetry(records) => Some(records.iter()),
                _ => None,
            })
            .flatten()
            .filter_map(|record| match record {
                Record::Span(span) if span.name == "agent_turn" => Some(span.attributes.clone()),
                _ => None,
            })
            .collect();
        let [turn] = &turns[..] else { panic!("one agent_turn, got {}", turns.len()) };
        let interrupted =
            turn.iter().any(|(k, v)| k == "lk.interrupted" && *v == Value::Bool(true));
        assert!(interrupted, "the scenario: the turn was cut, {turn:?}");
        let position = turn.iter().find_map(|(k, v)| match v {
            Value::Double(seconds) if k == "lk.playout.position" => Some(*seconds),
            _ => None,
        });
        assert!(position.is_some_and(|seconds| seconds > 0.0), "{turn:?}");
    }

    // Catches: a sink that reset mid-speech, dropping what it held, then lost the finish of the
    // speech's later audio held the speech until the close: the dropped audio never counted as
    // played, so the margin never armed (DST seed 10521 with the lost-finish fault).
    #[test]
    fn a_lost_finish_after_a_reset_releases_the_speech() {
        let text = |t: &str| AgentText(t.into());
        let inputs = [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(20) },
            Input::LlmText { chat: Ref::new(0), text: text("Sure, I can") },
            Input::Advance { ms: Millis(20) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::SinkReset { output: Ref::new(0) },
            Input::LlmText { chat: Ref::new(0), text: text(" help with that.") },
            Input::LlmEnd { chat: Ref::new(0) },
            Input::Advance { ms: Millis(20) },
            Input::PlayoutFinishLost { segment: Ref::new(1) },
            Input::Advance { ms: Millis(30_000) },
        ];
        let setup = Setup { sync_transcription: true, ..Setup::default() };
        let run = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let host = run.record.host_view();
        let speeches = host.speeches();
        let [speech] = &speeches[..] else { panic!("one speech, got {}", speeches.len()) };
        assert!(speech.is_done(), "the speech still waits on a finish the output lost");
    }

    // Catches: a speech cut after its output played all of its audio and lost the finish left that
    // segment outstanding on the output's count, so every later playout waited for one finish more
    // than it was owed: the next speech's real finish settled the old segment and the speech waited
    // out the lost-finish margin (DST seeds 7836, 6883 with finishes lost after a reset).
    #[test]
    fn a_cut_after_a_lost_finish_keeps_the_next_playout_in_step() {
        let say = |text: &str| Input::Say {
            text: AgentText(text.into()),
            input: SayInput::Words,
            allow: None,
            to_ctx: true,
        };
        let inputs = [
            say("Hello there."),
            Input::Advance { ms: Millis(100) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(10_000) },
            Input::PlayoutFinishLost { segment: Ref::new(0) },
            Input::Advance { ms: Millis(200) },
            Input::Interrupt { force: true, wait: false },
            Input::Advance { ms: Millis(3_000) },
            say("Goodbye."),
            Input::Advance { ms: Millis(100) },
            Input::PlayoutStarted { segment: Ref::new(1) },
            Input::PlayoutProgressed { segment: Ref::new(1), ms: Millis(10_000) },
            Input::PlayoutFinished { segment: Ref::new(1) },
            Input::Advance { ms: Millis(200) },
        ];
        let run = simulate(async {
            let mut run = Run::start(&Setup::default(), 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let host = run.record.host_view();
        let speeches = host.speeches();
        let [_, next] = &speeches[..] else { panic!("two speeches, got {}", speeches.len()) };
        assert!(next.is_done(), "the next speech waits for a finish its output already reported");
    }

    // Catches: the lost-finish margin started at the playout's next periodic look, up to a margin after
    // the report that completed what the output owed, so a lost finish held the speech for twice the
    // margin (DST seed 6883 with finishes lost after a reset).
    #[test]
    fn a_lost_finish_is_due_a_margin_after_the_last_report() {
        let inputs = [
            Input::Say {
                text: AgentText("Hello there.".into()),
                input: SayInput::Words,
                allow: None,
                to_ctx: true,
            },
            Input::Advance { ms: Millis(100) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::Advance { ms: Millis(1_500) },
            Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(10_000) },
            Input::PlayoutFinishLost { segment: Ref::new(0) },
            Input::Advance { ms: Millis(5_100) },
        ];
        let run = simulate(async {
            let mut run = Run::start(&Setup::default(), 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let host = run.record.host_view();
        let speeches = host.speeches();
        let [speech] = &speeches[..] else { panic!("one speech, got {}", speeches.len()) };
        assert!(speech.is_done(), "the lost finish was not due a margin after the last report");
    }

    // Catches: the speaker's own finish arriving after the playout's lost-finish margin had settled
    // the segment for it was refused by the output fake, which had already let the segment go: the
    // segment stayed open past the close and read as a leak (`nothing_left_live`, campaign seed
    // 11256).
    #[test]
    fn a_finish_reported_after_the_margin_settles_the_segment() {
        let inputs = vec![
            Input::Say {
                text: AgentText("Hello there.".into()),
                input: SayInput::Words,
                allow: None,
                to_ctx: true,
            },
            Input::Advance { ms: Millis(100) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(10_000) },
            Input::Advance { ms: Millis(8_000) },
            Input::PlayoutFinished { segment: Ref::new(0) },
            // The output replaced: no clear at the close settles what it still holds.
            Input::SetAudioOutput { attach: true },
            Input::Advance { ms: Millis(100) },
            Input::Close { drain: true },
            Input::AwaitExit {},
        ];
        let setup = Setup { sync_transcription: true, ..Setup::default() };
        let outcome = run(Case { setup, inputs, ..Case::default() });
        let lost = outcome.reached.iter().any(|step| step == "Playout::FinishLost");
        assert!(lost, "the scenario: the finish came after the limit");
        let failed: Vec<_> = outcome.failures.iter().map(|f| f.contract.as_str()).collect();
        assert!(!failed.contains(&"nothing_left_live"), "{failed:?}");
    }
}

mod refused_speech_announced {
    //! A speech handle refused before it reached the queue is still announced and ended.
    use lk_agents_fuzz::drive::{RealtimeSetup, Run, Setup, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, SayInput};
    use lk_agents_voice::events::SpeechOutcome;

    /// Each speech the host holds a handle for: whether it was announced, and what `SpeechDone`s it
    /// heard.
    fn announced(setup: Setup, inputs: &[Input]) -> Vec<(bool, Vec<SpeechOutcome>)> {
        let run = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in inputs {
                run.apply(input).await;
            }
            run
        });
        run.record
            .host_view()
            .speeches()
            .iter()
            .filter(|s| s.is_known())
            .map(|s| {
                let done = s.done_announcements().into_iter().map(|(_, outcome)| outcome).collect();
                (s.created_at().is_some(), done)
            })
            .collect()
    }

    fn say(input: SayInput) -> Input {
        Input::Say { text: AgentText("Hello.".into()), input, allow: None, to_ctx: true }
    }

    fn realtime() -> Setup {
        // No voice: with one, the TTS speaks what the model cannot.
        Setup {
            realtime: Some(RealtimeSetup { turn_detection: false, ..RealtimeSetup::default() }),
            tts: false,
            ..Setup::default()
        }
    }

    // Catches: `say(words)` with no TTS answered with a failed handle the host stream never heard of
    // (survey seed 0, speech 3).
    #[test]
    fn say_without_tts_is_announced() {
        let setup = Setup { tts: false, ..Setup::default() };
        let inputs = [say(SayInput::Words), Input::Advance { ms: Millis(20) }];
        assert_eq!(announced(setup, &inputs), [(true, vec![SpeechOutcome::Failed])]);
    }

    // Catches: `say(stream)` refused by a realtime model answered with a failed handle the host
    // stream never heard of (survey seed 1, speech 4).
    #[test]
    fn say_stream_on_realtime_is_announced() {
        let inputs = [say(SayInput::TextStream), Input::Advance { ms: Millis(20) }];
        assert_eq!(announced(realtime(), &inputs), [(true, vec![SpeechOutcome::Failed])]);
    }

    // Catches: a realtime `generate_reply()` still waiting on the server when it is interrupted,
    // answered with an interrupted handle the host stream never heard of (survey seed 14, speech 8).
    #[test]
    fn interrupted_realtime_request_is_announced() {
        let inputs = [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Interrupt { force: true, wait: false },
            Input::Advance { ms: Millis(20) },
        ];
        assert_eq!(announced(realtime(), &inputs), [(true, vec![SpeechOutcome::Interrupted])]);
    }
}

mod reply_behind_tool_step {
    //! A reply made while a speech with tools plays asks its model once that speech's step is on the
    //! record, not once the whole speech is over.
    use lk_agents_fuzz::drive::{Run, Setup, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref, ToolArgs};
    use lk_agents_voice::trace::{GenerationStep, Step};

    // Catches: a reply created while a speech played waited for that speech to finish before planning
    // its request, while that speech's follow-up step waited for the floor: both waited until the
    // replan's bound, six seconds of dead air (`speech_settles`, survey seed 14338).
    #[test]
    fn a_reply_behind_a_tool_step_asks_its_model_at_once() {
        let setup = Setup { tools: vec!["lookup".into()], ..Setup::default() };
        let inputs = [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(20) },
            Input::LlmText { chat: Ref::new(0), text: AgentText("Sure, one moment.".into()) },
            // A tool the agent does not have: its error output asks the model for a follow-up step.
            Input::LlmToolCall {
                chat: Ref::new(0),
                name: "missing".into(),
                args: ToolArgs("{}".into()),
            },
            Input::LlmEnd { chat: Ref::new(0) },
            Input::Advance { ms: Millis(200) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::Advance { ms: Millis(200) },
            // Asked while the first speech plays and its tool runs.
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(200) },
            Input::PlayoutFinished { segment: Ref::new(0) },
            Input::Advance { ms: Millis(7_000) },
        ];
        let run = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let ended = run
            .record
            .applied()
            .iter()
            .find(|a| matches!(a.input, Input::PlayoutFinished { .. }))
            .map(|a| a.at.at_ms)
            .expect("the step ended");
        // The requests made after the step ended: the follow-up's and the second reply's.
        let asked: Vec<(u64, u64)> = run
            .record
            .journal()
            .iter()
            .filter_map(|(at, s)| match s {
                Step::Generation(GenerationStep::ChatRequested { speech, .. })
                    if at.at_ms >= ended =>
                {
                    Some((speech.0, at.at_ms - ended))
                }
                _ => None,
            })
            .collect();
        assert!(!asked.is_empty(), "nothing was asked after the step ended");
        assert!(asked.iter().all(|(_, after)| *after < 1_000), "asked late: {asked:?}");
    }
}

mod reply_during_playout {
    //! A reply asked for while the previous one is still playing makes its own model request.
    use lk_agents_fuzz::drive::{Run, Setup, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref};
    use lk_agents_fuzz::record::Kind;

    // Catches: `generate_reply` while the previous reply still spoke interrupted it and never issued
    // its own LLM request, its handle never settling.
    #[test]
    fn a_reply_asked_during_playout_reaches_its_model() {
        let setup = Setup::default();
        let inputs = [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(100) },
            Input::LlmText {
                chat: Ref::new(0),
                text: AgentText("A long first answer that keeps playing for a while.".into()),
            },
            Input::LlmEnd { chat: Ref::new(0) },
            Input::Advance { ms: Millis(100) },
            Input::PlayoutStarted { segment: Ref::new(0) },
            Input::Advance { ms: Millis(500) },
            Input::GenerateReply {
                user_input: None,
                instructions: Some(AgentText("say something else".into())),
                allow: None,
            },
            Input::Advance { ms: Millis(2_000) },
        ];
        let run = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let chats = run.record.resources(Kind::Chat).count();
        assert_eq!(chats, 2, "the second reply never asked its model");
    }
}

mod shown_words_follow_their_playback {
    //! A shown word is the speech's whose playback released it, and counts against that playback.
    use lk_agents_fuzz::drive::{Outcome, Run, Setup, finish, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref};
    use lk_agents_voice::trace::{PlayoutStep, Step};

    // Catches: after a sink reset the rest of a speech's audio plays as a segment of its own, whose
    // reports the speech's playout dropped as another key's: its played position stayed where the
    // reset left it, and the words that playback released were journalled against it, ahead of the
    // audio (`transcript_follows_audio`, campaign seed 13704).
    #[test]
    fn the_rest_after_a_sink_reset_is_the_speechs_playback() {
        let text = |t: &str| AgentText(t.into());
        let setup = Setup { sync_transcription: true, ..Setup::default() };
        simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in [
                Input::GenerateReply { user_input: None, instructions: None, allow: None },
                Input::Advance { ms: Millis(20) },
                // the next text decides the first sentence, which goes to the voice on its own
                Input::LlmText { chat: Ref::new(0), text: text("Your order ships on Tuesday.") },
                Input::LlmText { chat: Ref::new(0), text: text(" It will") },
                Input::Advance { ms: Millis(20) },
                Input::PlayoutStarted { segment: Ref::new(0) },
                Input::Advance { ms: Millis(500) },
                Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(500) },
                // The sink resets mid-speech: the rest of its audio plays as a segment of its own.
                Input::SinkReset { output: Ref::new(0) },
                Input::LlmText { chat: Ref::new(0), text: text(" arrive by Friday afternoon.") },
                Input::LlmEnd { chat: Ref::new(0) },
                Input::Advance { ms: Millis(20) },
                Input::PlayoutStarted { segment: Ref::new(1) },
                Input::Advance { ms: Millis(1_000) },
                Input::PlayoutProgressed { segment: Ref::new(1), ms: Millis(5_000) },
                Input::PlayoutFinished { segment: Ref::new(1) },
                Input::Advance { ms: Millis(1_000) },
            ] {
                run.apply(&input).await;
            }
            let journal: Vec<&Step> = run.record.journal().iter().map(|(_, s)| s).collect();
            let reset = journal
                .iter()
                .position(|s| matches!(s, Step::Playout(PlayoutStep::SinkReset { .. })))
                .expect("the scenario: a sink reset mid-speech");
            assert!(
                journal[reset..]
                    .iter()
                    .any(|s| matches!(s, Step::Playout(PlayoutStep::TranscriptShown { .. }))),
                "the rest's playback released none of the speech's words"
            );
            let outcome = finish(run, Outcome::default()).await;
            assert!(outcome.failures.is_empty(), "{:#?}", outcome.failures);
        });
    }
}

mod skip_reply_turn_no_hook {
    //! A turn committed with `skip_reply` keeps its words without `on_user_turn_completed`.
    use lk_agents_abi::{ChatItem, Role};
    use lk_agents_fuzz::drive::{Run, Setup, simulate};
    use lk_agents_fuzz::input::{Input, Millis, Ref, TurnMode, UserText};
    use lk_agents_voice::agent_session::HookKind;
    use lk_agents_voice::trace::{HandoffStep, Step};

    // Catches: a turn that asks for no reply (`commit_user_turn(skip_reply=True)`, or one AMD
    // consumed) was parked on the developer's `on_user_turn_completed` like any other, its item
    // committed only once the hook answered and stamped with its delay.
    #[test]
    fn a_skip_reply_turn_runs_no_hook() {
        let setup = Setup {
            stt: true,
            turn: TurnMode::Manual,
            hook_bound_ms: Some(1_000),
            ..Setup::default()
        };
        let run = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            let inputs = [
                Input::SttStart { stt: Ref::new(0) },
                Input::SttFinal {
                    utterance: Ref::new(0),
                    text: UserText("yeah hi".into()),
                    speaker: None,
                },
                Input::SttEnd { utterance: Ref::new(0) },
                Input::Advance { ms: Millis(20) },
                Input::CommitUserTurn {
                    transcript_timeout: Millis(100),
                    stt_flush: Millis(0),
                    skip_reply: true,
                },
                Input::Advance { ms: Millis(2_000) },
            ];
            for input in &inputs {
                run.apply(input).await;
            }
            run
        });
        let hooks = run
            .record
            .journal()
            .iter()
            .filter(|(_, s)| {
                matches!(
                    s,
                    Step::Handoff(HandoffStep::HookIssued {
                        kind: HookKind::OnUserTurnCompleted,
                        ..
                    })
                )
            })
            .count();
        assert_eq!(hooks, 0, "on_user_turn_completed ran for a turn that asks for no reply");
        let users = run
            .record
            .host_view()
            .events()
            .into_iter()
            .filter(|(_, ev)| {
                matches!(ev, lk_agents_voice::events::SessionEvent::ConversationItemAdded { item, .. }
                    if matches!(&**item, ChatItem::Message(m) if m.role == Role::User))
            })
            .count();
        assert_eq!(users, 1, "the turn's words reach the record");
    }
}

mod speculative_segment_takes_current_output {
    //! A segment synthesised before its authorization takes the outputs current at its activation: an
    //! audio output detached meanwhile never plays it, and its words show without that audio.
    use lk_agents_fuzz::drive::{Outcome, Run, Setup, finish, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, SayInput};
    use lk_agents_fuzz::record::Sink;

    #[test]
    fn a_segment_synthesised_before_a_detach_plays_nothing_on_the_detached_output() {
        let setup = Setup { sync_transcription: true, ..Setup::default() };
        simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            for input in [
                Input::PauseAuthorization {},
                Input::Say {
                    text: AgentText("Words synthesised ahead.".into()),
                    input: SayInput::Words,
                    allow: None,
                    to_ctx: true,
                },
                Input::Advance { ms: Millis(100) },
                Input::SetAudioOutput { attach: false },
                Input::Advance { ms: Millis(100) },
                Input::ResumeAuthorization {},
                Input::Advance { ms: Millis(5000) },
            ] {
                run.apply(&input).await;
            }
            let sink = run.record.sink();
            assert!(
                !sink.iter().any(|(_, call)| matches!(call, Sink::Audio { .. })),
                "the speech activated after its output was detached: no audio output plays it"
            );
            let shown: String = sink
                .iter()
                .filter_map(|(_, call)| match call {
                    Sink::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(shown, "Words synthesised ahead.");
            let outcome = finish(run, Outcome::default()).await;
            assert!(outcome.failures.is_empty(), "{:#?}", outcome.failures);
        });
    }
}

mod paused_output_stops_the_finish_deadline {
    //! The time the session holds an output paused does not count toward its lost-finish deadline.
    use lk_agents_abi::{ChatItem, Role};
    use lk_agents_fuzz::drive::{Run, Setup, simulate};
    use lk_agents_fuzz::input::{AgentText, Confidence, Count, Input, Millis, Ref, SayInput};
    use lk_agents_voice::events::SessionEvent;

    /// A line of `audio_ms` said and handed to the voice whole.
    fn said(audio_ms: u32) -> Vec<Input> {
        vec![
            Input::Advance { ms: Millis(100) },
            Input::Say {
                text: AgentText("A long answer.".into()),
                input: SayInput::Audio,
                allow: None,
                to_ctx: true,
            },
            Input::FeedAudio { stream: Ref::new(0), chunks: Count(audio_ms / 10) },
            Input::FeedEnd { stream: Ref::new(0) },
        ]
    }

    /// The person's sound with no words. It pauses the agent until `false_interruption_timeout`
    /// (2 s) after it ends: 6.5 s in all, longer than the lost-finish margin.
    fn noise() -> [Input; 5] {
        [
            Input::VadStart { vad: Ref::new(0), speech_ms: Millis(100) },
            Input::Advance { ms: Millis(100) },
            Input::VadInference {
                vad: Ref::new(0),
                probability: Confidence(90),
                speaking: true,
                duration: Millis(800),
            },
            Input::Advance { ms: Millis(4_500) },
            Input::VadEnd { vad: Ref::new(0), silence_ms: Millis(250) },
        ]
    }

    /// The speaker plays `ms` more of the line; `finishes` reports its end.
    fn plays(ms: u64, finishes: bool) -> Vec<Input> {
        let segment = Ref::new(0);
        let mut inputs = vec![
            Input::Advance { ms: Millis(ms) },
            Input::PlayoutProgressed { segment, ms: Millis(ms) },
        ];
        if finishes {
            inputs.push(Input::PlayoutFinished { segment });
            inputs.push(Input::Advance { ms: Millis(100) });
        }
        inputs
    }

    /// A session whose output can pause, after `inputs`.
    async fn after(inputs: Vec<Vec<Input>>) -> Run {
        let setup = Setup { stt: true, vad: true, pausable_output: true, ..Setup::default() };
        let mut run = Run::start(&setup, 0, Default::default()).await;
        for input in inputs.iter().flatten() {
            run.apply(input).await;
        }
        run
    }

    /// Whether each line the agent's history took was flagged cut off.
    fn lines_cut(run: &Run) -> Vec<bool> {
        run.record
            .host_view()
            .events()
            .into_iter()
            .filter_map(|(_, event)| match event {
                SessionEvent::ConversationItemAdded { item, .. } => match item.as_ref() {
                    ChatItem::Message(m) if m.role == Role::Assistant => Some(m.interrupted),
                    _ => None,
                },
                _ => None,
            })
            .collect()
    }

    // Catches: a reply handed to an output paused for longer than its audio plus the lost-finish
    // margin failed with "playback report timed out", never played.
    #[test]
    fn a_reply_handed_to_a_paused_output_plays_when_the_pause_is_lifted() {
        let run = simulate(after(vec![
            said(1_000),
            // handed over as this sound ends; the next one keeps the output paused
            noise().into(),
            vec![Input::Advance { ms: Millis(1_500) }],
            noise().into(),
            vec![
                Input::Advance { ms: Millis(2_100) },
                Input::PlayoutStarted { segment: Ref::new(0) },
            ],
            plays(1_000, true),
        ]));
        assert_eq!(lines_cut(&run), [false]);
    }

    // Catches: the pause before a reply's first audio used up part of the lost-finish deadline, so
    // the reply was cut part way and its whole text kept with the cut-off flag.
    #[test]
    fn a_reply_that_waited_out_a_pause_plays_to_its_end() {
        let run = simulate(after(vec![
            said(5_000),
            // handed over as this sound ends; the next one keeps the output paused
            noise().into(),
            vec![Input::Advance { ms: Millis(1_000) }],
            noise().into(),
            vec![
                Input::Advance { ms: Millis(2_100) },
                Input::PlayoutStarted { segment: Ref::new(0) },
            ],
            plays(1_500, false),
            plays(3_500, true),
        ]));
        assert_eq!(lines_cut(&run), [false]);
    }

    // Catches: a line resumed after a false interruption lost its tail to the same deadline, or
    // only one of its two pauses was left out of it.
    #[test]
    fn a_line_resumed_after_a_false_interruption_plays_to_its_end() {
        let run = simulate(after(vec![
            said(5_000),
            vec![
                Input::Advance { ms: Millis(100) },
                Input::PlayoutStarted { segment: Ref::new(0) },
            ],
            plays(3_100, false),
            noise().into(),
            vec![Input::Advance { ms: Millis(2_100) }],
            plays(900, false),
            noise().into(),
            vec![Input::Advance { ms: Millis(2_100) }],
            plays(1_000, true),
        ]));
        assert_eq!(lines_cut(&run), [false]);
    }

    // Catches: the lost-finish deadline fired while the output was still paused.
    #[test]
    fn a_line_paused_past_its_deadline_is_still_pending() {
        let run = simulate(after(vec![
            said(4_000),
            vec![
                Input::Advance { ms: Millis(100) },
                Input::PlayoutStarted { segment: Ref::new(0) },
            ],
            plays(3_100, false),
            noise().into(),
            // to 9.4 s: due at 9.1 s without the pause, which lasts until 9.9 s
            vec![Input::Advance { ms: Millis(1_500) }],
        ]));
        assert!(!run.record.host_view().speeches()[0].is_done(), "ended while paused");
    }

    // Pins: the deadline runs on after the resume, later by the pause, so a finish never reported
    // is still lost.
    #[test]
    fn a_finish_lost_after_the_resume_is_still_caught() {
        simulate(async {
            let mut run = after(vec![
                said(4_000),
                vec![
                    Input::Advance { ms: Millis(100) },
                    Input::PlayoutStarted { segment: Ref::new(0) },
                ],
                plays(3_100, false),
                noise().into(),
                vec![Input::Advance { ms: Millis(2_100) }],
                plays(900, false),
                // to 15.5 s: due at 9.1 s and the 6.5 s pause
                vec![
                    Input::PlayoutFinishLost { segment: Ref::new(0) },
                    Input::Advance { ms: Millis(4_600) },
                ],
            ])
            .await;
            assert!(!run.record.host_view().speeches()[0].is_done(), "ended before its limit");
            run.apply(&Input::Advance { ms: Millis(200) }).await;
            assert!(run.record.host_view().speeches()[0].is_done(), "outlived its limit");
            assert_eq!(lines_cut(&run), [true]);
        });
    }

    // Catches: an output that started later than the lost-finish margin had its reply failed as
    // never played.
    #[test]
    fn a_line_that_starts_late_plays_whole() {
        let run = simulate(after(vec![
            said(1_000),
            vec![
                Input::Advance { ms: Millis(3_500) },
                Input::PlayoutStarted { segment: Ref::new(0) },
            ],
            plays(1_000, true),
        ]));
        assert_eq!(lines_cut(&run), [false]);
    }

    // Catches: an output that reports no progress had its reply failed when its finish came later
    // than the audio plus the margin.
    #[test]
    fn a_finish_later_than_the_audio_is_not_cut_without_progress() {
        let run = simulate(after(vec![
            said(1_000),
            vec![
                Input::Advance { ms: Millis(100) },
                Input::PlayoutStarted { segment: Ref::new(0) },
                Input::Advance { ms: Millis(4_000) },
                Input::PlayoutFinished { segment: Ref::new(0) },
                Input::Advance { ms: Millis(100) },
            ],
        ]));
        assert_eq!(lines_cut(&run), [false]);
    }

    // Pins: an output that reports nothing after the hand-over ends the speech at its audio plus
    // 5 s, and not before.
    #[test]
    fn an_output_that_reports_nothing_ends_the_speech_at_its_audio_and_the_margin() {
        simulate(async {
            // handed over at 0.1 s, so due at 6.1 s
            let mut run =
                after(vec![said(1_000), vec![Input::Advance { ms: Millis(5_900) }]]).await;
            assert!(!run.record.host_view().speeches()[0].is_done(), "ended before its limit");
            run.apply(&Input::Advance { ms: Millis(200) }).await;
            assert!(run.record.host_view().speeches()[0].is_done(), "outlived its limit");
        });
    }
}

mod speeches_queued_together {
    //! Speeches asked for at once all play, in the order asked, whichever synthesises first.
    use crate::playout::apply_with_playout;
    use lk_agents_fuzz::drive::{RoomLegs, Run, Setup, simulate};
    use lk_agents_fuzz::input::{AgentText, Input, Millis, Ref, SayInput};

    fn say(text: &str) -> Input {
        Input::Say {
            text: AgentText(text.into()),
            input: SayInput::Words,
            allow: None,
            to_ctx: true,
        }
    }

    fn all_play(setup: &Setup, speeches: Vec<Input>) {
        let asked = speeches.len();
        let mut inputs = speeches;
        // The model answers after the `say()`s behind it have synthesised.
        inputs.push(Input::Advance { ms: Millis(1_000) });
        if matches!(inputs[0], Input::GenerateReply { .. }) {
            inputs.extend([
                Input::LlmText { chat: Ref::new(0), text: AgentText("Hi there.".into()) },
                Input::LlmEnd { chat: Ref::new(0) },
            ]);
        }
        inputs.push(Input::Advance { ms: Millis(20_000) });
        let run = simulate(async {
            let mut run = Run::start(setup, 0, Default::default()).await;
            for input in &inputs {
                apply_with_playout(&mut run, input).await;
            }
            run
        });
        let host = run.record.host_view();
        let speeches = host.speeches();
        assert_eq!(speeches.len(), asked);
        let failed: Vec<_> = speeches.iter().filter_map(|speech| speech.error()).collect();
        assert!(failed.is_empty(), "{failed:?}");
        assert!(speeches.iter().all(|speech| speech.completed_normally()));
        let internal = run.record.internal_view();
        let traces: Vec<_> = speeches.iter().map(|speech| internal.speech(speech.id)).collect();
        assert!(traces.iter().all(|trace| trace.audio_played()));
        assert!(traces.is_sorted_by_key(|trace| trace.first_sink_push_at()));
    }

    fn reply() -> Input {
        Input::GenerateReply { user_input: None, instructions: None, allow: None }
    }

    fn room() -> Setup {
        Setup { room_legs: Some(RoomLegs { pre_connect: None }), ..Setup::default() }
    }

    // Catches: a segment numbered when it was bound. A `say()` synthesised while the reply before it
    // still waited on its model took the lower number, and the output, which takes ascending ones,
    // refused it: `output admission refused: the output binding could not be activated`.
    #[test]
    fn a_say_behind_a_slower_reply_plays_after_it() {
        all_play(&Setup::default(), vec![reply(), say("Second.")]);
        all_play(&room(), vec![reply(), say("Second.")]);
    }

    // Catches: a third speech, or the current one, failed because two others had bound ahead of
    // their turn: `output admission refused: output binding capacity is occupied`.
    #[test]
    fn speeches_past_the_two_synthesised_ahead_wait_for_their_turn() {
        for setup in [Setup::default(), room()] {
            all_play(&setup, vec![say("One."), say("Two."), say("Three."), say("Four.")]);
            all_play(&setup, vec![reply(), say("Two."), say("Three."), say("Four.")]);
        }
    }

    // Catches: a speech waiting for its turn to bind that an interruption or the close leaves
    // waiting, or fails.
    #[test]
    fn a_speech_waiting_for_its_turn_ends_with_an_interruption_or_the_close() {
        for cut in [Input::Interrupt { force: true, wait: false }, Input::Close { drain: false }] {
            let interrupts = matches!(cut, Input::Interrupt { .. });
            let mut inputs = vec![say("One."), say("Two."), say("Three."), say("Four.")];
            inputs.extend([Input::Advance { ms: Millis(100) }, cut]);
            inputs.push(Input::Advance { ms: Millis(1_000) });
            if interrupts {
                inputs.extend([say("Five."), Input::Advance { ms: Millis(20_000) }]);
            }
            let run = simulate(async {
                let mut run = Run::start(&room(), 0, Default::default()).await;
                for input in &inputs {
                    apply_with_playout(&mut run, input).await;
                }
                run
            });
            let host = run.record.host_view();
            let speeches = host.speeches();
            let (cut, after) = speeches.split_at(4);
            for speech in cut {
                assert!(
                    speech.is_interrupted()
                        && speech.done_at().is_some()
                        && speech.error().is_none(),
                    "{speech:?}"
                );
            }
            assert_eq!(after.len(), usize::from(interrupts));
            assert!(after.iter().all(|speech| speech.completed_normally()), "{after:?}");
        }
    }
}
