use super::*;
use lk_agents_abi::voice::console::ConsolePort;
use lk_agents_abi::voice::session::{VoiceSession as _, VoiceSessionArgs};

impl Run {
    /// Build a session through the host's API, over the fake room and the fakes, and start it.
    ///
    /// The probe is installed before `start()`, so the driver's first step is stamped from the
    /// same counter as everything else, keeping the recording a happens-before order.
    pub async fn start(setup: &Setup, schedule: u64, policy: Policy) -> Run {
        Self::start_with(setup, schedule, policy, |_, _| {}).await
    }

    /// Configure production session arguments over the same controlled ports and scheduler.
    pub async fn start_with(
        setup: &Setup,
        schedule: u64,
        policy: Policy,
        configure: impl FnOnce(&mut VoiceSessionArgs, &Arc<Registry>),
    ) -> Run {
        let wall_clock = Arc::new(fakes::clock::SkewClock::new(Arc::new(
            lk_agents_runtime::net::clock::SimClock::new(),
        )));
        let time = Timebase::of_clock(wall_clock.clone());
        let stamps = Stamps::new(time.clone());
        let gate = (policy == Policy::TaskBridge).then(|| Arc::new(super::queue::Gate::new()));
        let tasks = Arc::new(Tasks {
            runtime: tokio::runtime::Handle::current(),
            stamps: stamps.clone(),
            spawned: Mutex::default(),
            world: Mutex::default(),
            gate,
        });
        let world: Arc<dyn Spawner> = Arc::new(World(tasks.clone()));
        let (registry, records) = Registry::new(stamps.clone(), world.clone());
        registry.set_refuse_cancel(setup.tools_refuse_cancel);
        if let Some(script) = setup.remote {
            let observer = Arc::downgrade(&registry);
            let observe: fakes::a2a_peer::Observer = Arc::new(move |step| {
                if let Some(registry) = observer.upgrade() {
                    registry.record_remote(step);
                }
            });
            registry.attach_remote(fakes::a2a_peer::RemotePeer::new(script, observe, time.clock()));
        }
        // The name identifies diagnostics; mutable RPC routes belong to each room instance.
        let room = crate::fakes::room::FakeRtc::new(
            time.clock(),
            lk_agents_runtime::rtc::events::RoomEventBus::port,
        )
        .room(&format!("room-{schedule}"));
        let bindings = registry.clone();
        room.observe_host_loop(Arc::new(move |object, thread| {
            bindings.record_host_binding(object, thread)
        }));

        // The host's own gate (`agent_session.py`) decides whether an adaptive detector is handed
        // over: a port under `Manual` turn detection, say, is a session no host ever assembles.
        let adaptive = setup.interruption
            && matches!(
                resolve_interruption_detector(&InterruptionGateInputs {
                    stt: (setup.stt && setup.realtime.is_none())
                        .then_some(SttGate { aligned_transcript: true, streaming: true }),
                    realtime: setup.realtime.is_some().then_some(RealtimeGate {
                        server_turn_detection: !setup.vad && !setup.stt
                    }),
                    has_vad: setup.vad,
                    turn_detection: turn_detection(setup.turn),
                    allow_interruptions: true,
                    asked: [None, Some(InterruptionMode::Adaptive)],
                    deployment: Deployment::Dev,
                }),
                InterruptionGate::Build
            );
        let connect = Duration::from_millis(setup.connect_ms.unwrap_or(0));
        let refs: Arc<dyn RefRegistry> = Arc::new(NoopRefs);
        // A voice call always has a microphone; the legs are what listens to it. The host's own
        // is minted like an output, so its `nth` is what a `Ref<Mic>` names; the room's is the
        // person's track, minted when they join.
        let legs = setup.room_legs;
        // The console's socket is a leg of the host's like the fakes, so the room's stay off.
        let console = setup
            .console
            .then(|| fakes::FakeCli::connect(world.clone(), time.clock(), Some(registry.clone())));
        let host_mic = (legs.is_none() && console.is_none()).then(|| {
            let (mic, frames) = fakes::FakeAudioInput::new();
            (mic, frames, registry.new_mic())
        });
        let options = <SessionOptions as lk_agents_abi::voice::session::SessionOptions>::new(
            session_kwargs(setup),
            session_conn(setup),
        );
        let room_io = RoomIoConfig {
            close_on_disconnect: setup.room.is_some_and(|r| r.close_on_disconnect),
            delete_room_on_close: setup.room.is_some_and(|r| r.delete_room_on_close),
            // With its own legs, the host has turned the room's off, as `agent_session.py` does.
            audio_input: legs.map(|legs| AudioInputConfig {
                sample_rate: SAMPLE_RATE,
                noise_cancellation: setup
                    .failing_processors
                    .map(|_| lk_agents_abi::HostRef::new(1 << 41, &refs)),
                auto_gain_control: setup
                    .failing_processors
                    .is_none_or(|faults| faults.gain_control.is_some()),
                pre_connect_audio: legs.pre_connect.is_some(),
                pre_connect_audio_timeout: Duration::from_millis(super::PRE_CONNECT_TIMEOUT_MS),
                ..AudioInputConfig::default()
            }),
            audio_output: legs.map(|_| AudioOutputConfig {
                publish: lk_agents_abi::voice::rtc::TrackPublishOptions {
                    sample_rate: SAMPLE_RATE,
                    ..Default::default()
                },
            }),
            video_input: setup.room_camera,
            transcription_output: Some(TranscriptionOutputConfig {
                sync_transcription: Some(setup.sync_transcription),
                ..TranscriptionOutputConfig::default()
            }),
            ..RoomIoConfig::default()
        };
        let pipeline = setup.realtime.is_none();
        // The providers, and the nodes an agent overriding them opens over each.
        let stt = setup.stt.then(|| session_stt(setup, &registry, connect));
        let llm = pipeline.then(|| fakes::FakeLlm::new(registry.clone()) as Arc<Llm>);
        // A realtime session has a voice too when the developer gives one: it speaks `say()`, and
        // a text-only model's replies.
        let tts = setup.tts.then(|| {
            fakes::FakeTts::new(
                registry.clone(),
                fakes::TtsOptions {
                    latency: setup.tts_latency,
                    timing: setup.timing(),
                    streaming: !setup.chunked_tts,
                    alignment: setup.tts_alignment,
                    markup: setup.tts_markup,
                    pacing: setup.tts_pacing,
                },
            ) as Arc<Tts>
        });
        let stt_node = stt.is_some() && setup.nodes.is_some_and(|on| on.stt);
        let providers = Legs {
            llm: llm.clone(),
            tts: tts.clone(),
            stt: stt.clone(),
            stt_node,
            clock: time.clock(),
        };
        let nodes = agent_nodes(setup, &registry, OPENING_AGENT, &providers);
        // The avatar worker is in the room before its stream is opened to it. Its reports cross
        // as they are sent, so the sink gives up on one after a clear as in production.
        let avatar_sink = (setup.avatar && console.is_none()).then(|| {
            room.add_participant(AVATAR, ParticipantKind::Agent);
            Arc::new(lk_agents_runtime::avatar::output::DataStreamAudioOutput::new(
                room.clone(),
                AVATAR.into(),
                Some(SAMPLE_RATE),
                None,
                Some(Duration::from_secs(2)),
                setup.avatar_reports_start,
                time.clock(),
                tasks.clone(),
            ))
        });
        let host: super::HostJournal = Arc::default();
        let store = match setup.storage {
            Some(storage) => Some(
                fakes::FakeStore::open(storage, schedule, registry.clone(), time.clock()).await,
            ),
            None => None,
        };
        let mut args = VoiceSessionArgs {
            instructions: Some(setup.instructions.clone()),
            agent: OPENING_AGENT.into(),
            stt,
            vad: setup.vad.then(|| match setup.vad_stall_ms {
                None => fakes::FakeVad::new(registry.clone()) as Arc<VadLeg>,
                Some(ms) => fakes::FakeVad::plugin(registry.clone(), Duration::from_millis(ms))
                    as Arc<VadLeg>,
            }),
            llm,
            realtime: setup
                .realtime
                .map(|server| {
                    let vad = server.turn_detection.then_some(if server.semantic {
                        fakes::RealtimeVad::Semantic
                    } else {
                        fakes::RealtimeVad::Server
                    });
                    if server.duplex {
                        let clock = time.clock();
                        let duplex = fakes::FakeDuplex::new(
                            registry.clone(),
                            server.seed,
                            server.delays.late_words,
                            clock,
                            tasks.clone(),
                        );
                        return duplex as Arc<dyn Realtime>;
                    }
                    let setup = fakes::ServerSetup {
                        provider: server.provider,
                        vad,
                        seed: server.seed,
                        connect,
                        tool_calls: server.tool_calls,
                        text_only: server.text_only,
                        fallback: server.fallback && server.fallback_provider.is_none(),
                        timing: setup.timing(),
                        delays: server.delays,
                    };
                    let primary = fakes::FakeRealtime::new(
                        registry.clone(),
                        setup.clone(),
                        time.clock(),
                        tasks.clone(),
                    );
                    let Some(provider) = server.fallback_provider else {
                        return primary as Arc<dyn Realtime>;
                    };
                    let secondary = fakes::FakeRealtime::new(
                        registry.clone(),
                        fakes::ServerSetup { provider, ..setup },
                        time.clock(),
                        tasks.clone(),
                    );
                    use lk_agents_inference::fallback::{
                        IgnoreEvents,
                        realtime::{ChainModel, RealtimeFallbackModel},
                    };
                    Arc::new(
                        RealtimeFallbackModel::new(
                            vec![ChainModel::Native(primary), ChainModel::Native(secondary)],
                            0.0,
                            None,
                            true,
                            Arc::new(IgnoreEvents),
                            time.clock(),
                        )
                        .expect("the test providers have matching capabilities"),
                    ) as Arc<dyn Realtime>
                })
                .map(lk_agents_abi::llm::fallback::RealtimeLeg::Native),
            tts,
            on_event: Some(Arc::new(WireSink)),
            turn_detector: setup.eot.then(|| fakes::FakeEot::new(registry.clone()) as Arc<EotDet>),
            interruption_detector: adaptive.then(|| {
                Arc::new(fakes::FakeInterruptionSource(registry.clone()))
                    as Arc<dyn InterruptionSource>
            }),
            room_io_config: room_io,
            tools: Some(fakes::tools::tool_infos(&setup.tools)),
            voice_agent: Some(fakes::frame(&registry, OPENING_AGENT, &setup.tools)),
            transcription_node: nodes.transcription,
            llm_node: nodes.llm,
            tts_node: nodes.tts,
            stt_node: nodes.stt,
            host_audio_input: match &console {
                Some((io, _)) => Some(io.clone().as_audio_input()),
                None => host_mic.as_ref().map(|(mic, _, _)| mic.clone() as Arc<AudioIn>),
            },
            host_audio_output: match &console {
                Some((io, _)) => Some(io.clone().as_audio_output()),
                None if setup.avatar => avatar_sink
                    .as_ref()
                    .map(|sink| sink.clone() as Arc<dyn lk_agents_abi::voice::io::AudioOutput>),
                None => legs.is_none().then(|| {
                    fakes::FakeAudioOutput::new(
                        registry.clone(),
                        setup.pausable_output,
                        setup.lagging_output,
                        setup.output_fault,
                        setup.unreported_clear,
                    ) as _
                }),
            },
            host_video_input: setup
                .video
                .then(|| fakes::FakeVideoInput::new(&registry) as Arc<VideoIn>),
            video_sampler: setup.video_sampler.then_some(
                lk_agents_abi::voice::session::VoiceActivityVideoSampler {
                    speaking_fps: 1.0,
                    silent_fps: 0.3,
                },
            ),
            host_transcription_output: legs.is_none().then(|| {
                fakes::FakeTranscriptionOutput::new(
                    registry.clone(),
                    setup.transcription_output_raises,
                ) as _
            }),
            hook_bound: setup.hook_bound_ms.map(|ms| ms as f64 / 1000.0),
            max_unrecoverable_errors: setup.max_unrecoverable_errors,
            storage: store.as_ref().map(|store| store.port.clone()),
            session_sink: store.as_ref().map(|store| store.session_sink()),
            stt_context: (!setup.keyterms.is_empty() || setup.keyterm_detection.is_some()).then(
                || SttContextConfig {
                    keyterms: Some(setup.keyterms.clone()),
                    keyterm_detection: setup.keyterm_detection.map(|k| KeytermDetectionConfig {
                        enabled: Some(true),
                        llm: Some(DetectionLlm::Instance),
                        turn_interval: Some(k.turn_interval),
                        max_keyterms: k.max_keyterms,
                        instructions: None,
                        timeout: k.timeout_ms.map(|ms| ms as f64 / 1000.0),
                    }),
                    ..SttContextConfig::default()
                },
            ),
            // `KeytermDetectionOptions(llm=...)`: the detection LLM the host resolved.
            keyterm_llm: setup
                .keyterm_detection
                .map(|_| fakes::FakeLlm::new(registry.clone()) as Arc<Llm>),
            delegation: setup.input_routing.then(|| lk_agents_abi::delegation::DelegationOptions {
                routing_model: Some(fakes::FakeLlm::new(registry.clone()) as Arc<Llm>),
            }),
            session_id: Some("AS_fuzz".into()),
            id_seed: Some(0x5eed),
            // `ConsoleCall`: the session hosts the CLI's requests on the console's socket.
            remote_session: console.as_ref().map(|_| {
                Arc::new(fakes::FakeConsolePort)
                    as Arc<dyn lk_agents_voice::remote_session::SessionPort>
            }),
            console: console
                .as_ref()
                .map(|(io, _)| io.clone() as Arc<dyn lk_agents_abi::voice::console::ConsolePort>),
            job_run: Some(Arc::new(JobRun { host: host.clone(), stamps: stamps.clone() })),
            ..Default::default()
        };
        configure(&mut args, &registry);
        let spans = Arc::new(SpanJournal { host: host.clone(), stamps: stamps.clone() });
        let tracer = lk_agents_telemetry::Tracer::new(spans, time.clock(), 1);
        let session_room = Arc::new(FixedRoom::new(Some(room.clone()), time.clone(), None));
        let api = Arc::new(
            VoiceSession::new(&scheduled(tasks.clone(), tracer), session_room, args, Some(options))
                .expect("the configured voice fixture is valid"),
        );
        registry.attach_session(api.clone());

        let steps: Arc<Mutex<Vec<(Observed, Step)>>> = Arc::default();
        let livelock: Arc<Mutex<Option<String>>> = Arc::default();
        let (runtime_tx, runtime_rx) = oneshot::channel();
        {
            let (steps, step_stamps, livelock) = (steps.clone(), stamps.clone(), livelock.clone());
            // A step that journals forever never returns to the run's loop: only the observer sees
            // it, and stops it by unwinding out of it.
            let mut instant = (tokio::time::Instant::now(), 0u32);
            let step = Box::new(move |step: &Step| {
                let now = tokio::time::Instant::now();
                instant = if now == instant.0 { (now, instant.1 + 1) } else { (now, 0) };
                let at = step_stamps.next();
                // the unwinding drops the session, which journals too
                if instant.1 >= NO_PROGRESS_STEPS && !std::thread::panicking() {
                    let detail = format!(
                        "{NO_PROGRESS_STEPS} journal steps at {} ms without virtual time moving, \
                         the last {step:?}",
                        at.at_ms
                    );
                    *livelock.lock().unwrap() = Some(detail.clone());
                    panic!("{detail}");
                }
                steps.lock().unwrap().push((at, step.clone()));
            });
            let (host, stamps, session) = (host.clone(), stamps.clone(), Arc::downgrade(&api));
            let host_event = Box::new(move |event: &VoiceHostEvent| {
                let seen = match event {
                    VoiceHostEvent::Session(event) => Host::Session(event.clone()),
                    VoiceHostEvent::Hook(call) => hook_of(call),
                    VoiceHostEvent::Room(event) => Host::Room(event.clone()),
                    VoiceHostEvent::SpeechRetired(_) => return,
                };
                let handle = match &seen {
                    Host::Session(SessionEvent::SpeechCreated { speech, .. }) => {
                        session.upgrade().and_then(|session| session.speech(*speech))
                    }
                    _ => None,
                };
                host.lock().unwrap().push((stamps.next(), seen, handle));
            });
            api.probe(Probe { step, host_event });
        }
        api.start_with(Box::new(super::executor::Handover::new(
            runtime_tx,
            time.clone(),
            tasks.clone(),
        )))
        .expect("a new session starts")
        .await
        .expect("the session started");
        let runtime = runtime_rx.await.expect("the harness takes the session's runtime");
        // The session started its host on the console's socket, which then carries the microphone.
        let console = console.map(|(_, cli)| cli);
        let console_mic = console.as_ref().map(|cli| (registry.new_mic(), cli.clone()));
        // The answering-machine detector, as `AMD.__aenter__` attaches it once the call is up:
        // its config as the host resolves it; it then awaits the callee in the room.
        if let Some(amd) = setup.amd {
            use lk_agents_abi::voice::amd::{AmdConfigKwargs, AmdFunctions, TranscriptSource};
            use lk_agents_voice::amd::machine::classifier::AmdRules;
            let llm = fakes::FakeLlm::new(registry.clone());
            let stt = amd.own_stt.then(|| {
                fakes::FakeStt::for_amd(registry.clone(), connect, setup.stt_speech) as Arc<Stt>
            });
            let activity = api.resolved_options().map(|o| o.endpointing.max_delay);
            let cfg = AmdConfigKwargs {
                max_endpointing_delay: Some(AmdRules::amd_resolve_max_endpointing_delay(
                    None, activity,
                )),
                source: Some(if amd.own_stt {
                    TranscriptSource::AmdStt
                } else {
                    TranscriptSource::SessionStt
                }),
                wait_until_finished: amd.wait_until_finished,
                interrupt_on_machine: amd.interrupt_on_machine,
                ivr_detection: amd.ivr_detection,
                ..AmdConfigKwargs::default()
            };
            lk_agents_abi::voice::session::VoiceSession::attach_amd(
                &*api, cfg, llm, None, stt, None,
            )
            .expect("attach the AMD");
        }
        let mut run = Run {
            wall_clock,
            api,
            room,
            closing: None,
            hung_hooks: BTreeSet::new(),
            probes: super::probe::Probes::new(setup.stress),
            host,
            session: Some(super::executor::Session::new(runtime)),
            queue: super::queue::Queue::new(schedule, policy),
            time,
            tasks,
            stamps,
            registry,
            store,
            records,
            controls: BTreeMap::new(),
            overrides: Vec::new(),
            user_turn: None,
            segments: BTreeMap::new(),
            steps,
            livelock,
            busiest_instant: 0,
            deadlock: None,
            retried_chats: Vec::new(),
            pending: BTreeMap::new(),
            task_awaits: BTreeMap::new(),
            dtmf_await: None,
            streams: BTreeMap::new(),
            handles: BTreeMap::new(),
            utterances: BTreeMap::new(),
            expressive_opened: Default::default(),
            mics: host_mic
                .into_iter()
                .map(|(_, frames, nth)| (nth, (Mic::Host(frames), 0)))
                .collect(),
            host_mic: false,
            joins: 0,
            stalled: Vec::new(),
            console,
            next_request: 0,
            background: None,
            avatar: None,
            avatar_sink,
            recorders: Vec::new(),
            refs,
            legs: providers,
            setup: setup.clone(),
            record: Recording::default(),
        };
        run.record.set_conn(setup.conn.unwrap_or(ConnSetup::DEFAULT), setup.chunked_tts);
        run.record.set_transcript(TranscriptSetup {
            synchronized: setup.sync_transcription,
            aligned: setup.tts_alignment != TtsAlignment::None || setup.chunked_tts,
            // A chunked voice's adapter stamps sentence by sentence and is not held to it (seed
            // 31412 came back with no stamp).
            stamps: setup.tts_alignment == TtsAlignment::Words && !setup.chunked_tts,
            adapted: setup.chunked_tts,
            late_reports: setup.avatar,
        });
        if let Some((nth, cli)) = console_mic {
            run.mics.insert(nth, (Mic::Console(cli), 0));
        }
        // `BackgroundAudioPlayer().start(room=, agent_session=)` with an ambient sound.
        if setup.background_audio {
            let player = super::background::Background {
                audio: BackgroundAudio(Arc::new(BackgroundAudioPlayer::new(
                    fakes::SAMPLE_RATE,
                    1,
                    2_400,
                    200,
                    run.time.clock(),
                    run.registry.world.clone(),
                ))),
            };
            let room = Arc::new(FixedRoom::new(Some(run.room.clone()), run.time.clone(), None));
            let ambient = lk_agents_abi::voice::background_audio::Sounds::Choice(vec![
                fakes::FakeSoundStream::sound(20),
            ]);
            let error = player
                .start(room, super::background::StartOptions { ambient, draw: fakes::HALF })
                .await;
            run.record.record_boundary(
                run.stamps.next(),
                crate::record::BoundaryOutcome {
                    operation: crate::record::BoundaryOperation::BackgroundStart,
                    error,
                },
            );
            run.background = Some(player);
        }
        if setup.avatar {
            let name = format!("avatar-{schedule}");
            let (fps, latency) = (setup.avatar_fps, setup.avatar_latency_ms);
            let worker = fakes::FakeAvatarWorker::start(
                run.registry.world.clone(),
                run.room.clone(),
                AVATAR,
                run.time.clock(),
                run.stamps.clone(),
                &name,
                schedule,
                fps,
                latency,
            )
            .await;
            run.avatar = Some(worker);
        }
        // The person joins the call the agent just answered; the callee AMD awaits may not have.
        if setup.amd.map_or(legs.is_some(), |amd| amd.answer != AmdAnswer::Missing) {
            run.join_caller();
        }
        // Faults start once the session runs, as a host's calls reach it only then.
        if let Some(seed) = setup.stress {
            run.registry.arm_hazards(seed);
        }
        run.collect();
        run
    }

    /// The person joins the room. With the room's legs they publish a microphone, which is then
    /// the session's (unless the host replaced it), and their app sends what it buffered before
    /// the agent was there, as the setup says. AMD's callee joins as the setup's answer says: a
    /// SIP call still ringing, and with their audio even when no leg of the session hears it.
    pub(super) fn join_caller(&mut self) {
        let sip = self.setup.amd.is_some_and(|amd| amd.answer == AmdAnswer::Sip);
        let kind = if sip { ParticipantKind::Sip } else { ParticipantKind::Standard };
        let caller = self.room.add_participant(CALLER, kind);
        if sip {
            caller.set_attribute(lk_agents_abi::voice::amd::SIP_CALL_STATUS_ATTR, "ringing");
        }
        let Some(legs) = self.setup.room_legs else {
            if self.setup.amd.is_some() {
                caller.publish_microphone("TR_callee");
            }
            return;
        };
        if self.host_mic {
            return;
        }
        self.joins += 1;
        let track = format!("TR_mic_{}", self.joins);
        let mic = caller.publish_microphone(track.as_str());
        if let Some(faults) = self.setup.failing_processors {
            let registry = self.registry.clone();
            mic.fail_processors(crate::fakes::room::FailingProcessors {
                denoiser: faults.denoiser,
                gain_control: faults.gain_control.unwrap_or(Faults::None),
                first_ref: (1 << 40) + (u64::from(self.joins) << 20),
                refs: self.refs.clone(),
                spans: Arc::new(move |processor, label| {
                    registry.record_processor_span(processor, label)
                }),
            });
        }
        if let Some(pre_connect) = legs.pre_connect {
            mic.set_audio_features(vec![
                lk_agents_abi::voice::rtc::AudioTrackFeature::PreconnectBuffer,
            ]);
            let mut attributes = std::collections::BTreeMap::from([("trackId".into(), track)]);
            if pre_connect != PreConnect::Malformed {
                attributes.insert("sampleRate".into(), SAMPLE_RATE.to_string());
                attributes.insert("channels".into(), "1".into());
            }
            let info = lk_agents_abi::voice::rtc::StreamInfo {
                name: None,
                id: format!("pre_connect_{}", self.joins),
                topic: PRE_CONNECT_AUDIO_BUFFER_STREAM.into(),
                mime_type: match pre_connect {
                    PreConnect::Mobile => "application/octet-stream",
                    _ => "audio/pcm",
                }
                .into(),
                total_length: None,
                attributes,
                timestamp: 0,
                attachments: Vec::new(),
            };
            // Half a second of what the person said before the agent joined: samples no case
            // frame carries, so nothing mistakes them for the microphone's.
            let buffered = vec![0u8; SAMPLE_RATE as usize];
            let sent = match pre_connect {
                PreConnect::Never => None,
                PreConnect::Stalled => {
                    Some(self.room.open_byte_stream(CALLER, info).map(|stream| {
                        let _ = stream.try_send(buffered[..buffered.len() / 2].to_vec());
                        self.stalled.push(stream);
                    }))
                }
                _ => Some(self.room.send_byte_stream(CALLER, info, [buffered])),
            };
            if let Some(sent) = sent {
                let error = sent.err().map(|e| e.to_string());
                self.record.record_boundary(
                    self.stamps.next(),
                    crate::record::BoundaryOutcome {
                        operation: crate::record::BoundaryOperation::PreConnect,
                        error,
                    },
                );
            }
        }
        let nth = self.registry.new_mic();
        self.mics.insert(nth, (Mic::Room { track: mic, burst: (0, 0), read: None }, 0));
        // `RoomOptions(video_input=True)`: their camera, which the case feeds like the host's.
        if self.setup.room_camera {
            let camera = caller.publish_track(
                format!("TR_cam_{}", self.joins).as_str(),
                lk_agents_abi::voice::rtc::TrackSource::Camera,
            );
            fakes::room_camera(&self.registry, camera);
        }
    }
}

/// The avatar worker the agent's voice streams to.
pub(super) const AVATAR: &str = "avatar";

/// The person on the call: who joins, leaves and speaks in the room.
pub(super) const CALLER: &str = "caller";

/// Someone else in the room while the person is: present, never linked.
pub(super) const GUEST: &str = "guest";

/// `on_event`: the host's sink, handed each event's wire form. What the run reads is the typed
/// event the probe saw first; a console's events are the session's own to forward.
struct WireSink;

impl SessionEvents for WireSink {
    fn event(
        &self,
        _wire: lk_agents_abi::voice::events::HostWire,
        _state: std::sync::Arc<dyn lk_agents_abi::voice::session_effects::DeliveredState>,
    ) {
    }

    fn history_items(
        &self,
        _items: Vec<lk_agents_abi::ChatItem>,
    ) -> Result<Vec<lk_agents_abi::HostRef>, lk_agents_abi::errors::HostError> {
        Ok(Vec::new())
    }
}

pub(super) fn turn_detection(mode: TurnMode) -> Option<TurnDetection> {
    match mode {
        TurnMode::Default => None,
        TurnMode::Stt => Some(TurnDetection::Stt),
        TurnMode::Manual => Some(TurnDetection::Manual),
    }
}

/// `AgentSession(**kwargs)` for a setup: the reference's defaults, and what the setup changes.
fn session_kwargs(setup: &Setup) -> SessionKwargs {
    let secs = |ms: u64| ms as f64 / 1000.0;
    let limit = setup.user_turn_max_words.is_some() || setup.user_turn_max_ms.is_some();
    SessionKwargs {
        turn_handling: Some(TurnHandlingKwargs {
            turn_detection: turn_detection(setup.turn)
                .map_or(lk_agents_abi::Maybe::NotGiven, |m| {
                    lk_agents_abi::Maybe::Given(TurnDetectionKwarg::Mode(m))
                }),
            endpointing: Some(EndpointingKwargs {
                mode: Some(if setup.dynamic_endpointing {
                    EndpointingMode::Dynamic
                } else {
                    EndpointingMode::Fixed
                }),
                ..EndpointingKwargs::default()
            }),
            interruption: setup.interruption.then(|| InterruptionKwargs {
                enabled: Some(true),
                mode: lk_agents_abi::Maybe::Given(Some(InterruptionMode::Adaptive)),
                ..InterruptionKwargs::default()
            }),
            preemptive_generation: setup.preemptive.then(|| PreemptiveKwargs {
                enabled: Some(true),
                preemptive_tts: Some(true),
                ..PreemptiveKwargs::default()
            }),
            user_turn_limit: limit.then(|| UserTurnLimitKwargs {
                max_words: Maybe::Given(setup.user_turn_max_words.map(i64::from)),
                max_duration: Maybe::Given(setup.user_turn_max_ms.map(secs)),
            }),
            push_to_talk: setup.push_to_talk.then_some(true),
        }),
        max_tool_steps: setup.max_tool_steps.map_or(3, i64::from),
        min_consecutive_speech_delay: secs(setup.speech_gap_ms.unwrap_or(0)),
        expressive: Default::default(),
        aec_warmup_duration: Maybe::NotGiven,
        ivr_detection: setup.ivr == Some(true),
        user_away_timeout: Some(15.0),
        transcription_timeout: setup.transcription_timeout_ms.map(secs),
        final_transcript_timeout: 2.0,
        session_close_transcript_timeout: 2.0,
    }
}

/// `AgentSession(conn_options=)` for a setup.
fn session_conn(setup: &Setup) -> SessionConnOptions {
    let secs = |ms: u64| ms as f64 / 1000.0;
    setup.conn.map_or_else(SessionConnOptions::default, |c| {
        let leg = |max_retry| lk_agents_abi::ApiConnectOptions {
            max_retry,
            retry_interval: secs(c.interval_ms),
            ..lk_agents_abi::ApiConnectOptions::default()
        };
        SessionConnOptions { stt: Some(leg(c.stt)), llm: Some(leg(c.llm)), tts: Some(leg(c.tts)) }
    })
}

pub(super) type Stt = dyn lk_agents_abi::Stt;
pub(super) type Llm = dyn lk_agents_abi::Llm;
pub(super) type Tts = dyn lk_agents_abi::Tts;
pub(super) type AudioIn = dyn lk_agents_abi::voice::io::AudioInput;
pub(super) type VadLeg = dyn lk_agents_abi::Vad;
pub(super) type EotDet = dyn lk_agents_abi::EotDetector;
pub(super) type VideoIn = dyn lk_agents_abi::voice::io::VideoInput;

/// The tools advertised to the model; each is run by the controlled tool runner.
pub(super) fn tool_specs(tools: &[String]) -> Vec<lk_agents_abi::ToolSpec> {
    tools.iter().map(|name| fakes::tools::tool_spec(name)).collect()
}

/// A new agent with the same fakes behind it, as `update_agent` and `enter_task` take it. Every
/// frame gets a fresh runner on the same registry, so a tool call after a handoff registers
/// exactly like one before it.
/// The session's providers as the host holds them.
#[derive(Clone)]
pub(super) struct Legs {
    pub(super) llm: Option<Arc<Llm>>,
    pub(super) tts: Option<Arc<Tts>>,
    pub(super) stt: Option<Arc<Stt>>,
    /// Whether an agent of the session so far has an `stt_node`.
    pub(super) stt_node: bool,
    /// The run's clock, which a node's own synthesis paces by.
    pub(super) clock: Arc<dyn lk_agents_abi::Clock>,
}

/// The node factories an agent installs: its `llm_node`, `tts_node` and `stt_node`, each over the
/// provider given beside it, and its `transcription_node`.
#[derive(Default)]
pub(super) struct AgentNodes {
    pub(super) llm: Option<Arc<dyn NodeFactory>>,
    pub(super) tts: Option<Arc<dyn NodeFactory>>,
    pub(super) stt: Option<Arc<dyn NodeFactory>>,
    pub(super) transcription: Option<Arc<dyn NodeFactory>>,
}

/// The nodes `agent` overrides: the opening agent's are the setup's, and every other agent flips
/// some of them by its name, so a handoff changes which agent's nodes must run.
pub(crate) fn overrides(setup: &Setup, agent: &str) -> Option<NodeSetup> {
    let on = setup.nodes?;
    if agent == OPENING_AGENT {
        return Some(on);
    }
    let bits = agent.bytes().fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
    let flip = |bit: u32| bits & (1 << bit) != 0;
    Some(NodeSetup {
        llm: on.llm ^ flip(0),
        tts: on.tts ^ flip(1),
        stt: on.stt ^ flip(2),
        transcription: on.transcription ^ flip(3),
        ..on
    })
}

pub(super) fn agent_nodes(
    setup: &Setup,
    registry: &Arc<Registry>,
    agent: &str,
    legs: &Legs,
) -> AgentNodes {
    let Some(on) = overrides(setup, agent) else {
        return AgentNodes::default();
    };
    let node = |wanted: bool| {
        wanted.then(|| {
            fakes::FakeNodes::new(
                registry.clone(),
                agent,
                legs.llm.clone(),
                legs.tts.clone(),
                legs.stt.clone(),
                legs.clock.clone(),
                on.llm_text,
            ) as Arc<dyn NodeFactory>
        })
    };
    AgentNodes {
        llm: node(on.llm && legs.llm.is_some()),
        tts: node(on.tts && legs.tts.is_some()),
        stt: node(on.stt && legs.stt.is_some()),
        transcription: node(on.transcription),
    }
}

/// A handoff's frame: the agent's tools and, when its agents override nodes, every leg a node
/// wraps given again with the node over it, as `_frame` does.
pub(super) fn frame(
    setup: &Setup,
    legs: &mut Legs,
    registry: &Arc<Registry>,
    agent: &str,
    instructions: &str,
    tools: &[String],
) -> UpdateAgentArgs {
    let mut args = plain_frame(registry, agent, instructions, tools);
    if setup.nodes.is_some() {
        let nodes = agent_nodes(setup, registry, agent, legs);
        args.llm_node = nodes.llm;
        args.tts_node = nodes.tts;
        args.stt_node = nodes.stt;
        args.transcription_node = nodes.transcription;
        // an STT given reopens its stream, which only a session with a node needs
        legs.stt_node |= args.stt_node.is_some();
        if legs.stt_node {
            args.stt = Maybe::Given(legs.stt.clone());
        }
        args.llm =
            if setup.realtime.is_none() { Maybe::Given(legs.llm.clone()) } else { Maybe::NotGiven };
        args.tts = Maybe::Given(legs.tts.clone());
    }
    args
}

fn plain_frame(
    registry: &Arc<Registry>,
    agent: &str,
    instructions: &str,
    tools: &[String],
) -> UpdateAgentArgs {
    UpdateAgentArgs {
        instructions: instructions.into(),
        dynamic_instructions: None,
        agent: agent.into(),
        agent_host: None,
        tools: Some(tool_specs(tools)),
        tools_host: None,
        voice_agent: fakes::frame(registry, agent, tools),
        chat_ctx: None,
        llm: Maybe::NotGiven,
        realtime: None,
        tts: Maybe::NotGiven,
        stt: Maybe::NotGiven,
        vad: Maybe::NotGiven,
        turn_handling: None,
        min_consecutive_speech_delay: None,
        expressive: Maybe::NotGiven,
        llm_node: None,
        tts_node: None,
        stt_node: None,
        transcription_node: None,
    }
}

/// The session's recogniser: one that takes keyterms when the setup's detection says so.
pub(super) fn session_stt(setup: &Setup, registry: &Arc<Registry>, connect: Duration) -> Arc<Stt> {
    if setup.keyterm_detection.is_some_and(|k| k.stt_takes_keyterms) {
        fakes::FakeStt::taking_keyterms(registry.clone(), connect, setup.stt_speech)
    } else {
        fakes::FakeStt::new(registry.clone(), connect, setup.stt_speech)
    }
}

/// History the host supplies: one item per role, all carrying the same words, because what is
/// being varied is the shape of the context and not its content.
pub(super) fn history(roles: &[Role], text: &str) -> Vec<ChatItem> {
    roles
        .iter()
        .enumerate()
        .map(|(n, role)| {
            let role = match role {
                Role::System => lk_agents_abi::Role::System,
                Role::User => lk_agents_abi::Role::User,
                Role::Assistant => lk_agents_abi::Role::Assistant,
            };
            ChatItem::Message(ChatMessage::text(
                format!("case_item_{n}"),
                role,
                text.to_string(),
                std::time::UNIX_EPOCH,
            ))
        })
        .collect()
}

/// An avatar's own measurements. The values say nothing; that the driver accepts and forwards
/// them is the whole of what `HostMetrics` exercises.
pub(super) fn avatar_metrics() -> lk_agents_abi::metrics::base::AvatarMetrics {
    lk_agents_abi::metrics::base::AvatarMetrics {
        timestamp: 0.0,
        playback_latency: 0.1,
        session_started_time: None,
        avatar_joined_time: None,
        metadata: None,
    }
}

/// One live option, changed alone. The knob picks the field and the payload supplies whichever
/// value that field takes, so a finding names the one option that mattered.
pub(super) fn patch(
    knob: Knob,
    mode: TurnMode,
    ms: Millis,
    on: bool,
    words: Count,
) -> AgentSessionOptions {
    let mut patch = AgentSessionOptions::default();
    let delay = Some(Duration::from_millis(ms.0));
    match knob {
        Knob::Detection => patch.turn.detection = lk_agents_abi::Maybe::Given(turn_detection(mode)),
        Knob::MinEndpointing => patch.turn.endpointing.min_delay = delay,
        Knob::MaxEndpointing => patch.turn.endpointing.max_delay = delay,
        Knob::Interruptions => patch.turn.interruption.enabled = Some(on),
        Knob::MinInterruptionWords => patch.turn.interruption.min_words = Some(words.0),
        Knob::UserAway => patch.timers.user_away = lk_agents_abi::Maybe::Given(delay),
        Knob::MaxToolSteps => patch.speech.max_tool_steps = Some(words.0),
        Knob::PushToTalk => patch.turn.push_to_talk = Some(on),
        Knob::UserTurnMaxWords => {
            patch.turn.user_turn_limit.max_words = lk_agents_abi::Maybe::Given(Some(words.0));
        }
    }
    patch
}

thread_local! {
    /// The case's scheduler, which the session's [`ProcessEnv`] lends while it is assembled.
    static SCHEDULER: std::cell::RefCell<Option<Arc<dyn Spawner>>> = const { std::cell::RefCell::new(None) };
}

/// A process environment whose spawner is `spawner` and whose spans go to `tracer`: a declared
/// constructor reads it at once.
fn scheduled(
    spawner: Arc<dyn Spawner>,
    tracer: lk_agents_telemetry::Tracer,
) -> lk_agents_runtime::net::env::ProcessEnv {
    SCHEDULER.with(|slot| *slot.borrow_mut() = Some(spawner));
    lk_agents_runtime::net::env::ProcessEnv {
        spawner: || {
            SCHEDULER.with(|slot| slot.borrow().clone()).ok_or_else(|| {
                lk_agents_runtime::net::env::ProcessError::NoRuntime("no case scheduler".into())
            })
        },
        tracer,
        ..lk_agents_runtime::net::env::ProcessEnv::current_runtime()
    }
}

/// The case's process environment on `clock`, as a host lends it to work it starts beside the
/// session (a remote tool's delegation): the session's scheduler, set once the session exists.
pub fn case_process(
    clock: Arc<dyn lk_agents_abi::Clock>,
) -> lk_agents_runtime::net::env::ProcessEnv {
    lk_agents_runtime::net::env::ProcessEnv {
        spawner: || {
            SCHEDULER.with(|slot| slot.borrow().clone()).ok_or_else(|| {
                lk_agents_runtime::net::env::ProcessError::NoRuntime("no case scheduler".into())
            })
        },
        tracer: lk_agents_telemetry::Tracer::disabled(clock.clone()),
        clock,
        ..lk_agents_runtime::net::env::ProcessEnv::current_runtime()
    }
}

/// The job the session is the primary session of: its end is journalled for the host.
struct JobRun {
    host: super::HostJournal,
    stamps: Stamps,
}

impl lk_agents_abi::worker::ipc_host::JobExecution for JobRun {
    fn session_closed(&self, reason: String) {
        self.host.lock().unwrap().push((self.stamps.next(), Host::JobEnded(reason), None));
    }
    fn add_framework_shutdown(
        &self,
        _: String,
        _: lk_agents_abi::worker::ipc_host::FrameworkShutdown,
    ) {
        unreachable!("the simulated session joins no job")
    }
}

/// The ended spans, on the host journal in the order they ended, for the span rules.
struct SpanJournal {
    host: super::HostJournal,
    stamps: Stamps,
}

impl lk_agents_abi::telemetry::record::RecordSink for SpanJournal {
    fn record(&self, record: lk_agents_abi::telemetry::record::Record) {
        if let lk_agents_abi::telemetry::record::Record::Span(_) = record {
            let ended = SessionEvent::Telemetry(Arc::new(vec![record]));
            self.host.lock().unwrap().push((self.stamps.next(), Host::Session(ended), None));
        }
    }
}
