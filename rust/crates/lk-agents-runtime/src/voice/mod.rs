pub mod amd;
mod audio;
pub mod background_audio;
pub mod console;
mod conversation;
pub mod default_nodes;
mod effects;
pub mod events;
pub use events::VoiceRuntimeEvent;
mod generation;
mod input;
mod io;
mod ivr;
mod keyterm_detection;
mod legs;
mod local_input;
pub mod nodes;
pub mod playback;
mod recorder;
pub mod remote_session;
pub mod resources;
pub mod session;
pub mod speech_handle;
pub mod store;
pub mod transcription;
pub mod workflows;

pub use legs::Executor;

use crate::telemetry;
use crate::voice::session::Tx;
use lk_agents_abi::resources::ResourceId;
use lk_agents_abi::voice::io::{AudioInput, InputFrame};
use lk_agents_net::task::{ScopedTask, ScopedTasks, TaskSet};
use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;
use lk_agents_voice::agent_session::{
    Now, Sent, SpeechCommand, VoiceCommandOrigin, VoiceDriver, VoiceEvent,
};
use lk_agents_voice::audio::ChannelEnd;
use lk_agents_voice::data_plane::{
    AudioInputRouter, AudioInputRouterCommand, AudioInputRouterEffect, Delivery,
};
use lk_agents_voice::trace::ChannelEndCause;
use session::{Calls, PeerHandle, QueueOwner, SessionCores, SessionShared};
use speech_handle::Requests;
use std::sync::Arc;

pub use lk_agents_voice::agent_session::lifecycle::SessionStartPlans;
pub use lk_agents_voice::agent_session::options::InterruptionGateRules;
pub use lk_agents_voice::amd::machine::classifier::AmdRules;
pub use lk_agents_voice::keyterm_detection::KeytermRules;
pub use lk_agents_voice::tool_executor::VoiceAgentFrame;
pub use lk_agents_voice::workflows::WorkflowRules;
pub use session::{SessionOptions, VoiceSession};

/// The microphone reader's handoff to the queue owner. A count, not a bound on audio: a full
/// handoff holds the reader back, so the loss falls to the input's own channel and its policy.
const READER_HANDOFF_FRAMES: usize = 50;
pub use speech_handle::SpeechHandle;

/// Steps a session's decision core (`VoiceDriver`) and data plane (`AudioInputRouter`) and
/// performs their effects. The DST runs this same loop over fake ports.
pub struct VoiceRuntime {
    publications: session::shared::Publications,
    driver: VoiceDriver,
    storage: Option<Arc<dyn lk_agents_abi::voice::store::VoiceStorage>>,
    session_sink: Option<Arc<dyn lk_agents_abi::text_session::SessionStateSink>>,
    delegation: Option<lk_agents_abi::delegation::DelegationOptions>,
    conversation_port: Arc<crate::session::CommandPort>,
    conversation: tokio::sync::mpsc::Receiver<crate::session::SessionCommand>,
    conversation_work: Option<conversation::Work>,
    local_inputs_checkpoint_pending: bool,
    presentations: std::collections::VecDeque<conversation::Presentation>,
    shared: Arc<SessionShared>,
    /// Where host events and taps go.
    peer: PeerHandle,
    forwarder: AudioInputRouter,
    /// One refused-audio warning per active stream, retired when that input ends.
    push_warned: std::collections::BTreeSet<ResourceId>,
    /// Each drained stream's abort, until it is aborted or its drain finished (cancelled then).
    drains: std::collections::BTreeMap<ResourceId, tokio_util::sync::CancellationToken>,
    recorder_observers: recorder::RecorderOutputs,

    /// Every source's events, in arrival order. Frames never come this way. A simulation swaps in
    /// the queue it delivers its chosen events on.
    pub queue: tokio::sync::mpsc::UnboundedReceiver<VoiceRuntimeEvent>,
    /// The microphone's frames, straight from its reader. A full queue holds the reader back, as
    /// the reference's forwarding loop awaits each frame, so the loss falls to the input's own
    /// channel and the session never grows without limit.
    pub frames: tokio::sync::mpsc::Receiver<InputFrame>,
    /// Where the data plane's reports and a reader's end join the queue.
    reports: Tx,
    frames_tx: tokio::sync::mpsc::Sender<InputFrame>,
    /// The microphone, its id and its reader.
    source: Option<(ResourceId, ScopedTask)>,
    /// Where each awaited call's answer goes, until the core answers it.
    calls: Calls,
    /// The writers of every live speech's cells: dropped with the loop, so no wait on a speech
    /// outlives it.
    speech_signals: crate::voice::speech_handle::SpeechProducers,
    /// The keyterm detection pass in flight, by request.
    keyterms: Option<(u64, ScopedTask)>,
    /// Each realtime speech's player, fed the socket's events (`Effect::RealtimePlayer`).
    realtime_players: std::collections::BTreeMap<
        lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId,
        tokio::sync::mpsc::Sender<lk_agents_abi::llm::realtime::Event>,
    >,
    /// The camera read now, its forwarder, and what a new forwarder is built from.
    video_parts: audio::VideoForwarding,
    video_forwarder: Option<ScopedTask>,
    video_in: Option<Arc<dyn lk_agents_abi::voice::io::VideoInput>>,
    /// Opened STT and VAD streams the core has neither activated nor discarded yet.
    pending_legs: std::collections::BTreeMap<ResourceId, legs::OpeningLeg>,
    /// Every realtime session the runtime holds, by id, until its close.
    realtime: std::collections::BTreeMap<ResourceId, legs::RealtimeConnection>,
    /// The turn and interruption detectors, addressed by the core's effects.
    eot: Option<Arc<dyn lk_agents_abi::EotDetector>>,
    /// The turn detector's predictions in flight, aborted at its close.
    predictions: ScopedTasks,
    interruption:
        Option<Arc<dyn lk_agents_voice::agent_session::machine::activity::false_interruption::InterruptionPort>>,
    /// The tasks each speech owns: its reply, the tool calls it made and its host callbacks.
    speeches: SpeechTasks,
    /// The host-event stream's end: dropped with the runtime, which ends the host's drain.
    _events_end: lk_agents_net::signal::Producer<()>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum HostCallbackId {
    InputRouting(String),
    OutputValidation(lk_agents_abi::agent::run::ValidationId),
    ToolRefusal(lk_agents_core::agent_run::CallId),
}

/// Which of the session's tasks each speech owns. Cancelling the speech (its interruption
/// watchdog) cancels them all; a tool call outlives its reply until then, while its host
/// callbacks end at its release, or one by one when the core cancels or receives one.
#[derive(Clone)]
pub(crate) struct SpeechTasks {
    tasks: Arc<TaskSet>,
    spawner: Arc<dyn lk_agents_abi::Spawner>,
    owned: Arc<parking_lot::Mutex<std::collections::BTreeMap<SpeechId, SpeechOwned>>>,
}

struct SpeechOwned {
    tasks: ScopedTasks,
    callbacks: std::collections::BTreeMap<HostCallbackId, ScopedTask>,
}

impl SpeechTasks {
    pub(crate) fn spawn(
        &self,
        speech: SpeechId,
        name: &str,
        work: impl std::future::Future<Output = ()> + Send + 'static,
    ) {
        let task = self.tasks.scoped(self.spawner.as_ref(), name, work);
        let mut owned = self.owned.lock();
        owned.retain(|_, owned| !owned.tasks.is_empty() || !owned.callbacks.is_empty());
        self.of(&mut owned, speech).tasks.push(task);
    }

    /// [`spawn`](Self::spawn), for work feeding the core: a panic reports `lost` as its input.
    pub(crate) fn spawn_feeding(
        &self,
        speech: SpeechId,
        name: &str,
        lost: impl FnOnce() + Send + 'static,
        work: impl std::future::Future<Output = ()> + Send + 'static,
    ) {
        let task = self.tasks.scoped_feeding(self.spawner.as_ref(), name, work, lost);
        let mut owned = self.owned.lock();
        owned.retain(|_, owned| !owned.tasks.is_empty() || !owned.callbacks.is_empty());
        self.of(&mut owned, speech).tasks.push(task);
    }

    /// Runs `work` as `speech`'s callback `id`, replacing (and cancelling) a previous one.
    fn callback(
        &self,
        speech: SpeechId,
        id: HostCallbackId,
        name: &str,
        work: impl std::future::Future<Output = ()> + Send + 'static,
    ) {
        let task = self.tasks.scoped(self.spawner.as_ref(), name, work);
        let replaced = self.of(&mut self.owned.lock(), speech).callbacks.insert(id, task);
        drop(replaced);
    }

    /// A speech-owned callback also reports death, so its core plan cannot wait forever.
    fn callback_feeding(
        &self,
        speech: SpeechId,
        id: HostCallbackId,
        name: &str,
        lost: impl FnOnce() + Send + 'static,
        work: impl std::future::Future<Output = ()> + Send + 'static,
    ) {
        let task = self.tasks.scoped_feeding(self.spawner.as_ref(), name, work, lost);
        let replaced = self.of(&mut self.owned.lock(), speech).callbacks.insert(id, task);
        drop(replaced);
    }

    /// Forgets `speech`'s callback `id`, cancelled unless it ended.
    fn end_callback(&self, speech: SpeechId, id: HostCallbackId) {
        let ended =
            self.owned.lock().get_mut(&speech).and_then(|owned| owned.callbacks.remove(&id));
        drop(ended);
    }

    /// Cancels `speech`'s callbacks, not its tool calls.
    fn release(&self, speech: SpeechId) {
        let callbacks =
            self.owned.lock().get_mut(&speech).map(|owned| std::mem::take(&mut owned.callbacks));
        drop(callbacks);
    }

    fn cancel(&self, speech: SpeechId) {
        let owned = self.owned.lock().remove(&speech);
        drop(owned);
    }

    fn of<'a>(
        &self,
        owned: &'a mut std::collections::BTreeMap<SpeechId, SpeechOwned>,
        speech: SpeechId,
    ) -> &'a mut SpeechOwned {
        owned.entry(speech).or_insert_with(|| SpeechOwned {
            tasks: ScopedTasks::new(Arc::clone(&self.tasks)),
            callbacks: Default::default(),
        })
    }
}

impl VoiceRuntime {
    /// Takes the cores over: the opening legs and the microphone are read and the start's
    /// effects performed.
    fn new(
        cores: SessionCores,
        opening: Vec<legs::OpeningLeg>,
        realtime: Option<legs::RealtimeConnection>,
    ) -> Self {
        let SessionCores {
            publications,
            driver,
            forwarder,
            queue: (reports, queue),
            source,
            eot,
            interruption,
            realtime_events,
            room_events: (room, room_io),
            job_run,
            video: video_in,
            shared,
            peer,
            storage,
            session_sink,
            delegation,
            conversation_port,
            conversation,
            events_end,
        } = cores;
        let video_parts =
            audio::VideoForwarding { closing: shared.closing.clone(), queue: reports.clone() };
        let (frames_tx, frames) = tokio::sync::mpsc::channel(READER_HANDOFF_FRAMES);
        let speeches = SpeechTasks {
            tasks: Arc::clone(&shared.tasks),
            spawner: Arc::clone(&shared.spawner),
            owned: Arc::default(),
        };
        let predictions = ScopedTasks::new(Arc::clone(&shared.tasks));
        let mut runtime = VoiceRuntime {
            publications,
            driver,
            storage,
            session_sink,
            delegation,
            conversation_port,
            conversation,
            conversation_work: None,
            local_inputs_checkpoint_pending: false,
            presentations: Default::default(),
            shared,
            peer,
            forwarder,
            push_warned: Default::default(),
            drains: Default::default(),
            recorder_observers: Default::default(),
            queue,
            frames,
            reports,
            frames_tx,
            source: None,
            pending_legs: Default::default(),
            realtime: Default::default(),
            calls: Calls::default(),
            speech_signals: Default::default(),
            keyterms: None,
            realtime_players: Default::default(),
            video_parts,
            video_forwarder: None,
            video_in,
            eot,
            predictions,
            interruption,
            speeches,
            _events_end: events_end,
        };
        if let Some((id, session)) = realtime_events {
            let connection = realtime.unwrap_or_else(|| {
                legs::RealtimeConnection::new(session.clone(), &runtime.shared.background())
            });
            runtime.realtime.insert(id, connection);
            runtime.pump_realtime(id, session);
        }
        let ivr_detection = runtime.shared.view.with(|v| v.config.effective().turn.ivr_detection());
        ivr::start(runtime.peer.clone(), ivr_detection, &runtime.shared.tasks);
        if let Some(room_io) = room_io {
            let io_queue = runtime.reports.clone();
            let rtc_queue = runtime.reports.clone();
            room_io.forward_events(
                Arc::new(move |event| {
                    if let (
                        Some(run),
                        lk_agents_abi::voice::room_owner::RoomIoEvent::ParticipantLinked {
                            sip,
                            ..
                        },
                    ) = (&job_run, &event)
                    {
                        run.participant_linked(*sip);
                    }
                    io_queue.send(event).is_ok()
                }),
                Arc::new(move |event| rtc_queue.send(event).is_ok()),
            );
        }
        if let Some(rx) = room {
            runtime.forward(rx);
        }
        runtime.start_legs(opening);
        // The camera, one task per source, replaced whole by `SetVideoInput`.
        runtime.video_forwarder = runtime.video_in.clone().map(|input| {
            runtime.scoped("video forwarder", runtime.video_parts.clone().pump(input))
        });
        // The session's first microphone is the host's attached one: nothing to tell it.
        if let Some(source) = source {
            runtime.read(source);
        }
        let effects = runtime.driver.take_outbox();
        runtime.perform_voice(effects);
        runtime
    }

    /// The session's loop: [`serve`](Self::serve) until the decision core stops, then
    /// [`close`](Self::close).
    pub async fn run(&mut self) {
        self.serve().await;
        let late = self.close().await;
        if !late.is_empty() {
            log::error!(target: lk_agents_abi::LOG_TARGET, tasks = late.join(", ").as_str();
                "voice session tasks missed the cleanup deadline and were cancelled");
        }
    }

    /// Every event in arrival order, every frame as it comes, and a wake when
    /// [`VoiceDriver::wake_at`] comes, a due wake before any same-instant event; until the decision
    /// core stops.
    pub async fn serve(&mut self) {
        let time = self.shared.time.clone();
        self.open(time.read());
        while !self.driver.stopped() {
            if self.conversation_work.is_none()
                && std::mem::take(&mut self.local_inputs_checkpoint_pending)
            {
                let (done, _receipt) = lk_agents_net::signal::once();
                self.conversation_command(crate::session::SessionCommand::Flush { done });
                continue;
            }
            let wake_at = self.driver.wake_at();
            if wake_at.is_some_and(|at| at <= time.now()) {
                self.handle(VoiceRuntimeEvent::Wake, time.read());
                continue;
            }
            tokio::select! {
                biased;
                () = time.wait_until_opt(wake_at) => self.handle(VoiceRuntimeEvent::Wake, time.read()),
                next = self.queue.recv() => match next {
                    Some(event) => self.handle(event, time.read()),
                    None => break,
                },
                Some(frame) = self.frames.recv() => self.on_frame(frame, time.read()),
                result = conversation::checkpointed(&self.conversation_work) => {
                    self.conversation_advanced(result, time.read());
                },
                () = conversation::handed(&self.presentations), if self.conversation_work.is_none() => {
                    self.present_handed();
                },
                Some(command) = self.conversation.recv(), if self.conversation_work.is_none() => {
                    self.conversation_command(command);
                },
            }
        }
    }

    /// The decision core stopped: the queue closes, what it still held is finished, and the
    /// session's tasks, which end at `Closing`, are drained. Returns the names of those still
    /// running at the cleanup bound, which are cancelled.
    pub async fn close(&mut self) -> Vec<String> {
        self.present_pending().await;
        self.close_conversation();
        let mut undelivered = self.close_queue();
        // `try_recv` may miss a sender between reserving admission and publishing its value.
        // Once closed, recv reaches None only after those accepted sends have settled.
        while let Some(event) = self.queue.recv().await {
            self.retire_queued_event(event, &mut undelivered);
        }
        self.finish(undelivered);
        let _ = self.shared.report.set(self.driver.report(self.shared.time.wall()));
        let time = self.shared.time.clone();
        let deadline = time.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
        let late = self.shared.tasks.drain(time.clock().as_ref(), deadline).await;
        self.conversation_work.take();
        self.shared.resources.clear();
        late
    }

    fn open(&mut self, now: Now) {
        let effects = self.driver.open(now);
        self.perform_voice(effects);
    }

    /// One event: an input or a wake to the decision core, a command to the data plane.
    fn handle(&mut self, event: VoiceRuntimeEvent, now: Now) {
        match event {
            VoiceRuntimeEvent::Input(mut input) => {
                if let VoiceEvent::InputRouted { speech, request_id, .. } = &input {
                    self.speeches
                        .end_callback(*speech, HostCallbackId::InputRouting(request_id.clone()));
                }
                if let VoiceEvent::Gen(lk_agents_voice::generation::GenEvent::OutputValidated {
                    speech,
                    validation,
                    ..
                }) = &input
                {
                    self.speeches
                        .end_callback(*speech, HostCallbackId::OutputValidation(*validation));
                }
                if let VoiceEvent::Gen(
                    lk_agents_voice::generation::GenEvent::ToolHandlingTemplateRendered {
                        rendering:
                            lk_agents_voice::tool_executor::Rendering::Refusal { speech, call },
                        ..
                    },
                ) = &input
                {
                    self.speeches.end_callback(*speech, HostCallbackId::ToolRefusal(*call));
                }
                if let lk_agents_voice::agent_session::VoiceEvent::Stt(_, provider) = &mut input {
                    *provider = self
                        .driver
                        .stt()
                        .and_then(|stt| self.shared.resources.stt(stt))
                        .map(|stt| stt.id());
                }
                if let lk_agents_voice::agent_session::VoiceEvent::Eot(_, _, thresholds) =
                    &mut input
                {
                    *thresholds = self.eot.as_ref().map(|detector| detector.thresholds());
                }
                self.step(Some(input), now);
            }
            VoiceRuntimeEvent::Awaited(input, call) => {
                self.register_call(call);
                self.handle(VoiceRuntimeEvent::Input(input), now)
            }
            VoiceRuntimeEvent::Wake => self.step(None, now),
            VoiceRuntimeEvent::LegOpened(opened) => {
                let input = self.prepare_leg(opened);
                self.step(Some(input), now);
            }
            VoiceRuntimeEvent::RealtimeOpened(opened) => {
                let input = self.adopt_realtime(opened);
                self.step(Some(input), now);
            }
            VoiceRuntimeEvent::AudioInputRouting(command) => self.command(command),
            VoiceRuntimeEvent::HostRequests => self.step_host_requests(now),
            VoiceRuntimeEvent::Report(reply) => {
                let _ = reply.send(self.driver.report(self.shared.time.wall()));
            }
        }
    }

    /// One step of the decision core (`None`: a wake), after every request the host made of its
    /// speeches before it: a request is ordered at its call, so whatever ends a speech, an
    /// `interrupt()` asked while the host still read it running lands first. The list stays
    /// locked until the step's views are published: a later request reads the speech's end.
    fn step(&mut self, input: Option<VoiceEvent>, now: Now) {
        let requests = self.shared.speeches.requests(self.reports.clone());
        let held = self.step_host_requests_from(&requests, now);
        let effects = self.driver.handle(input, now);
        let operations = self.publish_views(effects);
        drop(held);
        self.operate(operations);
    }

    fn step_host_requests(&mut self, now: Now) {
        let requests = self.shared.speeches.requests(self.reports.clone());
        drop(self.step_host_requests_from(&requests, now));
    }

    /// Steps the host's requests until none is left; returns the emptied list, still locked.
    fn step_host_requests_from<'a>(
        &mut self,
        requests: &'a Requests,
        now: Now,
    ) -> parking_lot::MutexGuard<'a, Vec<SpeechCommand>> {
        loop {
            let mut held = requests.lock();
            if held.is_empty() {
                return held;
            }
            let asked = std::mem::take(&mut *held);
            drop(held);
            for command in asked {
                let input = VoiceEvent::Host(Sent {
                    origin: VoiceCommandOrigin::Host,
                    command: command.into(),
                });
                let effects = self.driver.handle(Some(input), now);
                self.perform_voice(effects);
            }
        }
    }

    fn on_frame(&mut self, InputFrame { frame, head }: InputFrame, now: Now) {
        // The session recorder hears every frame the forwarder does, muted ones excepted.
        if self.forwarder.input_enabled()
            && let Some(tap) = self.shared.recorder_tap()
        {
            if head {
                tap.recorder.on_input_head(tap.now(), &frame);
            } else {
                tap.recorder.on_input_frame(tap.now(), &frame);
            }
        }
        let effects = self.forwarder.on_frame(frame, head, now.at);
        self.perform(effects);
    }

    /// Stop admission before retiring queued resources. Both normal close and Drop use this
    /// path: late stream results and installed sinks retain their cleanup owners until settled.
    fn close_queue(&mut self) -> Vec<VoiceEvent> {
        self.queue.close();
        self.peer.watch.close();
        let requests = self.shared.speeches.requests(self.reports.clone());
        let mut inputs: Vec<VoiceEvent> = std::mem::take(&mut *requests.lock())
            .into_iter()
            .map(|command| {
                VoiceEvent::Host(Sent { origin: VoiceCommandOrigin::Host, command: command.into() })
            })
            .collect();
        while let Ok(event) = self.queue.try_recv() {
            self.retire_queued_event(event, &mut inputs);
        }
        inputs
    }

    fn retire_queued_event(&mut self, event: VoiceRuntimeEvent, inputs: &mut Vec<VoiceEvent>) {
        match event {
            VoiceRuntimeEvent::Input(input) => inputs.push(input),
            // Its reply is kept, so the core's refusal reaches it.
            VoiceRuntimeEvent::Awaited(input, call) => {
                self.register_call(call);
                inputs.push(input);
            }
            VoiceRuntimeEvent::LegOpened(opened) => inputs.push(self.prepare_leg(opened)),
            VoiceRuntimeEvent::RealtimeOpened(opened) => inputs.push(self.adopt_realtime(opened)),
            // A microphone attached too late to be read is let go, not left in the table.
            VoiceRuntimeEvent::AudioInputRouting(AudioInputRouterCommand::SetSource(Some(
                source,
            ))) => {
                self.shared.resources.release(source);
            }
            VoiceRuntimeEvent::AudioInputRouting(command) => {
                for effect in self.forwarder.handle(command) {
                    match effect {
                        AudioInputRouterEffect::ReportToSession(input) => inputs.push(*input),
                        effect => self.perform(vec![effect]),
                    }
                }
            }
            VoiceRuntimeEvent::Report(reply) => {
                let _ = reply.send(self.driver.report(self.shared.time.wall()));
            }
            VoiceRuntimeEvent::Wake | VoiceRuntimeEvent::HostRequests => {}
        }
    }

    /// Kept until the core answers it; a speech call's writers join the loop's table.
    fn register_call(&mut self, mut call: session::calls::Call) {
        if let session::calls::ReplyTo::Speech(reply) = &mut call.reply_to
            && let Some((id, signals)) = reply.take_signals()
        {
            self.speech_signals.adopt(id, signals);
        }
        self.calls.register(call);
    }

    /// The decision core refuses what the loop never delivered and settles its own waiters once.
    fn finish(&mut self, inputs: Vec<VoiceEvent>) {
        let effects = self.driver.finish(inputs);
        self.perform_voice(effects);
        self.calls.clear();
        self.release();
        drop(std::mem::take(&mut self.pending_legs));
    }

    /// The session is over: every sink the data plane still feeds has its input ended, and the
    /// microphone is let go (its reader ends on the close).
    fn release(&mut self) {
        let effects = self.forwarder.close();
        self.perform(effects);
        self.set_source(None);
        self.set_video_input(None);
    }

    fn command(&mut self, command: AudioInputRouterCommand) {
        match command {
            AudioInputRouterCommand::SetSource(input) => self.set_source(input),
            // The host object is told too.
            AudioInputRouterCommand::SetInputEnabled(enabled) => {
                let resources = &self.shared.resources;
                if let Some(input) =
                    self.source.as_ref().and_then(|(id, _)| resources.audio_input(*id))
                {
                    if enabled { input.on_attached() } else { input.on_detached() }
                }
            }
            AudioInputRouterCommand::Install { .. }
            | AudioInputRouterCommand::Remove(_)
            | AudioInputRouterCommand::SetGateDiscard(_)
            | AudioInputRouterCommand::FlushSttWithSilence { .. }
            | AudioInputRouterCommand::SetPushToTalk(_)
            | AudioInputRouterCommand::StartTurn
            | AudioInputRouterCommand::EndTurn
            | AudioInputRouterCommand::CancelTurn
            | AudioInputRouterCommand::Abort(_)
            | AudioInputRouterCommand::EndTail
            | AudioInputRouterCommand::ReportCensus => {}
        }
        let effects = self.forwarder.handle(command);
        self.perform(effects);
    }

    /// The old reader is aborted first: two sources on one forwarder look like the user talking
    /// over themselves. The old source is detached, the new one attached if input is enabled
    /// (`AgentInput.audio`'s setter).
    fn set_source(&mut self, input: Option<ResourceId>) {
        let resources = self.shared.resources.clone();
        if let Some((old, reader)) = self.source.take() {
            drop(reader);
            if let Some(old) = resources.audio_input(old) {
                old.on_detached();
            }
            resources.release(old);
        }
        let Some(source) = input else { return };
        if self.forwarder.input_enabled()
            && let Some(input) = resources.audio_input(source)
        {
            input.on_attached();
        }
        self.read(source);
    }

    fn set_video_input(&mut self, input: Option<ResourceId>) {
        self.video_forwarder = None;
        if let Some(old) = self.video_in.take() {
            old.on_detached();
        }
        self.video_in = input.and_then(|id| self.shared.resources.video_input(id));
        if let Some(input) = &self.video_in {
            input.on_attached();
            let pump = self.video_parts.clone().pump(Arc::clone(input));
            self.video_forwarder = Some(self.scoped("video forwarder", pump));
        }
    }

    /// Runs `work` as one of the executor's tasks.
    #[track_caller]
    fn spawn(&self, name: &str, work: impl std::future::Future<Output = ()> + Send + 'static) {
        self.shared.tasks.spawn(self.shared.spawner.as_ref(), name, work)
    }

    /// [`spawn`](Self::spawn), with a handle that cancels the task when dropped.
    #[track_caller]
    fn scoped(
        &self,
        name: &str,
        work: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> ScopedTask {
        self.shared.tasks.scoped(self.shared.spawner.as_ref(), name, work)
    }

    fn read(&mut self, source: ResourceId) {
        let Some(input) = self.shared.resources.audio_input(source) else { return };
        let reader = read_audio(
            input,
            self.frames_tx.clone(),
            self.shared.closing.clone(),
            self.reports.clone(),
        );
        self.source = Some((source, self.scoped("audio reader", reader)));
    }

    fn perform(&mut self, effects: Vec<AudioInputRouterEffect>) {
        let resources = &self.shared.resources;
        for effect in effects {
            match effect {
                AudioInputRouterEffect::PushFrame { sink, frame, delivery } => {
                    if let Some(stream) = resources.audio_sink(sink)
                        && let Err(error) = match delivery {
                            Delivery::Live => stream.push(frame),
                            Delivery::Head => stream.head(frame),
                            Delivery::Filler => stream.filler(frame),
                        }
                        && self.push_warned.insert(sink)
                    {
                        log::warn!(
                            target: lk_agents_abi::LOG_TARGET,
                            "audio stream {sink:?} refused input: {error}; suppressing repeats"
                        );
                    }
                }
                AudioInputRouterEffect::AbortInput(sink) => {
                    self.push_warned.remove(&sink);
                    // A running drain closes the stream, then releases the sink.
                    match self.drains.remove(&sink) {
                        Some(abort) if !abort.is_cancelled() => abort.cancel(),
                        _ => resources.release(sink),
                    }
                }
                AudioInputRouterEffect::EndInput(sink) => {
                    self.push_warned.remove(&sink);
                    if let Some(stream) = resources.audio_sink(sink) {
                        stream.end_input();
                    }
                    resources.release(sink);
                }
                AudioInputRouterEffect::ReportToSession(input) => {
                    let _ = self.reports.send(*input);
                }
            }
        }
    }
}

impl QueueOwner for VoiceRuntime {
    fn open(&mut self, now: Now) {
        VoiceRuntime::open(self, now);
    }

    fn run(mut self: Box<Self>) -> Option<lk_agents_abi::BoxFuture<'static, ()>> {
        Some(Box::pin(async move { VoiceRuntime::run(&mut self).await }))
    }
}

/// A runtime dropped before its close (an aborted loop, a panic) still ends every task that
/// selects on `closing`, and exports the spans its session still had open. The queue owner
/// publishes the terminal value before dropping its sender. It still releases everything both
/// cores hold, as its finish would have.
impl Drop for VoiceRuntime {
    fn drop(&mut self) {
        self.publications.closing.token().cancel();
        drop(self.close_queue());
        self.release();
        self.pending_legs.clear();
        self.driver.release_all_providers();
        // The spans end here only when the session never closed; either way they go out below.
        self.driver.abandon_spans();
        let effects = self.driver.take_outbox();
        self.perform_voice(effects);
        self.calls.clear();
        // Local admission guards keep borrowed objects alive until their own scopes end.
        self.shared.resources.clear();
    }
}

/// The microphone's reader: every frame to the queue owner, until the track ends or the session
/// closes. The input is the host's, not a `HostStream`: nothing to close, so no `Closed`.
async fn read_audio(
    input: Arc<dyn AudioInput>,
    frames: tokio::sync::mpsc::Sender<InputFrame>,
    closing: tokio_util::sync::CancellationToken,
    queue: Tx,
) {
    // `biased` so an arrived frame is handed over first.
    let cause = loop {
        let frame = tokio::select! {
            biased;
            frame = input.next_input(&telemetry::Cx::NONE) => match frame {
                Ok(Some(frame)) => frame,
                Ok(None) => break ChannelEndCause::SourceEnded,
                Err(e) => {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, error = e.to_string().as_str(); "audio input failed");
                    break ChannelEndCause::Error;
                }
            },
            () = closing.cancelled() => break ChannelEndCause::Closing,
        };
        // A queue owner that is gone is a session that has returned: nothing to report to.
        tokio::select! {
            biased;
            sent = frames.send(frame) => if sent.is_err() { return },
            () = closing.cancelled() => break ChannelEndCause::Closing,
        }
    };
    let leg = lk_agents_voice::trace::Leg::AudioIn;
    let end = ChannelEnd { leg, cause, sink: None, closed: None, error: None };
    let _ = queue.send(end);
}

#[cfg(test)]
#[path = "voice_tests.rs"]
mod tests;
