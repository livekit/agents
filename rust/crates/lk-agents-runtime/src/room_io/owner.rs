use super::input::{ParticipantAudioInput, ParticipantVideoInput};
use super::output::{
    ParticipantAudioOutput,
    transcription::{ParticipantTranscriptionOutput, SegmentIds},
};
use super::pre_connect_audio::PreConnectAudioHandler;
use crate::telemetry;
use futures_util::FutureExt as _;
use lk_agents_abi::voice::events::AgentState;
use lk_agents_abi::voice::io::IoError;
use lk_agents_abi::voice::io::{AudioInput, AudioOutput, Result, TranscriptionOutput};
use lk_agents_abi::voice::room_io::{
    ParticipantInfo, ParticipantLinked, ParticipantUnlinked, RoomIoConfig, TextInput,
};
use lk_agents_abi::voice::room_owner::{self, RoomIo as _, RoomIoEvent};
use lk_agents_abi::voice::rtc::capabilities::RtcRoom;
use lk_agents_abi::voice::rtc::events::RoomEvent;
use lk_agents_abi::voice::rtc::{
    ConnectionState, DisconnectReason, ParticipantIdentity, ParticipantKind, ProcessorFailure,
    RemoteParticipant,
};
use lk_agents_abi::{
    ATTRIBUTE_AGENT_STATE, BoxFuture, Clock, Closed, HOST_TEARDOWN_TIMEOUT, Spawner, SpawnerExt,
    TOPIC_CHAT, Ts,
};
use lk_agents_net::signal;
use lk_agents_net::task::TaskSet;
use lk_agents_voice::room_io::{RoomIo as RoomIoState, RoomView};
use lk_agents_voice::room_io::{accepted_kinds, publishes_on_behalf_of, sip_call_direction};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::future::Future;
use std::ops::ControlFlow;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const ROOM_EVENT_CAPACITY: usize = 64;

pub struct RoomIo {
    room: Arc<dyn RtcRoom>,
    clock: Arc<dyn Clock>,
    spawner: Arc<dyn Spawner>,
    config: RoomIoConfig,

    audio_input: Option<Arc<ParticipantAudioInput>>,
    /// Here so it shares this object's room events and participant link with the audio leg.
    video_input: Option<Arc<ParticipantVideoInput>>,
    audio_output: Option<Arc<ParticipantAudioOutput>>,
    /// Non-delta: an STT sends successive full replacements.
    user_tr: Option<Arc<ParticipantTranscriptionOutput>>,
    /// Delta: an LLM sends tokens to accumulate.
    agent_tr: Option<Arc<ParticipantTranscriptionOutput>>,
    pre_connect: Option<Arc<PreConnectAudioHandler>>,

    /// One state owns decisions and wakes readers after each transition.
    state: Mutex<RoomIoState>,
    view: signal::Producer<RoomView>,
    /// The room connected; its producer is the events reader's, so a reader that ends first
    /// ends the wait.
    connected: signal::Cell<bool>,
    connect: Mutex<Option<signal::Producer<bool>>>,

    events_tx: mpsc::Sender<RoomIoEvent>,
    /// The session's room events, and apart from them the input processors' failing spans: a
    /// failing span waits for the session rather than drop, or take the slots other events need.
    events_rx: Mutex<Option<(mpsc::Receiver<RoomIoEvent>, mpsc::Receiver<ProcessorFailure>)>>,

    tasks: Arc<TaskSet>,
    /// The close, which waits `tasks` out; it holds this object until it ends.
    closing: std::sync::OnceLock<lk_agents_abi::OwnedTask>,
    /// The close waits for `starting` to drop to zero.
    execution: signal::Producer<Execution>,
    /// Cancelled while `execution` is modified, so no work begins once the room closes.
    stopped: CancellationToken,
    agent_state: signal::Producer<Option<AgentState>>,
    chat_registered: Mutex<bool>,
    /// The session's startup spans, under its `session_start`; ended with the first link.
    startup: Mutex<Option<Startup>>,
    /// The job the session runs for: once the room connects, its requests name the agent.
    job: std::sync::OnceLock<telemetry::JobKey>,
}

struct Startup {
    cx: telemetry::Cx,
    participant: Option<telemetry::ScopedSpan<telemetry::WaitForParticipant>>,
}

#[derive(Clone, Copy)]
struct Execution {
    starting: usize,
    cleanup: Closed,
}

impl RoomIo {
    pub fn new(
        room: Arc<dyn RtcRoom>,
        clock: Arc<dyn Clock>,
        spawner: Arc<dyn Spawner>,
        ids: Arc<SegmentIds>,
        config: RoomIoConfig,
        text_next_in_chain: Option<Arc<dyn TranscriptionOutput>>,
        pool: Option<lk_agents_media::pool::MediaPool>,
    ) -> Arc<Self> {
        let pre_connect = config.audio_input.as_ref().filter(|a| a.pre_connect_audio).map(|a| {
            PreConnectAudioHandler::new(
                room.clone(),
                spawner.clone(),
                clock.clone(),
                a.pre_connect_audio_timeout,
                (a.sample_rate, a.num_channels),
                pool.clone(),
            )
        });

        let (events_tx, events_rx) = mpsc::channel(ROOM_EVENT_CAPACITY);
        let (failures_tx, failures_rx) = lk_agents_net::outbox::outbox(ROOM_EVENT_CAPACITY);
        let audio_input = config.audio_input.as_ref().map(|a| {
            ParticipantAudioInput::new(
                room.clone(),
                spawner.clone(),
                clock.clone(),
                a.clone(),
                pre_connect.clone(),
                failures_tx,
            )
        });

        // Not `start()`ed: driven by `RoomIo::handle_event`.
        let video_input = config
            .video_input
            .then(|| ParticipantVideoInput::new(room.clone(), spawner.clone(), clock.clone()));

        let audio_output = config.audio_output.as_ref().map(|a| {
            ParticipantAudioOutput::new(room.clone(), clock.clone(), spawner.clone(), a.clone())
        });

        let (user_tr, agent_tr) = match &config.transcription_output {
            Some(t) => (
                Some(ParticipantTranscriptionOutput::new(
                    room.clone(),
                    spawner.clone(),
                    clock.clone(),
                    ids.clone(),
                    false,
                    false,
                    None,
                )),
                Some(ParticipantTranscriptionOutput::new(
                    room.clone(),
                    spawner.clone(),
                    clock.clone(),
                    ids,
                    true,
                    t.json_format,
                    text_next_in_chain,
                )),
            ),
            None => (None, None),
        };

        let state = RoomIoState::new(config.participant_identity.clone());
        let (connect, connected) = signal::signal(false);
        Arc::new(RoomIo {
            view: signal::signal(state.state()).0,
            state: Mutex::new(state),
            room,
            clock,
            spawner,
            config,
            audio_input,
            video_input,
            audio_output,
            user_tr,
            agent_tr,
            pre_connect,
            connected,
            connect: Mutex::new(Some(connect)),
            events_tx,
            events_rx: Mutex::new(Some((events_rx, failures_rx))),
            tasks: Arc::default(),
            closing: std::sync::OnceLock::new(),
            execution: signal::signal(Execution { starting: 0, cleanup: Closed::Clean }).0,
            stopped: CancellationToken::new(),
            agent_state: signal::signal(None).0,
            chat_registered: Mutex::new(false),
            startup: Mutex::new(None),
            job: std::sync::OnceLock::new(),
        })
    }

    /// The participant linked during startup: `wait_for_participant` ends with it, and the wait
    /// for its audio begins.
    fn linked_at_startup(&self, identity: &ParticipantIdentity, sid: &str, kind: ParticipantKind) {
        let (cx, span) = {
            let mut startup = self.startup.lock();
            let Some(Startup { cx, participant }) = startup.as_mut() else { return };
            let Some(span) = participant.take() else { return };
            (cx.clone(), span)
        };
        let info = ParticipantInfo {
            identity: identity.clone(),
            sid: sid.to_owned(),
            kind,
            sip: Default::default(),
        };
        telemetry::end(span, Some(telemetry::participant_attrs(&info)));
        if let Some(input) = &self.audio_input {
            let identity = telemetry::Content(identity.as_str().to_owned());
            input.wait_for_track(telemetry::start(
                &cx,
                telemetry::WaitForAudioTrack { participant_identity: identity },
            ));
        }
    }

    pub fn events(
        &self,
    ) -> Option<(mpsc::Receiver<RoomIoEvent>, mpsc::Receiver<ProcessorFailure>)> {
        self.events_rx.lock().take()
    }

    async fn read_events(
        self: Arc<Self>,
        mut events: lk_agents_abi::voice::rtc::Receiver<RoomEvent>,
        connected: Option<signal::Producer<bool>>,
    ) {
        let result = async {
            let Some(connected) = connected else { return Ok(()) };
            if self.room.connection_state()?.is_connected() {
                connected.set(true);
            }
            loop {
                let event = tokio::select! {
                    biased;
                    () = self.stopped.cancelled() => return Ok(()),
                    event = events.next() => event.map_err(IoError::from)?,
                };
                let Some(event) = event else {
                    return Err(IoError::Rtc("the room's events ended".into()));
                };
                tokio::select! {
                    biased;
                    () = self.stopped.cancelled() => return Ok(()),
                    result = self.handle_event(&event) => result?,
                }
                if matches!(
                    event,
                    RoomEvent::ConnectionStateChanged { state: ConnectionState::Connected }
                ) {
                    connected.set(true);
                    let last = self.agent_state.get();
                    if let Some(state) = last {
                        self.clone().on_agent_state_changed(state);
                    }
                }
            }
        }
        .await;
        let deadline = self.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
        self.record_cleanup(events.close(deadline).await);
        if let Err(error) = result {
            self.fail(error);
        }
    }

    fn fail(self: &Arc<Self>, error: IoError) {
        self.transition(|state| state.finish_start(Err(error)));
        self.record_cleanup(Closed::Failed);
        self.request_close();
    }

    async fn init(self: Arc<Self>) -> Result<()> {
        // The events reader ended first: it settled the start.
        if self.connected.wait_for(|set| *set).await.is_err() {
            return Ok(());
        }

        // Replay participants who joined before the handler was registered.
        for p in self.room.remote_participants()? {
            self.consider(p.identity(), p.sid(), p.kind(), &p.attributes()?).await?;
        }

        if !self.wait_for_link().await {
            return Ok(());
        }

        if let Some(agent_tr) = &self.agent_tr {
            // The agent transcribes *itself*, so its transcript hangs off its own track.
            agent_tr.set_participant(Some(self.room.local().identity()?)).await?;
        }
        let startup = self.startup.lock().take().map(|startup| startup.cx);
        let outcome = self.publish_audio_output(startup).await;
        self.transition(|state| state.finish_start(outcome));
        Ok(())
    }

    /// Whether a participant was linked before the room settled its readiness otherwise.
    async fn wait_for_link(&self) -> bool {
        let view = self.view.cell();
        let linked = view.wait_map(|state| {
            (state.linked.is_some() || state.ready.is_some()).then_some(state.linked.is_some())
        });
        linked.await.unwrap_or(false)
    }

    /// Publishes the agent's audio track, under startup's `publish_audio_output` span when the
    /// session traces its start.
    async fn publish_audio_output(&self, startup: Option<telemetry::Cx>) -> Result<()> {
        let Some(out) = &self.audio_output else { return Ok(()) };
        let span = startup.map(|cx| telemetry::start(&cx, telemetry::PublishAudioOutput));
        let outcome = out.start().await;
        let Some(span) = span else { return outcome };
        match &outcome {
            Ok(()) => {
                let track_id = out.published().map(|sid| sid.as_str().to_owned());
                let end =
                    telemetry::PublishAudioOutputEnd { track_id: track_id.unwrap_or_default() };
                telemetry::end(span, end);
            }
            Err(error) => telemetry::end(span, error),
        }
        outcome
    }

    async fn attach_participant(&self, identity: Option<ParticipantIdentity>) -> Result<()> {
        if let Some(input) = &self.audio_input {
            input.set_participant(identity.clone())?;
        }
        if let Some(video) = &self.video_input {
            video.set_participant(identity.clone())?;
        }
        if let Some(user_tr) = &self.user_tr {
            user_tr.set_participant(identity).await?;
        }
        Ok(())
    }

    async fn consider(
        &self,
        candidate: &ParticipantIdentity,
        sid: &str,
        kind: ParticipantKind,
        attrs: &BTreeMap<String, String>,
    ) -> Result<()> {
        let agent_identity = self.room.local().identity()?;
        if self.transition(|state| {
            state.consider(
                candidate,
                sid,
                kind,
                publishes_on_behalf_of(attrs),
                &agent_identity,
                accepted_kinds(&self.config),
            )
        }) {
            self.announce_participant(candidate, sid, kind, attrs)?;
            let participant = ParticipantLinked { identity: candidate.clone() };
            let sip = sip_call_direction(kind, attrs);
            self.emit(RoomIoEvent::ParticipantLinked { participant, sip })?;
            self.linked_at_startup(candidate, sid, kind);
            self.attach_participant(None).await?;
            self.attach_participant(Some(candidate.clone())).await?;
        }
        Ok(())
    }

    async fn handle_event(self: &Arc<Self>, event: &RoomEvent) -> Result<()> {
        if let Some(participant) = event_participant(event) {
            let listed = self.room.participant(participant.identity())?;
            let departure = matches!(event, RoomEvent::ParticipantDisconnected { .. });
            if !self.state.lock().current_event(
                participant.identity(),
                participant.sid(),
                listed.as_ref().map(|listed| listed.sid()),
                departure,
            ) {
                return Ok(());
            }
        }
        self.forward_to_inputs(event).await?;
        match event {
            RoomEvent::ConnectionStateChanged { state } => self.on_connection_state(*state),
            RoomEvent::ParticipantConnected { participant } => {
                let attrs = participant.attributes()?;
                let (identity, sid, kind) =
                    (participant.identity(), participant.sid(), participant.kind());
                self.consider(identity, sid, kind, &attrs).await
            }
            RoomEvent::ParticipantDisconnected { participant, reason } => {
                let (identity, sid) = (participant.identity(), participant.sid());
                self.on_participant_disconnected(identity, sid, *reason).await
            }
            RoomEvent::Close { reason } => self.on_room_closed(*reason).await,
            RoomEvent::TrackSubscribed { .. }
            | RoomEvent::TrackUnsubscribed { .. }
            | RoomEvent::TrackPublished { .. }
            | RoomEvent::TrackUnpublished { .. }
            | RoomEvent::LocalTrackPublished { .. }
            | RoomEvent::ParticipantActive { .. }
            | RoomEvent::ParticipantAttributesChanged { .. }
            | RoomEvent::SipDtmf { participant: None, .. } => Ok(()),
            RoomEvent::SipDtmf { participant: Some(who), digit } => self.on_key_press(who, digit),
        }
    }

    /// The inputs and transcribers see each event before the session does.
    async fn forward_to_inputs(self: &Arc<Self>, event: &RoomEvent) -> Result<()> {
        if let Some(input) = &self.audio_input {
            input.handle_event(event)?;
        }
        if let Some(video) = &self.video_input {
            video.handle_event(event)?;
        }
        if let Some(user_tr) = &self.user_tr {
            user_tr.handle_event(event).await?;
        }
        if let Some(agent_tr) = &self.agent_tr {
            agent_tr.handle_event(event).await?;
        }
        Ok(())
    }

    fn on_connection_state(&self, state: ConnectionState) -> Result<()> {
        self.emit(RoomIoEvent::ConnectionStateChanged(state))?;
        if state != ConnectionState::Connected {
            return Ok(());
        }
        // Connected or reconnected: the agent's own identity for the session's spans and for the
        // job's inference requests.
        let local = self.room.local();
        let participant = ParticipantInfo {
            identity: local.identity()?,
            sid: local.sid()?,
            kind: local.kind()?,
            sip: Default::default(),
        };
        if let Some(job) = self.job.get() {
            lk_agents_net::job_identity::agent_joined(job, participant.sid.clone());
        }
        self.emit(RoomIoEvent::ParticipantInfo { participant, local: true })
    }

    async fn on_room_closed(self: &Arc<Self>, reason: DisconnectReason) -> Result<()> {
        if let Some(identity) = self.linked_participant() {
            self.unset_participant().await?;
            self.emit(RoomIoEvent::ParticipantUnlinked(ParticipantUnlinked { identity, reason }))?;
        }
        self.request_close();
        Ok(())
    }

    fn on_key_press(&self, who: &ParticipantIdentity, digit: &str) -> Result<()> {
        if self.state.lock().accepts_key_press(who) {
            self.emit(RoomIoEvent::KeyPressed(digit.to_owned()))?;
        }
        Ok(())
    }

    /// A remote participant's identity, for the session's spans.
    fn announce_participant(
        &self,
        identity: &ParticipantIdentity,
        sid: &str,
        kind: ParticipantKind,
        attrs: &BTreeMap<String, String>,
    ) -> Result<()> {
        let sip = sip_attrs(kind, attrs);
        let participant =
            ParticipantInfo { identity: identity.clone(), sid: sid.to_owned(), kind, sip };
        self.emit(RoomIoEvent::ParticipantInfo { participant, local: false })
    }

    /// A participant linked through `set_participant`: its info, when it is in the room, and the
    /// end of startup's participant wait come before the link.
    fn announce_relinked(
        &self,
        identity: &ParticipantIdentity,
        participant: Option<&dyn RemoteParticipant>,
    ) -> Result<()> {
        let sip = if let Some(p) = participant {
            let attrs = p.attributes()?;
            self.announce_participant(identity, p.sid(), p.kind(), &attrs)?;
            self.linked_at_startup(identity, p.sid(), p.kind());
            sip_call_direction(p.kind(), &attrs)
        } else {
            None
        };
        let participant = ParticipantLinked { identity: identity.clone() };
        self.emit(RoomIoEvent::ParticipantLinked { participant, sip })
    }

    /// `set_participant`: links `identity`, or unlinks with `None`, and re-attaches the inputs.
    async fn link_participant(&self, identity: Option<ParticipantIdentity>) -> Result<()> {
        let participant = match &identity {
            Some(identity) => self.room.participant(identity)?,
            None => None,
        };
        let listed = participant.as_ref().map(|p| p.sid().to_owned());
        let Some(relink) =
            self.transition(|state| state.set_participant(identity.clone(), listed.as_deref()))
        else {
            return Ok(());
        };
        if relink.announce
            && let Some(identity) = &identity
        {
            self.announce_relinked(identity, participant.as_deref())?;
        }
        if relink.detach {
            self.attach_participant(None).await?;
        }
        match identity {
            Some(identity) => self.attach_participant(Some(identity)).await,
            None => Ok(()),
        }
    }

    /// Runs `init` unless the room stops first; a failed start fails the room.
    async fn run_startup(self: Arc<Self>) {
        let result = tokio::select! {
            biased;
            () = self.stopped.cancelled() => return,
            result = Arc::clone(&self).init() => result,
        };
        if let Err(error) = result {
            self.fail(error);
        }
    }

    async fn on_participant_disconnected(
        &self,
        identity: &ParticipantIdentity,
        sid: &str,
        reason: DisconnectReason,
    ) -> Result<()> {
        if !self.transition(|state| state.disconnect(identity, sid)) {
            return Ok(());
        }
        self.attach_participant(None).await?;
        // Whether the departure closes the session is `RoomLink`'s.
        self.emit(RoomIoEvent::ParticipantUnlinked(ParticipantUnlinked {
            identity: identity.clone(),
            reason,
        }))?;
        Ok(())
    }

    async fn write_agent_state(self: Arc<Self>) {
        let mut updates = self.agent_state.cell();
        loop {
            if self.stopped.is_cancelled() {
                return;
            }
            let pending = updates.get();
            let result = async {
                if let Some(state) = pending
                    && self.room.connection_state()?.is_connected()
                {
                    self.room
                        .local()
                        .set_attributes(
                            &telemetry::Cx::NONE,
                            BTreeMap::from([(
                                ATTRIBUTE_AGENT_STATE.to_owned(),
                                state.as_str().to_owned(),
                            )]),
                        )
                        .await?;
                }
                Result::Ok(())
            };
            tokio::select! {
                biased;
                () = self.stopped.cancelled() => return,
                changed = updates.changed() => { if changed.is_err() { return; } continue; },
                result = result => { if let Err(error) = result { self.fail(error); return; } },
            }
            tokio::select! {
                biased;
                () = self.stopped.cancelled() => return,
                changed = updates.changed() => { if changed.is_err() { return; } },
            }
        }
    }

    fn register_text_input(self: &Arc<Self>) {
        if !self.begin_work() {
            return;
        }
        let streams = crate::rtc::events::text_streams(self.room.as_ref(), TOPIC_CHAT);
        let Ok(streams) = streams else {
            self.finish_starting();
            return;
        };
        *self.chat_registered.lock() = true;
        let owner = self.clone();
        self.spawn_reserved("room chat listener", async move {
            owner.read_chat(streams).await;
        });
    }

    async fn read_chat(
        self: Arc<Self>,
        mut streams: lk_agents_abi::voice::rtc::Receiver<lk_agents_abi::voice::rtc::TextStream>,
    ) {
        let result = async {
            loop {
                let stream = tokio::select! {
                    biased;
                    () = self.stopped.cancelled() => return Ok(()),
                    stream = streams.next() => stream.map_err(IoError::from)?,
                };
                let Some(stream) = stream else {
                    return Ok(());
                };
                // Drop the state read guard before entering the SDK: host callbacks may reenter.
                let attachment = self.state.lock().attachment(&stream.sender);
                let attachment = match attachment {
                    Some(id) if self.room.participant(&stream.sender)?.is_some() => Some(id),
                    _ => None,
                };
                let Some(attachment) = attachment.filter(|_| self.begin_work()) else {
                    let deadline = self.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
                    self.record_cleanup(stream.close(deadline).await);
                    continue;
                };
                let owner = self.clone();
                self.spawn_reserved("room chat reader", async move {
                    owner.read_chat_message(attachment, stream).await;
                });
            }
        }
        .await;
        let deadline = self.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
        self.record_cleanup(streams.close(deadline).await);
        let registered = std::mem::take(&mut *self.chat_registered.lock());
        if registered && self.room.unregister_text_stream_handler(TOPIC_CHAT).is_err() {
            self.record_cleanup(Closed::Failed);
        }
        if let Err(error) = result {
            self.fail(error);
        }
    }

    async fn read_chat_message(
        self: Arc<Self>,
        attachment: u64,
        mut stream: lk_agents_abi::voice::rtc::TextStream,
    ) {
        let result = tokio::select! {
            biased;
            () = self.stopped.cancelled() => None,
            text = read_text(&mut stream.chunks) => Some(text),
        };
        let sender = stream.sender.clone();
        let info = stream.info.clone();
        let deadline = self.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
        let cleanup = stream.close(deadline).await;
        self.record_cleanup(cleanup);
        match result {
            Some(Ok(text)) if cleanup == Closed::Clean => {
                let accepts = self.state.lock().accepts(attachment, &sender);
                if accepts
                    && let Err(error) = self.emit(RoomIoEvent::TextInput(TextInput {
                        text,
                        participant: sender,
                        info,
                    }))
                {
                    self.fail(error);
                }
            }
            Some(Err(error)) => self.fail(error.into()),
            _ => {}
        }
    }

    fn reserve_event(&self) -> Result<mpsc::Permit<'_, RoomIoEvent>> {
        self.events_tx.try_reserve().map_err(|error| {
            IoError::Rtc(match error {
                mpsc::error::TrySendError::Full(_) => "room event capacity exceeded".into(),
                mpsc::error::TrySendError::Closed(_) => "room event consumer is closed".into(),
            })
        })
    }

    fn emit(&self, event: RoomIoEvent) -> Result<()> {
        self.reserve_event()?.send(event);
        Ok(())
    }

    fn begin_work(&self) -> bool {
        self.execution.modify(|state| {
            if self.stopped.is_cancelled() {
                return false;
            }
            state.starting += 1;
            true
        })
    }

    fn finish_starting(&self) {
        self.execution.modify(|state| state.starting -= 1);
    }

    fn spawn_reserved(&self, name: &str, work: impl Future<Output = ()> + Send + 'static) {
        self.tasks.spawn(self.spawner.as_ref(), name, work);
        self.finish_starting();
    }

    fn record_cleanup(&self, outcome: Closed) {
        self.execution.modify(|state| state.cleanup = state.cleanup.and(outcome));
    }

    fn transition<T>(&self, transition: impl FnOnce(&mut RoomIoState) -> T) -> T {
        let mut state = self.state.lock();
        let outcome = transition(&mut state);
        self.view.set(state.state());
        outcome
    }

    fn request_close(self: &Arc<Self>) {
        self.request_close_by(self.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT));
    }

    fn request_close_by(self: &Arc<Self>, deadline: Ts) {
        let closing = self.execution.modify(|_| {
            if self.stopped.is_cancelled() {
                return false;
            }
            self.stopped.cancel();
            self.transition(RoomIoState::begin_close)
        });
        if closing {
            let owner = self.clone();
            let close = self.spawner.spawn(async move {
                let outcome = owner.close(deadline).await;
                owner.transition(|state| state.finish_close(outcome));
            });
            let _ = self.closing.set(close);
        }
    }

    /// `closing`, given what is left of `deadline`.
    async fn within(&self, deadline: Ts, closing: impl Future<Output = Closed>) -> Closed {
        let remaining = deadline.saturating_duration_since(self.clock.now());
        lk_agents_abi::timeout(self.clock.as_ref(), remaining, closing)
            .await
            .unwrap_or(Closed::TimedOut)
    }

    async fn close(&self, deadline: Ts) -> Closed {
        let execution = self.execution.cell();
        let started = lk_agents_abi::timeout(
            self.clock.as_ref(),
            deadline.saturating_duration_since(self.clock.now()),
            execution.until(|state| state.starting == 0),
        )
        .await;
        let joined = self.tasks.wait_empty(self.clock.as_ref(), Some(deadline)).await;
        let (mut outcome, starting) = self.execution.with(|state| (state.cleanup, state.starting));
        if !joined || started.is_err() || starting != 0 {
            outcome = outcome.and(Closed::TimedOut);
        }
        if let Some(pc) = &self.pre_connect {
            outcome = outcome.and(self.within(deadline, pc.aclose()).await);
        }
        if let Some(input) = &self.audio_input {
            outcome = outcome.and(self.within(deadline, input.aclose()).await);
        }
        if let Some(video) = &self.video_input {
            // `aclose` makes a waiting `next_frame` return `None`.
            outcome = outcome.and(self.within(deadline, video.aclose()).await);
        }
        // Each owned performer keeps retiring after its waiter reaches the common deadline.
        for tr in [&self.user_tr, &self.agent_tr].into_iter().flatten() {
            let closed =
                async { if tr.aclose().await.is_ok() { Closed::Clean } else { Closed::Failed } };
            outcome = outcome.and(self.within(deadline, closed).await);
        }
        if let Some(out) = &self.audio_output {
            outcome = outcome.and(self.within(deadline, out.aclose()).await);
        }
        outcome
    }
}

impl room_owner::RoomIo for RoomIo {
    fn forward_events(
        self: Arc<Self>,
        listener: Arc<dyn Fn(RoomIoEvent) -> bool + Send + Sync>,
        rtc_listener: Arc<dyn Fn(RoomEvent) -> bool + Send + Sync>,
    ) {
        if !self.begin_work() {
            return;
        }
        let Some((events, failures)) = self.events() else {
            self.finish_starting();
            return;
        };
        let forwarder = SessionEventForwarder {
            rtc_events: self.room.events(),
            owner: self.clone(),
            events,
            failures,
            listener,
            rtc_listener,
        };
        self.spawn_reserved("room session events", forwarder.run());
    }

    fn audio_input(&self) -> Option<Arc<dyn AudioInput>> {
        self.audio_input.clone().map(|a| a as Arc<dyn AudioInput>)
    }

    /// The microphone leg itself, as the session hands it to the host.
    fn audio_input_leg(&self) -> Option<Arc<dyn room_owner::RoomAudioInputPort>> {
        self.audio_input.clone().map(|input| input as Arc<dyn room_owner::RoomAudioInputPort>)
    }

    fn video_input(&self) -> Option<Arc<dyn room_owner::RoomVideoInputPort>> {
        self.video_input.clone().map(|input| input as Arc<dyn room_owner::RoomVideoInputPort>)
    }

    /// The caller wraps it with a synchroniser if configured.
    fn audio_output(&self) -> Option<Arc<dyn AudioOutput>> {
        self.audio_output.clone().map(|a| a as Arc<dyn AudioOutput>)
    }

    fn transcription_output(&self) -> Option<Arc<dyn TranscriptionOutput>> {
        self.agent_tr.clone().map(|a| a as Arc<dyn TranscriptionOutput>)
    }

    fn wants_transcript_sync(&self, external_audio: bool) -> bool {
        lk_agents_voice::room_io::wants_transcript_sync(
            &self.config,
            self.audio_output.is_some() || external_audio,
        )
    }

    fn linked_participant(&self) -> Option<ParticipantIdentity> {
        self.state.lock().state().linked
    }

    fn start(self: Arc<Self>, startup: telemetry::Cx) {
        if !self.transition(RoomIoState::start) {
            return;
        }
        if let Some(job) = startup.job() {
            let _ = self.job.set(job.clone());
        }
        if let Some(input) = &self.audio_input {
            input.observe(startup.clone().continuing(None));
        }
        if let Some(span) = startup.span() {
            let cx = startup.under::<telemetry::SessionStart>(span);
            let participant_filter = if self.config.participant_identity.is_some() {
                telemetry::ParticipantFilter::Identity
            } else {
                telemetry::ParticipantFilter::Kind
            };
            let participant =
                telemetry::start(&cx, telemetry::WaitForParticipant { participant_filter });
            *self.startup.lock() = Some(Startup { cx, participant: Some(participant) });
        }
        if let Some(pc) = &self.pre_connect {
            pc.register();
        }
        if self.config.text_input {
            self.register_text_input();
        }
        if self.begin_work() {
            let events = self.room.events();
            let connected = self.connect.lock().take();
            self.spawn_reserved("room events", Arc::clone(&self).read_events(events, connected));
        }
        if self.begin_work() {
            self.spawn_reserved("room startup", Arc::clone(&self).run_startup());
        }
        if self.begin_work() {
            self.spawn_reserved(
                "room participant attributes",
                Arc::clone(&self).write_agent_state(),
            );
        }
    }

    /// Keep one ordered writer; a newer state cancels the pending older write.
    fn on_agent_state_changed(self: Arc<Self>, state: AgentState) {
        if !self.stopped.is_cancelled() {
            self.agent_state.set(Some(state));
        }
    }

    fn wait_for_ready<'a>(&'a self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let view = self.view.cell();
            let ready = view.wait_map(|view| view.ready.clone()).await;
            ready.unwrap_or_else(|_| Err(IoError::Rtc("room readiness publisher closed".into())))
        })
    }

    fn set_participant<'a>(
        &'a self,
        identity: Option<ParticipantIdentity>,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(self.link_participant(identity))
    }

    fn unset_participant<'a>(&'a self) -> BoxFuture<'a, Result<()>> {
        self.set_participant(None)
    }

    fn on_user_input_transcribed<'a>(
        &'a self,
        transcript: &'a str,
        is_final: bool,
        segment: &'a str,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let Some(user_tr) = &self.user_tr else { return Ok(()) };
            user_tr.name_segment(segment);
            user_tr.capture_text(&telemetry::Cx::NONE, transcript).await?;
            if is_final {
                user_tr.flush();
            }
            Ok(())
        })
    }

    fn on_user_input_corrected(&self, segment: &str, text: &str) {
        if let Some(user_tr) = &self.user_tr {
            user_tr.rewrite(segment, text);
        }
    }

    fn aclose(self: Arc<Self>) -> BoxFuture<'static, Closed> {
        let deadline = self.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
        self.aclose_by(deadline)
    }

    fn aclose_by(self: Arc<Self>, deadline: Ts) -> BoxFuture<'static, Closed> {
        self.request_close_by(deadline);
        Box::pin(async move {
            let view = self.view.cell();
            view.wait_map(|view| view.closed).await.unwrap_or(Closed::Failed)
        })
    }
}

/// Hands the room's events and the session's own to the session's listeners until the room
/// stops, a listener declines, or the room's events end.
struct SessionEventForwarder {
    owner: Arc<RoomIo>,
    events: mpsc::Receiver<RoomIoEvent>,
    failures: mpsc::Receiver<ProcessorFailure>,
    rtc_events: lk_agents_abi::voice::rtc::Receiver<RoomEvent>,
    listener: Arc<dyn Fn(RoomIoEvent) -> bool + Send + Sync>,
    rtc_listener: Arc<dyn Fn(RoomEvent) -> bool + Send + Sync>,
}

impl SessionEventForwarder {
    async fn run(mut self) {
        let owner = Arc::clone(&self.owner);
        loop {
            let flow = tokio::select! {
                biased;
                () = owner.stopped.cancelled() => {
                    self.deliver_pending();
                    break;
                }
                event = self.events.recv() => self.deliver(event),
                // Without an audio input nothing sends, and the arm is off.
                Some(failure) = self.failures.recv() => self.deliver_failure(failure),
                event = self.rtc_events.next() => self.deliver_room(event),
            };
            if flow.is_break() {
                break;
            }
        }
        let deadline = owner.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
        owner.record_cleanup(self.rtc_events.close(deadline).await);
    }

    /// What the room said before the stop still reaches the session: the room's `Close` stops
    /// this loop at the instant it is queued here.
    fn deliver_pending(&mut self) {
        while let Ok(event) = self.events.try_recv()
            && (self.listener)(event)
        {}
        while let Ok(failure) = self.failures.try_recv()
            && (self.listener)(RoomIoEvent::InputProcessorFailed(failure))
        {}
        while let Some(Ok(Some(event))) = self.rtc_events.next().now_or_never()
            && (self.rtc_listener)(event)
        {}
    }

    fn deliver(&self, event: Option<RoomIoEvent>) -> ControlFlow<()> {
        if event.is_none_or(|event| !(self.listener)(event)) {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    fn deliver_failure(&self, failure: ProcessorFailure) -> ControlFlow<()> {
        if (self.listener)(RoomIoEvent::InputProcessorFailed(failure)) {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    }

    /// A room event for the session; a failed room fails the owner.
    fn deliver_room(
        &self,
        event: std::result::Result<Option<RoomEvent>, lk_agents_abi::errors::ProviderError>,
    ) -> ControlFlow<()> {
        let event = match event {
            Ok(Some(event)) => event,
            Ok(None) => return ControlFlow::Break(()),
            Err(error) => {
                self.owner.fail(IoError::from(error));
                return ControlFlow::Break(());
            }
        };
        if (self.rtc_listener)(event) { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
    }
}

/// A chat message's whole text; ingress admission already bounds its bytes.
async fn read_text(
    chunks: &mut lk_agents_abi::voice::rtc::Receiver<String>,
) -> std::result::Result<String, lk_agents_abi::errors::ProviderError> {
    let mut text = String::new();
    while let Some(chunk) = chunks.next().await? {
        text.push_str(&chunk);
    }
    Ok(text)
}

/// The remote participant a room event is about, whose lifetime
/// the room state checks.
pub fn event_participant(event: &RoomEvent) -> Option<&Arc<dyn RemoteParticipant>> {
    match event {
        RoomEvent::TrackSubscribed { participant, .. }
        | RoomEvent::TrackUnsubscribed { participant, .. }
        | RoomEvent::TrackPublished { participant, .. }
        | RoomEvent::TrackUnpublished { participant, .. }
        | RoomEvent::ParticipantConnected { participant }
        | RoomEvent::ParticipantActive { participant }
        | RoomEvent::ParticipantAttributesChanged { participant }
        | RoomEvent::ParticipantDisconnected { participant, .. } => Some(participant),
        _ => None,
    }
}

fn sip_attrs(kind: ParticipantKind, attrs: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    if kind != ParticipantKind::Sip {
        return BTreeMap::new();
    }
    attrs
        .iter()
        .filter_map(|(key, value)| {
            key.strip_prefix("sip.").map(|name| (name.to_owned(), value.clone()))
        })
        .collect()
}

#[test]
fn only_sip_links_supply_telephony_fields() {
    let attrs = BTreeMap::from([
        ("sip.callID".into(), "call".into()),
        ("sip.phoneNumber".into(), "+123".into()),
        ("sip.header.foo".into(), "custom".into()),
        ("other".into(), "skip".into()),
    ]);
    assert!(sip_attrs(ParticipantKind::Standard, &attrs).is_empty());
    assert_eq!(
        sip_attrs(ParticipantKind::Sip, &attrs),
        BTreeMap::from([
            ("callID".into(), "call".into()),
            ("phoneNumber".into(), "+123".into()),
            ("header.foo".into(), "custom".into()),
        ])
    );
}
