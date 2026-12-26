use crate::telemetry::decl::SpanValue;

/// A `livekit.agent.Job`, crossing as the SDK's message.
#[crate::host(codec(
    extract,
    emit,
    host = "livekit.protocol.agent.Job",
    py = "py_values::proto_job"
))]
pub type Job = livekit_protocol::Job;

/// The process's one job as the worker hands it over: what it runs, and the span it continues.
#[derive(Debug, Clone, PartialEq)]
#[crate::host(record(module = "worker_ipc", emit, extract))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StartJob {
    pub info: RunningJobInfo,
    #[host(default = None)]
    pub traceparent: Option<String>,
}

/// The job a session runs for (on the job's room, or the console's), as the session's owner
/// sequences its start: the primary claim, the recording, the shutdown (on the job's run), and
/// the room connected beside the opening, before the remote session host starts on it. An avatar
/// started for the job closes on its shutdown and removes its participant with the job's API
/// credentials.
#[crate::host(proxy(host = "livekit.agents.job.JobContext", owns))]
pub trait SessionJob: Send + Sync {
    /// `JobContext.connect()`: the room connected, once however many callers; its `room_connect`
    /// opens under `trace` (the session's `session_start`).
    #[host(await, name = "connect")]
    fn connect(
        &self,
        cx: &crate::telemetry::Cx,
    ) -> crate::BoxFuture<'_, Result<(), crate::errors::HostError>>;
    /// Whether the job records its primary session by default.
    #[host(call, getter = "job.enable_recording")]
    fn enable_recording(&self) -> Result<bool, crate::errors::HostError>;
    /// `session` started for the job: whether it is the job's primary session, the first one
    /// claimed, which the job reports and whose close ends the job.
    #[host(call, name = "_core_claim_primary")]
    fn claim_primary(&self, session: crate::HostRef) -> Result<bool, crate::errors::HostError>;
    /// The directory the job's session files are written to.
    #[host(call, getter = "_tempdir.name")]
    fn recording_dir(&self) -> Result<String, crate::errors::HostError>;
    /// `JobContext.init_recording(options)`: the first call sets what the job records.
    #[host(call, name = "init_recording")]
    fn init_recording(
        &self,
        options: std::collections::BTreeMap<String, bool>,
    ) -> Result<(), crate::errors::HostError>;
    /// The job's native run, where a session's and an avatar's closes register on its shutdown.
    #[host(read_once, getter = "_run")]
    fn run(&self) -> std::sync::Arc<dyn crate::worker::ipc_host::JobExecution>;
    /// The server's settings by variable name: `LIVEKIT_URL`, `LIVEKIT_API_KEY` and
    /// `LIVEKIT_API_SECRET` are what the job's API calls authenticate with.
    #[host(call, getter = "_server_env")]
    fn server_env(
        &self,
    ) -> Result<std::collections::BTreeMap<String, String>, crate::errors::HostError>;
    /// The job's id. In token mode, the job's API calls use this job's tokens.
    #[host(call, getter = "job.id")]
    fn job_id(&self) -> Result<String, crate::errors::HostError>;
}

// Public data contracts. Python behavior remains in its adapters.

/// The participant an accepted job joins as. Application attributes keep their own keys, merged
/// over `lk.agent.name`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[crate::host(record(
    module = "job_records",
    path = "livekit.agents.job",
    name = "JobAcceptArguments",
    dataclass,
    extract,
    emit
))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AcceptArguments {
    pub name: String,
    pub identity: String,
    pub metadata: String,
    #[host(default_factory = "dict")]
    pub attributes: std::collections::BTreeMap<String, String>,
}

/// What a launched job is handed.
#[derive(Debug, Clone, PartialEq)]
#[crate::host(record(
    module = "job_records",
    path = "livekit.agents.job",
    dataclass,
    extract,
    emit
))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunningJobInfo {
    pub accept_arguments: AcceptArguments,
    #[cfg_attr(feature = "serde", serde(with = "proto_bytes"))]
    pub job: Job,
    pub url: String,
    pub token: String,
    pub worker_id: String,
    pub fake_job: bool,
    /// The worker received the availability request; absent for a job no dispatch offered.
    #[host(default = None)]
    pub received_at: Option<f64>,
    /// The request handler accepted the job.
    #[host(default = None)]
    pub accepted_at: Option<f64>,
    /// The server's assignment (room token) arrived.
    #[host(default = None)]
    pub assigned_at: Option<f64>,
    /// A process was acquired from the pool and handed the job.
    #[host(default = 0.0)]
    pub launched_at: f64,
}

/// The job's protobuf bytes, as the SDK serializes the message.
pub fn encode_job(job: &Job) -> Vec<u8> {
    prost::Message::encode_to_vec(job)
}

pub fn decode_job(bytes: &[u8]) -> Result<Job, prost::DecodeError> {
    <Job as prost::Message>::decode(bytes)
}

/// The thread a call's dispatch names: the job's `thread_id`; empty names none.
pub fn job_thread(job: &Job) -> Option<&str> {
    Some(job.thread_id.as_str()).filter(|id| !id.is_empty())
}

/// The channel a job's dispatch names, by its name in telemetry (`phone` for `TSC_PHONE`); none
/// when the dispatch names none or one this build does not know.
pub fn dispatch_channel(job: &Job) -> Option<String> {
    use livekit_protocol::ThreadSessionChannel as Channel;
    let channel = Channel::try_from(job.thread_session_channel).ok()?;
    let name = channel.as_str_name().strip_prefix("TSC_")?;
    (channel != Channel::TscUnspecified).then(|| name.to_ascii_lowercase())
}

/// The channel of a job's telemetry, decided once as the job starts: the dispatch's, else `voice`.
pub fn job_channel(job: &Job) -> String {
    dispatch_channel(job)
        .unwrap_or_else(|| crate::telemetry::spans::common::VOICE_CHANNEL.to_owned())
}

/// The protocol's channel of a telemetry channel name, for the job update the server reads;
/// unspecified for a name it has none for (`delegation`, a custom one).
pub fn session_channel(name: Option<&str>) -> livekit_protocol::ThreadSessionChannel {
    name.and_then(|name| {
        let name = format!("TSC_{}", name.to_ascii_uppercase());
        livekit_protocol::ThreadSessionChannel::from_str_name(&name)
    })
    .unwrap_or_default()
}

/// The thread a job resolved and the channel its conversation runs on, as its telemetry names
/// them. The dispatch may name another thread, or none.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResolvedThread {
    pub thread_id: String,
    pub channel: Option<String>,
}

/// The job as its protobuf bytes on the job process channel.
#[cfg(feature = "serde")]
mod proto_bytes {
    use serde::{Deserialize as _, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(job: &super::Job, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(&super::encode_job(job))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<super::Job, D::Error> {
        let bytes = <Vec<u8>>::deserialize(d)?;
        super::decode_job(&bytes).map_err(serde::de::Error::custom)
    }
}

#[crate::host(record(
    module = "job_records",
    path = "livekit.agents",
    enum,
    enum_base = "StrEnum",
    extract,
    emit
))]
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobExecutorType {
    #[host(rename = "process")]
    Process,
    #[host(rename = "thread")]
    Thread,
}

#[crate::host(record(
    module = "job_records",
    path = "livekit.agents.job",
    enum,
    enum_base = "StrEnum"
))]
pub enum AutoSubscribe {
    #[host(rename = "subscribe_all")]
    SubscribeAll,
    #[host(rename = "subscribe_none")]
    SubscribeNone,
    #[host(rename = "audio_only")]
    AudioOnly,
    #[host(rename = "video_only")]
    VideoOnly,
}

/// What ended a job. The application's own end wins over the session close it causes.
#[derive(SpanValue, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownCause {
    /// `JobContext.shutdown()`.
    Application,
    /// The simulator disconnected.
    SimulationCompleted,
    /// The job's primary session closed.
    SessionClosed,
    /// The room disconnected.
    RoomDisconnected,
    /// The entrypoint raised.
    EntrypointCrashed,
    /// The worker shut the job's process down.
    ProcessShutdown,
}

/// The simulation run a simulated job belongs to, from its `lk.simulator.dispatch` attribute.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Simulation {
    pub run_id: Option<String>,
    pub job_id: Option<String>,
}

#[cfg(test)]
mod channel_tests {
    use super::*;
    use livekit_protocol::ThreadSessionChannel as Channel;

    // Catches: a dispatch's channel reported under another name, an unspecified or unknown one
    // reported as anything but a call's `voice`.
    #[test]
    fn a_jobs_channel_is_its_dispatchs_by_name_else_voice() {
        let channel_of = |number: i32| {
            let job = Job { thread_session_channel: number, ..Default::default() };
            (dispatch_channel(&job), job_channel(&job))
        };
        for (channel, name) in [
            (Channel::TscVoice, "voice"),
            (Channel::TscChat, "chat"),
            (Channel::TscPhone, "phone"),
            (Channel::TscSms, "sms"),
            (Channel::TscEmail, "email"),
            (Channel::TscA2a, "a2a"),
        ] {
            assert_eq!(channel_of(channel as i32), (Some(name.to_owned()), name.to_owned()));
        }
        assert_eq!(channel_of(Channel::TscUnspecified as i32), (None, "voice".to_owned()));
        assert_eq!(channel_of(9_999), (None, "voice".to_owned()), "a number this build lacks");
    }

    // Catches: a telemetry channel sent to the server under another enum value, or a name the
    // protocol has no value for sent as anything but unspecified.
    #[test]
    fn a_channel_name_maps_to_the_protocols_value_else_unspecified() {
        for (name, channel) in [
            ("voice", Channel::TscVoice),
            ("chat", Channel::TscChat),
            ("phone", Channel::TscPhone),
            ("sms", Channel::TscSms),
            ("email", Channel::TscEmail),
            ("a2a", Channel::TscA2a),
            ("delegation", Channel::TscUnspecified),
            ("whatsapp", Channel::TscUnspecified),
            ("unspecified", Channel::TscUnspecified),
        ] {
            assert_eq!(session_channel(Some(name)), channel, "{name}");
        }
        assert_eq!(session_channel(None), Channel::TscUnspecified);
    }
}
