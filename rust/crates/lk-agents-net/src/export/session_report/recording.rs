use std::time::Duration;

use futures_util::{StreamExt as _, stream};
use livekit_protocol::MetricsRecordingHeader;
use lk_agents_abi::Clock;
use lk_agents_abi::errors::{ApiError, ErrorKind};
use lk_agents_abi::telemetry::record::JobKey;
use lk_agents_abi::telemetry::report::RecordingHeader;
use lk_agents_core::request::{Policy, Request, Step};
use lk_agents_core::telemetry::report::RecordingUpload;
use prost::Message;

use super::ReportAdmission;
use crate::export::otlp::CloudEndpoint;
use crate::export::otlp::cloud::PostError;

// Cloud ingest reads the `header` part first, each part with its own `Content-Length`, and text
// parts uncompressed.

const CHUNK_BYTES: usize = 64 * 1024;
/// Four attempts, bounded together by the caller's limit; a `RetryInfo` delay overrides the
/// jittered backoff.
const ATTEMPTS: Policy = Policy {
    connect_timeout: None,
    write_timeout: None,
    read_timeout: None,
    total_timeout: None,
    max_retry: 3,
    retry_interval: Duration::from_secs(2),
};

/// Uploads `recording` to `cloud`, retrying refusals that carry a `RetryInfo` and transport
/// failures; the last failure when it gives up. A missing audio file uploads the rest.
pub(crate) async fn upload(
    cloud: &CloudEndpoint,
    job: &JobKey,
    recording: &RecordingUpload,
    profile: Option<&[u8]>,
    clock: &dyn Clock,
) -> Result<(), PostError> {
    let _permit = ReportAdmission::process().upload().await;
    let mut steps = Vec::new();
    let mut attempts = Request::start(ATTEMPTS, clock.now(), &mut steps);
    let mut failure = PostError::Setup("no upload attempt was made".into());
    loop {
        let mut launched = None;
        for step in steps.drain(..) {
            match step {
                Step::Launch(attempt) => launched = Some(attempt),
                Step::GiveUp(_) => return Err(failure),
                Step::Retry(backoff) => {
                    let error = backoff.error().clone();
                    let _ = backoff.announce("recording upload", &error);
                }
                _ => {}
            }
        }
        let Some(attempt) = launched else {
            let Some(at) = attempts.wake_at(None) else { return Err(failure) };
            clock.wait_until(at).await;
            attempts.wake(clock.now(), None, &mut steps);
            continue;
        };
        let body = Multipart::new(recording, profile).await;
        let result = cloud
            .post(job, "recordings/v0", |request| {
                request
                    .header(reqwest::header::CONTENT_TYPE, body.content_type())
                    .header(reqwest::header::CONTENT_LENGTH, body.len)
                    .body(body.into_body())
            })
            .await;
        let error = match result {
            Ok(()) => return Ok(()),
            Err(PostError::Refused { status, body }) => {
                let message = format!("recording upload failed with HTTP {status}");
                let retry_after = retry_delay(&body).map(Duration::from_millis);
                let mut error = ApiError::from_http(&message, status.into(), None);
                if retry_after.is_some() && !error.retryable {
                    // the server named when to come back: a rate limit, whatever the status
                    error = error.with_kind(ErrorKind::RateLimit);
                }
                failure = PostError::Refused { status, body };
                ApiError {
                    said: lk_agents_abi::errors::ProviderSaid::boxed(None, retry_after),
                    ..error
                }
            }
            Err(PostError::Transport(err)) => {
                let message = format!("recording upload transport failed: {err}");
                let retryable = err.is_connect() || err.is_timeout() || err.is_body();
                failure = PostError::Transport(err);
                let error = ApiError::connection(Some(message));
                if retryable { error } else { error.with_kind(ErrorKind::InvalidRequest) }
            }
            Err(error) => return Err(error),
        };
        attempts.failed_error(attempt, error, clock.now(), &mut steps);
        attempts.closed(attempt, clock.now(), &mut steps);
    }
}

/// The multipart body: every part framed with its own headers, the audio file streamed between
/// its framing.
pub(super) struct Multipart {
    boundary: String,
    head: Vec<u8>,
    audio: Option<(std::fs::File, u64)>,
    tail: Vec<u8>,
    pub(super) len: u64,
}

impl Multipart {
    /// `profile`: the job's gzipped pprof profile (`profile.pb.gz`), when there is one.
    pub(super) async fn new(recording: &RecordingUpload, profile: Option<&[u8]>) -> Self {
        let boundary = format!("lk-recording-{:032x}", rand::random::<u128>());
        let mut head = Vec::new();
        let header = encode_header(&recording.header);
        part(&mut head, &boundary, "header", "header.binpb", "application/protobuf", &header);
        if let Some(history) = &recording.chat_history {
            let (name, file) = ("chat_history", "chat_history.json");
            part(&mut head, &boundary, name, file, "application/json", history.as_bytes());
        }
        if let Some(profile) = profile {
            let kind = "application/octet-stream";
            part(&mut head, &boundary, "profile", "profile.pb.gz", kind, profile);
        }
        let audio = match &recording.audio_path {
            Some(path) => open(path).await.filter(|(_, len)| *len > 0),
            None => None,
        };
        let mut tail = Vec::new();
        if let Some((_, len)) = &audio {
            part_head(&mut head, &boundary, "audio", "recording.ogg", "audio/ogg", *len);
            tail.extend_from_slice(b"\r\n");
        }
        tail.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        let audio_len = audio.as_ref().map_or(0, |(_, len)| *len);
        let len = head.len() as u64 + audio_len + tail.len() as u64;
        Multipart { boundary, head, audio, tail, len }
    }

    pub(super) fn content_type(&self) -> String {
        format!("multipart/form-data; boundary={}", self.boundary)
    }

    fn into_body(self) -> reqwest::Body {
        let Multipart { head, audio, tail, .. } = self;
        let Some((file, _)) = audio else {
            return reqwest::Body::from([head, tail].concat());
        };
        let io = crate::blocking_io::blocking_io();
        let chunks = stream::try_unfold(file, move |mut file| {
            let io = io.clone();
            async move {
                let (file, bytes) = io
                    .try_run((), move || {
                        let mut bytes = vec![0; CHUNK_BYTES];
                        let read = std::io::Read::read(&mut file, &mut bytes)?;
                        bytes.truncate(read);
                        Ok::<_, std::io::Error>((file, bytes))
                    })
                    .await?;
                Ok::<_, std::io::Error>(
                    (!bytes.is_empty()).then(|| (bytes::Bytes::from(bytes), file)),
                )
            }
        });
        let body = stream::once(async move { Ok(bytes::Bytes::from(head)) })
            .chain(chunks)
            .chain(stream::once(async move { Ok(bytes::Bytes::from(tail)) }));
        reqwest::Body::wrap_stream(body)
    }
}

fn part_head(out: &mut Vec<u8>, boundary: &str, name: &str, file: &str, kind: &str, len: u64) {
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{file}\"\r\nContent-Type: {kind}\r\nContent-Length: {len}\r\n\r\n"
        )
        .as_bytes(),
    );
}

fn part(out: &mut Vec<u8>, boundary: &str, name: &str, file: &str, kind: &str, bytes: &[u8]) {
    part_head(out, boundary, name, file, kind, bytes.len() as u64);
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\r\n");
}

/// The audio file and its length; a file that cannot be read uploads without its part.
async fn open(path: &str) -> Option<(std::fs::File, u64)> {
    let owned = path.to_owned();
    let opened = crate::blocking_io::blocking_io()
        .try_run((), move || {
            let file = std::fs::File::open(owned)?;
            let len = file.metadata()?.len();
            Ok::<_, std::io::Error>((file, len))
        })
        .await;
    opened
        .inspect_err(|error| {
            log::warn!(
                target: lk_agents_abi::LOG_TARGET,
                (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "failed to read the audio recording, uploading without it"
            );
        })
        .ok()
}

/// `MetricsRecordingHeader`'s fields for an A2A session, which the pinned `livekit-protocol` lacks.
// TODO(AGT-4337): set them on `MetricsRecordingHeader` once the pin has them.
#[derive(Clone, PartialEq, Message)]
pub(super) struct TextRunHeader {
    #[prost(string, tag = "12")]
    pub thread_id: String,
    #[prost(string, tag = "13")]
    pub channel: String,
    #[prost(string, tag = "14")]
    pub run_id: String,
}

/// The most of a channel an upload names: the caller chooses it.
const CHANNEL_BYTES: usize = 256;

pub(super) fn encode_header(h: &RecordingHeader) -> Vec<u8> {
    let millis = h.start_time_millis;
    let mut header = MetricsRecordingHeader {
        room_id: h.room_id.clone(),
        job_id: h.job_id.clone(),
        duration: h.duration_millis,
        simulated: h.simulated,
        redaction_enabled: h.redaction_enabled,
        session_summary: h.session_summary.clone(),
        start_time: Some(pbjson_types::Timestamp {
            seconds: millis.div_euclid(1_000),
            nanos: (millis.rem_euclid(1_000) * 1_000_000) as i32,
        }),
        ..Default::default()
    }
    .encode_to_vec();
    if let Some(run) = &h.text_run {
        let channel = &run.channel[..run.channel.floor_char_boundary(CHANNEL_BYTES)];
        let run = TextRunHeader {
            thread_id: run.thread_id.clone(),
            channel: channel.to_owned(),
            run_id: run.run_id.clone(),
        };
        // Concatenated protobuf messages decode as one.
        header.extend(run.encode_to_vec());
    }
    header
}

/// A `google.rpc.Status` body's `RetryInfo` delay, in milliseconds.
pub(super) fn retry_delay(body: &[u8]) -> Option<u64> {
    let status = tonic_types::pb::Status::decode(body).ok()?;
    for detail in status.details {
        if detail.type_url == "type.googleapis.com/google.rpc.RetryInfo" {
            let retry = tonic_types::pb::RetryInfo::decode(detail.value.as_slice()).ok()?;
            let delay = retry.retry_delay?;
            if delay.seconds < 0 || !(0..1_000_000_000).contains(&delay.nanos) {
                return None;
            }
            return Some(
                (delay.seconds as u64)
                    .saturating_mul(1_000)
                    .saturating_add(delay.nanos as u64 / 1_000_000),
            );
        }
    }
    None
}
