use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::tokenize::language::LanguageCode;
use lk_agents_abi::{
    AlignedTranscript, ApiConnectOptions, AudioFrame, BoxFuture, Closed, SpeechData, SpeechEvent,
    SpeechEventType, StreamInput, StreamOutput, Stt, SttCapabilities, SttSink, SttSource, Ts,
};
use parking_lot::Mutex;
use tokio::sync::mpsc;

use crate::fallback::ChainPolicy;
use crate::fallback::stt::FallbackStt;
use crate::testkit::fallback::{NO_DEADLINE, PolicyProvider, boom, parts, policy, until, within};

struct FakeStt {
    label: String,
    conn: ApiConnectOptions,
    fails: bool,
    calls: Arc<Mutex<Vec<(String, ApiConnectOptions)>>>,
}

impl Stt for FakeStt {
    fn label(&self) -> String {
        self.label.clone()
    }
    /// The view the chain binds: the same provider, recording the options it was built for.
    fn with_conn_options(&self, conn: &ApiConnectOptions) -> Option<Arc<dyn Stt>> {
        Some(Arc::new(FakeStt {
            label: self.label.clone(),
            conn: *conn,
            fails: self.fails,
            calls: Arc::clone(&self.calls),
        }))
    }
    fn capabilities(&self) -> SttCapabilities {
        SttCapabilities { streaming: true, reports_usage: true, ..Default::default() }
    }
    fn recognize(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _buffer: &[AudioFrame],
        _language: Option<&LanguageCode>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<SpeechEvent, ProviderError>> {
        Box::pin(async move {
            self.calls.lock().push((self.label.clone(), self.conn));
            if self.fails {
                return Err(boom("stt down"));
            }
            Ok(SpeechEvent::new(SpeechEventType::FinalTranscript))
        })
    }
    fn stream(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _language: Option<&LanguageCode>,
        _start_time_offset: Option<f64>,
    ) -> lk_agents_abi::BoxFuture<
        '_,
        Result<Option<lk_agents_abi::DuplexStream<SttSink, SttSource>>, ProviderError>,
    > {
        Box::pin(async move { Ok(None) })
    }
}

// Catches: an unbounded STT retry loop under the chain; also pins probe 0 vs attempt 1 retries.
#[tokio::test]
async fn a_wrapped_stt_never_runs_an_independent_retry_loop() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let fake = |label: &str, fails: bool| -> Arc<dyn Stt> {
        let conn = ApiConnectOptions::default();
        Arc::new(FakeStt { label: label.into(), conn, fails, calls: Arc::clone(&calls) })
    };
    let (clock, spawner, obs) = parts();
    let entries = vec![fake("p", true), fake("b", false)];

    let fb = FallbackStt::new(
        entries,
        ChainPolicy {
            max_retry_per_backend: 0,
            retry_interval: Some(0.0),
            ..ChainPolicy::stt_defaults()
        },
        clock,
        spawner,
        obs,
    )
    .expect("two streaming entries");

    let frame = AudioFrame::new(vec![0u8; 4], 16_000, 1, 2);
    let ev = within("recognize", fb.recognize(&lk_agents_abi::telemetry::Cx::NONE, &[frame], None))
        .await
        .expect("the backup answers");
    assert_eq!(ev.kind, SpeechEventType::FinalTranscript);

    until("the primary's probe to have run", || {
        calls.lock().iter().filter(|(l, _)| l == "p").count() >= 2
    })
    .await;

    let seen = calls.lock().clone();
    let p: Vec<u32> = seen.iter().filter(|(l, _)| l == "p").map(|(_, c)| c.max_retry).collect();
    assert_eq!(p[0], 0, "the chain owns retry attempts");
    assert_eq!(p[1], 0, "the probe pins it to 0");
    // A listening stream outlives one attempt's timeout: it bounds phases, never the stream.
    let primary = seen.iter().find(|(l, _)| l == "p").expect("primary").1;
    assert_eq!((primary.connect_timeout, primary.total_timeout), (Some(10.0), None));
    fb.aclose();
}

#[derive(Default)]
struct SttSess {
    frames: Mutex<Vec<AudioFrame>>,
    flushes: AtomicUsize,
    ended: AtomicBool,
    closed: AtomicBool,
    close_gate: Mutex<Option<lk_agents_net::signal::Cell<Option<()>>>>,
    /// Events this session handed to whoever was draining it.
    emitted: AtomicUsize,
}

struct SttSessSink(Arc<SttSess>);

impl StreamInput<AudioFrame> for SttSessSink {
    fn push(&self, item: AudioFrame) -> Result<(), ProviderError> {
        self.0.frames.lock().push(item);
        Ok(())
    }
    fn flush(&self) -> Result<(), ProviderError> {
        self.0.flushes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn end_input(&self) {
        self.0.ended.store(true, Ordering::SeqCst);
    }
}

struct SttSessSource {
    sess: Arc<SttSess>,
    rx: mpsc::UnboundedReceiver<Result<SpeechEvent, ProviderError>>,
}

impl StreamOutput<SpeechEvent> for SttSessSource {
    fn next(&mut self) -> BoxFuture<'_, Result<Option<SpeechEvent>, ProviderError>> {
        Box::pin(async move {
            match self.rx.recv().await {
                None => Ok(None),
                Some(Ok(ev)) => {
                    self.sess.emitted.fetch_add(1, Ordering::SeqCst);
                    Ok(Some(ev))
                }
                Some(Err(e)) => Err(e),
            }
        })
    }
    fn close(mut self: Box<Self>, _deadline: Ts) -> BoxFuture<'static, Closed> {
        Box::pin(async move {
            let gate = self.sess.close_gate.lock().take();
            if let Some(gate) = gate {
                let _ = gate.wait().await;
            }
            self.sess.closed.store(true, Ordering::SeqCst);
            self.rx.close();
            Closed::Clean
        })
    }
}

impl lk_agents_abi::utils::stream::ProviderStream<SpeechEvent> for SttSessSource {}

type SttSender = mpsc::UnboundedSender<Result<SpeechEvent, ProviderError>>;

struct DuplexStt {
    label: String,
    streaming: bool,
    /// `stream()` refuses this many times before it works.
    refusals: AtomicUsize,
    reports: Mutex<Vec<bool>>,
    made: Mutex<Vec<(Arc<SttSess>, Option<SttSender>)>>,
}

impl DuplexStt {
    fn new(label: &str, refusals: usize) -> Arc<Self> {
        Arc::new(DuplexStt {
            label: label.into(),
            streaming: true,
            refusals: AtomicUsize::new(refusals),
            made: Mutex::new(Vec::new()),
            reports: Mutex::default(),
        })
    }
    fn batch_only(label: &str) -> Arc<Self> {
        Arc::new(DuplexStt {
            label: label.into(),
            streaming: false,
            refusals: AtomicUsize::new(0),
            made: Mutex::new(Vec::new()),
            reports: Mutex::default(),
        })
    }
    fn sessions(&self) -> usize {
        self.made.lock().len()
    }
    fn sess(&self, i: usize) -> Arc<SttSess> {
        Arc::clone(&self.made.lock()[i].0)
    }
    fn send(&self, i: usize, ev: Result<SpeechEvent, ProviderError>) {
        let made = self.made.lock();
        made[i].1.as_ref().expect("session is still open").send(ev).expect("nobody dropped it");
    }
    /// The provider's own end of stream.
    fn end(&self, i: usize) {
        self.made.lock()[i].1 = None;
    }
}

impl Stt for DuplexStt {
    fn failed(&self, _error: ProviderError, recoverable: bool) {
        self.reports.lock().push(recoverable);
    }

    fn label(&self) -> String {
        self.label.clone()
    }
    fn capabilities(&self) -> SttCapabilities {
        SttCapabilities {
            streaming: self.streaming,
            interim_results: true,
            reports_usage: true,
            ..Default::default()
        }
    }
    fn recognize(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _buffer: &[AudioFrame],
        _language: Option<&LanguageCode>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<SpeechEvent, ProviderError>> {
        Box::pin(async move { Err(boom("this fake only has a streaming path")) })
    }
    fn stream(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _language: Option<&LanguageCode>,
        _start_time_offset: Option<f64>,
    ) -> lk_agents_abi::BoxFuture<
        '_,
        Result<Option<lk_agents_abi::DuplexStream<SttSink, SttSource>>, ProviderError>,
    > {
        Box::pin(async move {
            let left = self.refusals.load(Ordering::SeqCst);
            if left > 0 {
                self.refusals.store(left - 1, Ordering::SeqCst);
                return Err(boom(&format!("{} has no socket", self.label)));
            }
            let sess = Arc::new(SttSess::default());
            let (tx, rx) = mpsc::unbounded_channel();
            self.made.lock().push((Arc::clone(&sess), Some(tx)));
            Ok(Some(lk_agents_abi::DuplexStream::new(
                Box::new(SttSessSink(Arc::clone(&sess))) as SttSink,
                Box::new(SttSessSource { sess, rx }) as SttSource,
            )))
        })
    }
}

fn speech(kind: SpeechEventType, text: &str) -> SpeechEvent {
    let mut ev = SpeechEvent::new(kind);
    ev.alternatives = vec![SpeechData::new("en", text)];
    ev
}

fn frame(seq: u8) -> AudioFrame {
    AudioFrame::new(vec![seq; 4], 16_000, 1, 2)
}

fn stt_chain(entries: Vec<Arc<DuplexStt>>) -> FallbackStt {
    let (clock, spawner, obs) = parts();
    FallbackStt::new(
        entries.into_iter().map(|e| e as Arc<dyn Stt>).collect(),
        ChainPolicy {
            max_retry_per_backend: 0,
            retry_interval: Some(0.0),
            ..ChainPolicy::stt_defaults()
        },
        clock,
        spawner,
        obs,
    )
    .expect("every entry streams")
}

// Catches: the consumer's `close` aborting the chain task before it closes the serving member.
#[tokio::test]
async fn closing_the_fallback_stream_early_closes_the_serving_member() {
    let a = DuplexStt::new("a", 0);
    let backup = DuplexStt::new("backup", 0);
    let fb = stt_chain(vec![Arc::clone(&a), backup.clone()]);
    let (_sink, mut source) =
        within("stream", fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None))
            .await
            .expect("opened")
            .expect("duplex")
            .split();
    until("the member to be serving", || a.sessions() == 1).await;
    a.send(0, Ok(speech(SpeechEventType::InterimTranscript, "hel")));
    let first =
        within("the first event", source.next()).await.expect("no error").expect("an event");
    assert_eq!(first.kind, SpeechEventType::InterimTranscript);
    assert!(
        !a.sess(0).closed.load(Ordering::SeqCst),
        "the member is live while the consumer reads"
    );

    let closed = within(
        "the close",
        source.close(fb.chain().clock().now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT)),
    )
    .await;
    assert_eq!(backup.sessions(), 0, "closing the stream must not trigger fallback");
    assert_eq!(closed, Closed::Clean, "the task honoured the stop and reported done");
    assert!(
        a.sess(0).closed.load(Ordering::SeqCst),
        "the serving member's stream was closed, not dropped"
    );
}

// Catches: an audio-in leg that goes nowhere (`set_main`, `fanout`, `push`, `flush`,
// `end_input`), or a late push reaching a released provider after `clear_main`.
#[tokio::test]
async fn the_streaming_path_wires_the_callers_audio_into_the_provider_it_opened() {
    let p = DuplexStt::new("p", 0);
    let fb = stt_chain(vec![Arc::clone(&p)]);

    assert_eq!(fb.label(), "stt.FallbackAdapter");

    let (sink, mut source) =
        within("stream", fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None))
            .await
            .expect("opened")
            .expect("the adapter is duplex")
            .split();
    until("the provider's session to be open", || p.sessions() == 1).await;
    let s = p.sess(0);

    sink.push(frame(1)).expect("push");
    sink.push(frame(2)).expect("push");
    sink.flush().expect("flush");
    sink.end_input();

    // The request's input queue hands each entry over in order, a backlog merged.
    until("end_input to reach the stream that is serving", || s.ended.load(Ordering::SeqCst)).await;
    let heard = |s: &SttSess| s.frames.lock().iter().map(|f| f.data.len()).sum::<usize>();
    assert_eq!(heard(&s), 2 * frame(1).data.len(), "every frame reaches the provider");
    assert_eq!(s.flushes.load(Ordering::SeqCst), 1, "a flush is a segment boundary, not a close");

    p.send(0, Ok(speech(SpeechEventType::FinalTranscript, "hello")));
    let ev =
        within("the transcript", source.next()).await.expect("no error").expect("one transcript");
    assert_eq!(ev.best_alternative().expect("an alternative").text, "hello");

    p.end(0);
    assert!(within("the end of the stream", source.next()).await.expect("no error").is_none());

    sink.push(frame(3)).expect("push");
    assert_eq!(
        heard(&s),
        2 * frame(1).data.len(),
        "the turn is over: audio must not reach a provider the chain has released"
    );
    source.close(NO_DEADLINE).await;
    fb.aclose();
}

// Catches: the streaming probe never joining the tee, recovering on an interim or empty final
// (`stt:456-466`), or staying in the tee after it finishes.
#[tokio::test]
async fn a_streaming_probe_shadows_the_live_audio_and_only_a_real_transcript_is_recovery() {
    let p = DuplexStt::new("p", 1); // its first `stream()` refuses; the probe's succeeds
    let b = DuplexStt::new("b", 0);
    let fb = stt_chain(vec![Arc::clone(&p), Arc::clone(&b)]);

    let (sink, source) =
        within("stream", fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None))
            .await
            .expect("opened")
            .expect("duplex")
            .split();
    until("the backup to be serving", || b.sessions() == 1).await;
    until("the primary's probe to join the tee", || p.sessions() == 1).await;
    assert!(!fb.chain().is_available(0), "the primary failed to open");

    sink.push(frame(1)).expect("push");
    // The probe shadows the live audio -- there is nothing else for it to listen to.
    until("the probe to hear the frame", || p.sess(0).frames.lock().len() == 1).await;
    until("the serving stream to get it", || b.sess(0).frames.lock().len() == 1).await;

    p.send(0, Ok(speech(SpeechEventType::InterimTranscript, "hel")));
    p.send(0, Ok(speech(SpeechEventType::FinalTranscript, "")));
    p.send(0, Ok(speech(SpeechEventType::FinalTranscript, "hello")));

    until("the primary to be marked recovered", || fb.chain().is_available(0)).await;
    assert_eq!(
        p.sess(0).emitted.load(Ordering::SeqCst),
        3,
        "neither the interim result nor the empty final is a recovery; only the third event is"
    );
    assert!(p.sess(0).closed.load(Ordering::SeqCst), "a finished probe closes its own stream");

    sink.push(frame(2)).expect("push");
    until("the serving stream to get it", || b.sess(0).frames.lock().len() == 2).await;
    assert_eq!(
        p.sess(0).frames.lock().len(),
        1,
        "a finished probe has left the tee and stops consuming the user's audio"
    );
    source.close(NO_DEADLINE).await;
    fb.aclose();
}

#[tokio::test]
async fn live_audio_moves_to_the_backup_after_a_delivered_transcript() {
    let primary = DuplexStt::new("primary", 0);
    let backup = DuplexStt::new("backup", 0);
    let fb = stt_chain(vec![primary.clone(), backup.clone()]);
    let (sink, mut source) =
        within("stream", fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None))
            .await
            .expect("opened")
            .expect("duplex")
            .split();

    sink.push(frame(1)).expect("first frame");
    until("primary audio", || primary.sessions() == 1 && !primary.sess(0).frames.lock().is_empty())
        .await;
    primary.send(0, Ok(speech(SpeechEventType::FinalTranscript, "hello")));
    let first = within("primary transcript", source.next()).await.unwrap().unwrap();
    assert_eq!(first.best_alternative().unwrap().text, "hello");
    let (closing, gate) = lk_agents_net::signal::once();
    *primary.sess(0).close_gate.lock() = Some(gate);
    primary.send(0, Err(boom("socket died")));
    until("primary teardown", || primary.sess(0).close_gate.lock().is_none()).await;
    sink.push(frame(2)).expect("frame during teardown");
    closing.resolve(());
    until("backup to open", || backup.sessions() == 1).await;
    until("primary probe", || primary.sessions() == 2).await;
    sink.end_input();
    let session = backup.sess(0);
    until("backup input to finish", || session.ended.load(Ordering::SeqCst)).await;
    assert_eq!(session.frames.lock().len(), 1, "no replay of transcribed audio");
    assert_eq!(session.frames.lock()[0].data, frame(2).data);
    backup.send(0, Ok(speech(SpeechEventType::FinalTranscript, "world")));
    backup.end(0);
    let second = within("backup transcript", source.next()).await.unwrap().unwrap();
    assert_eq!(second.best_alternative().unwrap().text, "world");
    assert_eq!(fb.active().label(), "backup");
    assert!(within("clean end", source.next()).await.unwrap().is_none());
    source.close(NO_DEADLINE).await;
    fb.aclose();
}

#[tokio::test]
async fn each_stream_can_probe_an_unavailable_primary() {
    let primary = DuplexStt::new("primary", 1);
    let backup = DuplexStt::new("backup", 0);
    let fb = stt_chain(vec![primary.clone(), backup.clone()]);
    for i in 0..2 {
        let (sink, mut source) = fb
            .stream(&lk_agents_abi::telemetry::Cx::NONE, None, None)
            .await
            .unwrap()
            .unwrap()
            .split();
        until("backup and probe", || backup.sessions() == i + 1 && primary.sessions() == i + 1)
            .await;
        sink.push(frame(1)).unwrap();
        until("fresh probe hears audio", || !primary.sess(i).frames.lock().is_empty()).await;
        if i == 0 {
            sink.end_input();
            backup.end(i);
            assert!(within("EOF", source.next()).await.unwrap().is_none());
        }
        source.close(NO_DEADLINE).await;
    }
    for i in 0..2 {
        until("probe closed", || primary.sess(i).closed.load(Ordering::SeqCst)).await;
    }
    fb.aclose();
}

#[tokio::test]
async fn ending_the_stream_during_probe_cleanup_preserves_recovery() {
    let primary = DuplexStt::new("primary", 1);
    let backup = DuplexStt::new("backup", 0);
    let fb = stt_chain(vec![primary.clone(), backup.clone()]);
    let (_sink, source) =
        fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None).await.unwrap().unwrap().split();
    until("probe and backup", || primary.sessions() == 1 && backup.sessions() == 1).await;
    let (release, gate) = lk_agents_net::signal::once();
    *primary.sess(0).close_gate.lock() = Some(gate);
    primary.send(0, Ok(speech(SpeechEventType::FinalTranscript, "hello")));
    until("probe teardown", || primary.sess(0).close_gate.lock().is_none()).await;
    source.close(NO_DEADLINE).await;
    release.resolve(());
    until("probe recovered", || fb.chain().is_available(0)).await;
    fb.aclose();
}

#[tokio::test]
async fn evicting_the_last_buffered_frame_preserves_the_failure() {
    let primary = DuplexStt::new("primary", 0);
    let backup = DuplexStt::new("backup", 0);
    let fb = stt_chain(vec![primary.clone(), backup.clone()]);
    let (sink, mut source) =
        fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None).await.unwrap().unwrap().split();
    until("primary", || primary.sessions() == 1).await;
    let (release, gate) = lk_agents_net::signal::once();
    *primary.sess(0).close_gate.lock() = Some(gate);
    primary.send(0, Err(boom("disconnected")));
    until("primary teardown", || primary.sess(0).close_gate.lock().is_none()).await;
    sink.push(frame(1)).unwrap();
    for _ in 0..super::InputTee::PREROLL_FRAMES {
        sink.flush().unwrap();
    }
    assert!(sink.push(frame(2)).is_err(), "only flush boundaries remain");
    sink.end_input();
    release.resolve(());
    let error = within("original error", source.next()).await.unwrap_err();
    assert_eq!(error.message(), "disconnected");
    assert_eq!(backup.sessions(), 0);
    source.close(NO_DEADLINE).await;
    fb.aclose();
}

#[tokio::test]
async fn ending_during_backoff_requires_audio_to_retry() {
    for (buffered, refuse_retry) in [(false, false), (true, false), (true, true)] {
        let backup = DuplexStt::new("backup", 0);
        let primary = DuplexStt::new("primary", 0);
        let clock = Arc::new(lk_agents_abi::VirtualClock::new());
        let (_, spawner, observer) = parts();
        let fb = FallbackStt::new(
            vec![primary.clone(), backup.clone()],
            ChainPolicy::stt_defaults(),
            clock.clone(),
            spawner,
            observer,
        )
        .unwrap();
        let (sink, mut source) = fb
            .stream(&lk_agents_abi::telemetry::Cx::NONE, None, None)
            .await
            .unwrap()
            .unwrap()
            .split();
        until("primary open", || primary.sessions() == 1).await;
        primary.send(0, Ok(speech(SpeechEventType::InterimTranscript, "hel")));
        assert!(within("interim", source.next()).await.unwrap().is_some());
        primary.send(0, Err(boom("lost connection")));
        until("failed attempt closed", || primary.sess(0).closed.load(Ordering::SeqCst)).await;
        if buffered {
            sink.push(frame(2)).unwrap();
        }
        sink.flush().unwrap();
        sink.end_input();
        if refuse_retry {
            primary.refusals.store(1, Ordering::SeqCst);
        }
        clock.advance(std::time::Duration::from_secs(6));
        if refuse_retry {
            until("backup receives buffered audio", || {
                backup.sessions() == 1 && backup.sess(0).ended.load(Ordering::SeqCst)
            })
            .await;
            assert_eq!(backup.sess(0).frames.lock().len(), 1);
            assert_eq!(primary.sessions(), 1, "only the backup can drain buffered audio");
            backup.end(0);
            assert!(within("EOF", source.next()).await.unwrap().is_none());
        } else if buffered {
            until("retry received EOF", || {
                primary.sessions() >= 2 && primary.sess(1).ended.load(Ordering::SeqCst)
            })
            .await;
            assert_eq!(primary.sessions(), 2, "no simultaneous probe");
            assert_eq!(primary.sess(1).frames.lock().len(), 1);
            primary.send(1, Ok(speech(SpeechEventType::FinalTranscript, "hello")));
            primary.end(1);
            assert!(within("final", source.next()).await.unwrap().is_some());
            assert!(within("EOF", source.next()).await.unwrap().is_none());
        } else {
            let error = within("original error", source.next()).await.unwrap_err();
            assert_eq!(error.message(), "lost connection");
            assert_eq!(primary.sessions(), 1);
            assert_eq!(*primary.reports.lock(), [false]);
        }
        source.close(NO_DEADLINE).await;
        fb.aclose();
    }
}

#[tokio::test]
async fn speech_progress_resets_retries_but_usage_does_not() {
    let primary = DuplexStt::new("primary", 0);
    let backup = DuplexStt::new("backup", 0);
    let (clock, spawner, observer) = parts();
    let fb = FallbackStt::new(
        vec![primary.clone(), backup.clone()],
        ChainPolicy { retry_interval: Some(0.0), ..ChainPolicy::stt_defaults() },
        clock,
        spawner,
        observer,
    )
    .unwrap();
    let (_sink, mut source) =
        fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None).await.unwrap().unwrap().split();
    until("initial attempt", || primary.sessions() == 1).await;
    primary.send(0, Err(boom("initial failure")));
    for (i, event) in [
        speech(SpeechEventType::FinalTranscript, "hello"),
        speech(SpeechEventType::InterimTranscript, "wor"),
        SpeechEvent::new(SpeechEventType::StartOfSpeech),
        SpeechEvent::new(SpeechEventType::RecognitionUsage),
    ]
    .into_iter()
    .enumerate()
    {
        let session = i + 1;
        until("primary retry", || primary.sessions() > session || backup.sessions() > 0).await;
        assert_eq!(backup.sessions(), 0, "progress renewed the retry budget");
        primary.send(session, Ok(event));
        assert!(within("provider event", source.next()).await.unwrap().is_some());
        assert!(fb.chain().is_available(0), "a retry keeps the primary eligible");
        primary.send(session, Err(boom("disconnect")));
    }
    until("backup after usage-only retry", || backup.sessions() == 1).await;
    assert!(!fb.chain().is_available(0), "retries exhausted");
    backup.send(0, Ok(speech(SpeechEventType::FinalTranscript, "world")));
    let event = within("backup transcript", source.next()).await.unwrap().unwrap();
    assert_eq!(event.best_alternative().unwrap().text, "world");
    source.close(NO_DEADLINE).await;
    fb.aclose();
}

#[tokio::test]
async fn closing_during_backoff_reports_the_failed_attempt_once() {
    let primary = DuplexStt::new("primary", 0);
    let (clock, spawner, observer) = parts();
    let fb = FallbackStt::new(
        vec![primary.clone()],
        ChainPolicy::stt_defaults(),
        clock,
        spawner,
        observer,
    )
    .unwrap();
    let (_sink, source) =
        fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None).await.unwrap().unwrap().split();
    until("primary", || primary.sessions() == 1).await;
    primary.send(0, Err(boom("disconnected")));
    until("failed attempt closed", || primary.sess(0).closed.load(Ordering::SeqCst)).await;
    within("close", source.close(NO_DEADLINE)).await;
    assert_eq!(*primary.reports.lock(), [false]);
    assert_eq!(primary.sessions(), 1);
    fb.aclose();
}

#[tokio::test]
async fn drained_input_starts_neither_a_probe_nor_a_backup() {
    let primary = DuplexStt::new("primary", 0);
    let backup = DuplexStt::new("backup", 0);
    let fb = stt_chain(vec![primary.clone(), backup.clone()]);
    let (sink, mut source) =
        fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None).await.unwrap().unwrap().split();
    until("primary", || primary.sessions() == 1).await;
    sink.end_input();
    primary.send(0, Err(boom("disconnected")));
    let error = within("original error", source.next()).await.unwrap_err();
    assert_eq!(error.message(), "disconnected");
    source.close(NO_DEADLINE).await;
    fb.aclose();
    assert_eq!(primary.sessions(), 1);
    assert_eq!(backup.sessions(), 0);
}

#[tokio::test]
async fn empty_replacement_eof_preserves_the_failure() {
    let primary = DuplexStt::new("primary", 0);
    let backup = DuplexStt::new("backup", 0);
    let fb = stt_chain(vec![primary.clone(), backup.clone()]);
    let (sink, mut source) =
        fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None).await.unwrap().unwrap().split();
    until("primary", || primary.sessions() == 1).await;
    primary.send(0, Ok(speech(SpeechEventType::FinalTranscript, "hello")));
    assert!(within("final", source.next()).await.unwrap().is_some());
    primary.send(0, Err(boom("disconnected")));
    until("backup", || backup.sessions() == 1).await;
    sink.end_input();
    backup.end(0);
    let error = within("original error", source.next()).await.unwrap_err();
    assert_eq!(error.message(), "disconnected");
    source.close(NO_DEADLINE).await;
    fb.aclose();
}

// Catches: the streaming drain never marking the serving entry, or an exhaustion error not naming
// the STTs.
#[tokio::test]
async fn the_stt_that_produced_transcripts_owns_the_turn_and_the_failure_names_the_list() {
    let p = DuplexStt::new("p", 1);
    let b = DuplexStt::new("b", 0);
    let fb = stt_chain(vec![Arc::clone(&p), Arc::clone(&b)]);

    assert_eq!(fb.active().label(), "p", "before any traffic the primary is active");

    let (sink, mut source) =
        within("stream", fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None))
            .await
            .expect("opened")
            .expect("duplex")
            .split();
    until("the backup to be serving", || b.sessions() == 1).await;

    b.send(0, Ok(speech(SpeechEventType::FinalTranscript, "hello")));
    let ev = within("the transcript", source.next()).await.expect("no error").expect("an event");
    assert_eq!(ev.best_alternative().expect("an alternative").text, "hello");

    b.send(0, Err(boom("socket died")));
    let err = within("the failure", source.next()).await.expect_err("nothing is left to try");
    assert!(
        err.message().contains("socket died"),
        "the failure after a delivered transcript must remain explicit: {}",
        err.message()
    );
    assert_eq!(fb.active().label(), "b", "the entry that transcribed owns the turn's metrics");

    let _ = sink;
    source.close(NO_DEADLINE).await;
    fb.aclose();
}

// Catches: an STT adapter `aclose` that does not reach the chain.
#[tokio::test]
async fn a_closed_stt_adapter_starts_no_more_recovery_probes() {
    let p = DuplexStt::new("p", 1);
    let b = DuplexStt::new("b", 0);
    let fb = stt_chain(vec![Arc::clone(&p), Arc::clone(&b)]);

    fb.aclose();

    let (sink, mut source) =
        within("stream", fb.stream(&lk_agents_abi::telemetry::Cx::NONE, None, None))
            .await
            .expect("opened")
            .expect("duplex")
            .split();
    assert!(within("closed refusal", source.next()).await.is_err());
    assert_eq!(b.sessions(), 0);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    assert_eq!(
        p.sessions(),
        0,
        "the only attempt on the primary refused; a probe would have opened a second session"
    );
    let _ = sink;
    source.close(NO_DEADLINE).await;
}

// Catches: advertising `Default` capabilities instead of the merged list, or losing the
// `stream_adapter` guard.
#[tokio::test]
async fn the_stt_adapter_advertises_the_merged_capabilities_and_refuses_a_batch_only_entry() {
    let fb = stt_chain(vec![DuplexStt::new("p", 0), DuplexStt::new("b", 0)]);
    assert!(fb.capabilities().streaming);
    assert!(fb.capabilities().interim_results, "both entries have them, so the chain does");

    let (clock, spawner, obs) = parts();
    let err = FallbackStt::new(
        vec![
            DuplexStt::new("good", 0) as Arc<dyn Stt>,
            DuplexStt::batch_only("whisper") as Arc<dyn Stt>,
        ],
        ChainPolicy {
            max_retry_per_backend: 0,
            retry_interval: Some(0.0),
            ..ChainPolicy::stt_defaults()
        },
        clock,
        spawner,
        obs,
    );
    match err {
        Err(e) => assert_eq!(
            e.to_string(),
            "STTs do not support streaming: whisper. Provide a VAD to enable stt.StreamAdapter \
             automatically or wrap them with stt.StreamAdapter before using this adapter."
        ),
        Ok(_) => panic!("a batch-only entry must be refused, not silently wrapped"),
    }
}

// Catches: merging STT capabilities with the wrong quantifier (`stt:79-93`), or inverting the
// `aligned_transcript` test.
#[test]
fn merging_stt_capabilities_uses_a_different_rule_per_field() {
    let rich = SttCapabilities {
        streaming: true,
        interim_results: true,
        diarization: true,
        aligned_transcript: AlignedTranscript::Word,
        offline_recognize: true,
        keyterms: true,
        chat_context: false,
        reports_usage: false,
        transcribes_after_speech_ends: true,
    };
    let plain = SttCapabilities {
        streaming: true,
        interim_results: false,
        diarization: true,
        aligned_transcript: AlignedTranscript::Chunk,
        offline_recognize: true,
        keyterms: false,
        chat_context: true,
        reports_usage: false,
        transcribes_after_speech_ends: false,
    };

    let merged = crate::fallback::stt::merge_capabilities(&[rich, plain]);
    assert!(merged.streaming, "the adapter always streams; every entry is required to");
    assert!(!merged.interim_results, "one entry without them loses them for the whole chain");
    assert!(merged.diarization, "both have it");
    assert_eq!(
        merged.aligned_transcript,
        AlignedTranscript::Word,
        "the primary's granularity, because every entry has some alignment"
    );
    assert!(merged.keyterms, "any");
    assert!(merged.chat_context, "any");
    assert!(merged.offline_recognize, "not merged -- the reference takes the field default");
    assert!(merged.reports_usage, "each entry is measured inside the chain");

    let unaligned = SttCapabilities { aligned_transcript: AlignedTranscript::None, ..plain };
    assert_eq!(
        crate::fallback::stt::merge_capabilities(&[rich, unaligned]).aligned_transcript,
        AlignedTranscript::None,
        "one entry with no alignment drops it for everyone"
    );
}

#[tokio::test]
async fn fallback_stt_resolves_each_operation_for_batch_and_stream() {
    let (calls, mut seen) = mpsc::channel(16);
    let (clock, spawner, observer) = parts();
    let fallback: Arc<dyn Stt> = Arc::new(
        FallbackStt::new(
            vec![Arc::new(PolicyProvider { conn: policy(99.0), calls, streaming: true })],
            ChainPolicy {
                attempt_timeout: None,
                retry_interval: None,
                ..ChainPolicy::stt_defaults()
            },
            clock,
            spawner,
            observer,
        )
        .unwrap(),
    );
    let first = fallback.with_conn_options(&policy(0.125)).unwrap_or_else(|| fallback.clone());
    let second = fallback.with_conn_options(&policy(0.25)).unwrap_or_else(|| fallback.clone());
    first.recognize(&lk_agents_abi::telemetry::Cx::NONE, &[], None).await.unwrap();
    let (sink, mut source) = second
        .stream(&lk_agents_abi::telemetry::Cx::NONE, None, None)
        .await
        .unwrap()
        .unwrap()
        .split();
    sink.end_input();
    assert!(source.next().await.unwrap().is_none());
    source.close(NO_DEADLINE).await;
    for read in [0.125, 0.25] {
        let actual = seen.try_recv().expect("the provider executed");
        assert_eq!(actual, ApiConnectOptions { max_retry: 0, ..policy(read) });
    }
}

/// A member that refuses every recognition, counting its opens and hearing its `error` events.
#[derive(Default)]
struct Refusing {
    opens: AtomicUsize,
    /// Each reported failure's `recoverable`.
    reports: Mutex<Vec<bool>>,
}

impl Stt for Refusing {
    fn label(&self) -> String {
        "refusing".into()
    }
    fn capabilities(&self) -> SttCapabilities {
        SttCapabilities { streaming: true, reports_usage: true, ..Default::default() }
    }
    fn failed(&self, _error: ProviderError, recoverable: bool) {
        self.reports.lock().push(recoverable);
    }
    fn recognize(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _buffer: &[AudioFrame],
        _language: Option<&LanguageCode>,
    ) -> BoxFuture<'_, Result<SpeechEvent, ProviderError>> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Err(lk_agents_abi::errors::ApiError::connection(None).into()) })
    }
    fn stream(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _language: Option<&LanguageCode>,
        _start_time_offset: Option<f64>,
    ) -> BoxFuture<'_, Result<Option<lk_agents_abi::DuplexStream<SttSink, SttSource>>, ProviderError>>
    {
        self.opens.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Err(lk_agents_abi::errors::ApiError::connection(None).into()) })
    }
}

/// The adapter's own `error` events.
#[derive(Default)]
struct AdapterEvents(Mutex<Vec<bool>>);

impl crate::fallback::ChainObserver for AdapterEvents {
    fn availability_changed(&self, _ev: crate::fallback::AvailabilityChanged) {}
    fn failed(&self, _error: ProviderError, recoverable: bool) {
        self.0.lock().push(recoverable);
    }
}

// Catches: a request over the chain retrying the whole chain (its own retries nested over the
// chain's), a member's failed attempt reported as final although the chain moves past it, or a
// probe's failure reported as a request's.
#[tokio::test]
async fn a_request_over_the_chain_runs_it_once_and_each_provider_reports_one_give_up() {
    for streaming in [false, true] {
        let members = [Arc::new(Refusing::default()), Arc::new(Refusing::default())];
        let (clock, spawner, _) = parts();
        let adapter = Arc::new(AdapterEvents::default());
        let entries: Vec<Arc<dyn Stt>> =
            members.iter().map(|m| m.clone() as Arc<dyn Stt>).collect();
        let policy = ChainPolicy {
            max_retry_per_backend: 1,
            retry_interval: Some(0.0),
            ..ChainPolicy::stt_defaults()
        };
        let fb: Arc<dyn Stt> = Arc::new(
            FallbackStt::new(entries, policy, clock.clone(), spawner, adapter.clone()).unwrap(),
        );
        let options = ApiConnectOptions { max_retry: 2, retry_interval: 0.0, ..Default::default() };
        let cx = lk_agents_abi::telemetry::Cx::NONE;
        let failed = if streaming {
            let (_sink, mut source) = crate::stt::stream(fb, options, clock, &cx, None, None)
                .await
                .unwrap()
                .unwrap()
                .split();
            let failed = within("the chain gives up", source.next()).await.is_err();
            source.close(NO_DEADLINE).await;
            failed
        } else {
            let frame = AudioFrame::new(vec![0u8; 4], 16_000, 1, 2);
            within(
                "the chain gives up",
                crate::stt::recognize(fb, options, clock, &cx, &[frame], None),
            )
            .await
            .is_err()
        };
        assert!(failed);
        // the chain's two attempts at each; the last ends the chain; recovery probes report
        // nothing
        for (member, reports) in members.iter().zip([[true, true], [true, false]]) {
            until("the member's attempts", || member.opens.load(Ordering::SeqCst) >= 2).await;
            assert_eq!(*member.reports.lock(), reports, "streaming: {streaming}");
        }
        assert_eq!(*adapter.0.lock(), [false], "streaming: {streaming}");
    }
}
