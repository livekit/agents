use super::*;

#[tokio::test(start_paused = true)]
async fn an_incompatible_prewarm_does_not_delay_first_audio() {
    let (voice, shared) = delayed_gateway();
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    voice.prewarm(cx);
    voice.update_options(None, Some("another-voice"), None, None);
    let asked = tokio::time::Instant::now();
    let mut source = voice.synthesize(cx, &chunk("Hello.")).await.unwrap();
    assert!(!source.next().await.unwrap().unwrap().connection.unwrap().reused);
    let elapsed = asked.elapsed();
    assert!(elapsed <= CONNECT + *shared.first_audio.lock() + BUDGET, "{elapsed:?}");
    while source.next().await.unwrap().is_some() {}
}

#[tokio::test(start_paused = true)]
async fn fallback_prewarm_uses_the_members_attempt_options() {
    let (voice, shared) = delayed_gateway();
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    let fallback = crate::fallback::FallbackTts::new(
        vec![Arc::new(voice.clone())],
        None,
        crate::fallback::ChainPolicy::tts_defaults(),
        voice.clock.clone(),
        voice.spawner.clone(),
        Arc::new(crate::fallback::IgnoreEvents),
    )
    .unwrap();
    let _lease = fallback.session_lease(cx).unwrap();
    fallback.prewarm(cx);
    let mut source = fallback.synthesize(cx, &chunk("Hello.")).await.unwrap();
    assert!(source.next().await.unwrap().unwrap().connection.unwrap().reused);
    while source.next().await.unwrap().is_some() {}
    assert_eq!(shared.connects.load(Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn explicit_prewarm_follows_only_the_primary_through_nested_fallbacks() {
    use crate::fallback::{ChainPolicy, FallbackTts, IgnoreEvents};
    use crate::tts::sentence_adapter::StreamAdapter;
    use lk_agents_abi::llm::fallback::FallbackTts as FallbackPort;

    let sockets = [(); 3].map(|_| Arc::new(FakeWs::new(vec![]).keep_open()));
    let voices = sockets.each_ref().map(|ws| Arc::new(tts(ws.clone())));
    let [primary, backup, last] = &voices;
    let chain = |members: Vec<Arc<dyn Tts>>, timeout| {
        FallbackTts::new(
            members,
            None,
            ChainPolicy { attempt_timeout: Some(timeout), ..ChainPolicy::tts_defaults() },
            primary.clock.clone(),
            primary.spawner.clone(),
            Arc::new(IgnoreEvents),
        )
        .unwrap()
    };
    let inner = chain(vec![primary.clone(), backup.clone()], 1.5);
    let wrapped = StreamAdapter::new(Arc::new(inner), primary.clock.clone());
    let outer = chain(vec![Arc::new(wrapped), last.clone()], 2.0);

    FallbackPort::prewarm(&outer, lk_agents_abi::telemetry::Cx::NONE);
    for voice in &voices {
        assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    }
    assert_eq!(sockets.each_ref().map(|ws| ws.connect_count()), [1, 0, 0]);
    assert_eq!(sockets[0].sent_json()[0]["connection"], json!({"retries": 0, "timeout": 1.5}));

    Tts::prewarm(&outer, &lk_agents_abi::telemetry::Cx::NONE);
    for voice in &voices {
        assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    }
    assert_eq!(sockets.each_ref().map(|ws| ws.connect_count()), [1, 1, 1]);
}

#[tokio::test(start_paused = true)]
async fn a_session_replaces_an_incompatible_app_prewarm() {
    let (voice, shared) = delayed_gateway();
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    voice.prewarm(cx);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    let session = voice.configured(Some(ApiConnectOptions { max_retry: 0, ..Default::default() }));
    let _lease = session.session_lease(cx).unwrap();
    session.prewarm(cx);
    let mut source = session.synthesize(cx, &chunk("Hello.")).await.unwrap();
    assert!(source.next().await.unwrap().unwrap().connection.unwrap().reused);
    while source.next().await.unwrap().is_some() {}
    assert_eq!(shared.connects.load(Ordering::SeqCst), 2);
    assert_eq!(voice.connections.lock().idle.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn prewarm_replaces_an_expired_socket() {
    let ws = Arc::new(FakeWs::new(vec![]).keep_open());
    let voice = tts_on(ws.clone(), Arc::new(SimClock::new()));
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    voice.prewarm(cx);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    tokio::time::advance(Duration::from_secs(301)).await;
    voice.prewarm(cx);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    assert_eq!((ws.connect_count(), ws.close_count()), (2, 1));
}

#[tokio::test(start_paused = true)]
async fn a_busy_socket_does_not_suppress_another_sessions_prewarm() {
    let (voice, shared) = delayed_gateway();
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    let _first = voice.session_lease(cx).unwrap();
    voice.prewarm(cx);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    let mut source = voice.synthesize(cx, &chunk("Hello.")).await.unwrap();
    tokio::time::sleep(CONNECT / 4).await;
    let _second = voice.session_lease(cx).unwrap();
    voice.prewarm(cx);
    while source.next().await.unwrap().is_some() {}
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    assert_eq!(shared.connects.load(Ordering::SeqCst), 2);
    assert_eq!(voice.connections.lock().idle.len(), 2);
}

#[tokio::test(start_paused = true)]
async fn an_old_voice_finishing_during_prewarm_cannot_take_the_new_voices_slot() {
    let (voice, shared) = delayed_gateway();
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    let _lease = voice.session_lease(cx).unwrap();
    voice.prewarm(cx);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    let mut old = voice.synthesize(cx, &chunk("One.")).await.unwrap();
    tokio::time::sleep(CONNECT / 2).await;
    voice.update_options(None, Some("new-voice"), None, None);
    voice.prewarm(cx);
    while old.next().await.unwrap().is_some() {}
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    let mut new = voice.synthesize(cx, &chunk("Two.")).await.unwrap();
    assert!(new.next().await.unwrap().unwrap().connection.unwrap().reused);
    while new.next().await.unwrap().is_some() {}
    assert_eq!(shared.connects.load(Ordering::SeqCst), 2);
}

#[tokio::test(start_paused = true)]
async fn joining_the_room_replaces_the_prewarm_and_keeps_the_session_lease() {
    let (voice, shared) = delayed_gateway();
    let cx = crate::testkit::job_cx(lk_agents_net::job_identity::JobIdentity {
        job_id: Some("AJ_1".into()),
        room_sid: Some("RM_1".into()),
        ..Default::default()
    });
    let _lease = voice.session_lease(&cx).unwrap();
    voice.prewarm(&cx);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);

    lk_agents_net::job_identity::agent_joined(cx.job().unwrap(), "PA_1".into());
    for (text, reused) in [("One.", false), ("Two.", true)] {
        let mut source = voice.synthesize(&cx, &chunk(text)).await.unwrap();
        assert_eq!(source.next().await.unwrap().unwrap().connection.unwrap().reused, reused);
        while source.next().await.unwrap().is_some() {}
        assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    }
    assert_eq!(shared.connects.load(Ordering::SeqCst), 2);
    assert_eq!(voice.connections.lock().idle.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn releasing_one_job_cancels_only_its_handshake() {
    let (voice, shared) = delayed_gateway();
    let job = |id: &str| {
        crate::testkit::job_cx(lk_agents_net::job_identity::JobIdentity {
            job_id: Some(id.into()),
            ..Default::default()
        })
    };
    let a = job("AJ_a");
    let b = job("AJ_b");
    let _first = voice.session_lease(&a).unwrap();
    let second = voice.session_lease(&b).unwrap();
    voice.prewarm(&a);
    voice.prewarm(&b);
    tokio::time::sleep(CONNECT / 2).await;
    drop(second);
    let mut source = voice.synthesize(&a, &chunk("Hello.")).await.unwrap();
    assert!(source.next().await.unwrap().unwrap().connection.unwrap().reused);
    while source.next().await.unwrap().is_some() {}
    assert_eq!(shared.connects.load(Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn a_shared_client_keeps_the_remaining_sessions_socket() {
    let (voice, shared) = delayed_gateway();
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    let other = voice.configured(Some(ApiConnectOptions { max_retry: 0, ..Default::default() }));
    let _first = voice.session_lease(cx).unwrap();
    let second = other.session_lease(cx).unwrap();
    voice.prewarm(cx);
    other.prewarm(cx);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    assert_eq!(shared.connects.load(Ordering::SeqCst), 2);
    let mut source = other.synthesize(cx, &chunk("Other.")).await.unwrap();
    assert!(source.next().await.unwrap().unwrap().connection.unwrap().reused);
    while source.next().await.unwrap().is_some() {}
    drop(second);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    assert_eq!(voice.connections.lock().idle.len(), 1);
    let mut source = voice.synthesize(cx, &chunk("First.")).await.unwrap();
    assert!(source.next().await.unwrap().unwrap().connection.unwrap().reused);
    while source.next().await.unwrap().is_some() {}
    assert_eq!(shared.connects.load(Ordering::SeqCst), 2);
}

#[tokio::test(start_paused = true)]
async fn a_greeting_with_no_pool_wait_opens_its_own_socket_during_prewarm() {
    let (voice, shared) = delayed_gateway();
    let cx = &lk_agents_abi::telemetry::Cx::NONE;
    let options = ApiConnectOptions { pool_timeout: Some(0.0), max_retry: 0, ..Default::default() };
    let session = voice.with_conn_options(&options).unwrap();
    let lease = session.session_lease(cx).unwrap();
    session.prewarm(cx);
    tokio::time::sleep(CONNECT / 4).await;
    let mut greeting = session.synthesize(cx, &chunk("Hello.")).await.unwrap();
    let first = greeting.next().await.unwrap().expect("the greeting played");
    assert!(!first.connection.unwrap().reused);
    while greeting.next().await.unwrap().is_some() {}
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
    assert_eq!(shared.connects.load(Ordering::SeqCst), 2);
    assert_eq!(voice.connections.lock().idle.len(), 1);
    drop(lease);
    assert!(voice.tasks.wait_empty(&*voice.clock, None).await);
}
