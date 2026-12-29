use super::*;

fn tokens(input: u64, output: u64, cache_read: Option<u64>) -> Measurement {
    let tokens = TokenUsage {
        input_tokens: input,
        output_tokens: output,
        cache_read_tokens: cache_read,
        ..TokenUsage::default()
    };
    Measurement { tokens, ..Measurement::default() }
}

// Cumulative reports replace, they never add up.
#[test]
fn repeated_cumulative_reports_count_once() {
    let mut l = Ledger::default();
    l.start(1, ModelKind::Llm, "openai", "gpt");
    l.report(1, tokens(10, 2, None));
    l.report(1, tokens(10, 5, None));
    l.finish(1, true);
    let u = {
        l.settle();
        l.snapshot()
    };
    assert_eq!((u.input_tokens(), u.output_tokens(), u.requests), (10, 5, 1));
    assert!(u.complete);
}

// A failed request keeps its partial tokens and stays unmeasured after settlement.
#[test]
fn a_failed_request_keeps_its_partial_tokens_and_stays_unmeasured() {
    let mut l = Ledger::default();
    l.start(1, ModelKind::Llm, "openai", "gpt");
    l.report(1, tokens(7, 3, None));
    assert_eq!(l.snapshot().unmeasured_requests, 1, "awaiting its measurement");
    l.finish(1, false);
    let u = {
        l.settle();
        l.snapshot()
    };
    assert_eq!((u.total_tokens(), u.unmeasured_requests), (10, 1));
    assert!(u.settled && !u.complete);
}

// An aggregated breakdown is known only if every contribution supplied it.
#[test]
fn a_breakdown_one_request_lacks_is_unknown_in_the_aggregate() {
    let mut l = Ledger::default();
    for (id, cached) in [(1, Some(4)), (2, None)] {
        l.start(id, ModelKind::Llm, "openai", "gpt");
        l.report(id, tokens(10, 1, cached));
        l.finish(id, true);
    }
    let u = {
        l.settle();
        l.snapshot()
    };
    assert_eq!((u.tokens.input_tokens, u.tokens.cache_read_tokens), (20, None));
}

// A turn counts every invocation it absorbed exactly once, and an invocation's request still in
// flight stays unmeasured.
#[test]
fn absorbed_invocations_count_once_and_close_their_pending_requests() {
    let mut turn = Ledger::default();
    for (id, done) in [(1, true), (2, false)] {
        let mut invocation = Ledger::default();
        invocation.start(id, ModelKind::Llm, "openai", "gpt");
        invocation.report(id, tokens(5, 5, None));
        if done {
            invocation.finish(id, true);
        }
        invocation.tool_started();
        turn.absorb(&invocation);
    }
    let u = {
        turn.settle();
        turn.snapshot()
    };
    assert_eq!(u.models.len(), 1, "one (type, provider, model) bucket");
    assert_eq!((u.requests, u.unmeasured_requests, u.tool_calls, u.total_tokens()), (2, 1, 2, 20));
}

// Empty identities are `None`, and a text and a realtime LLM of the same identity share one entry.
#[test]
fn identities_are_normalized_and_shared_across_llm_sources() {
    let mut l = Ledger::default();
    l.start(1, ModelKind::Llm, "", "");
    l.finish(1, false);
    let mut rt = lk_agents_abi::metrics::testkit::realtime();
    rt.request_id = "resp_1".into();
    rt.metadata = Some(Metadata { model_name: Some(String::new()), model_provider: None });
    l.observe(&AgentMetrics::RealtimeModel(rt));
    let u = {
        l.settle();
        l.snapshot()
    };
    let [ModelUsage::Llm(llm)] = u.models.as_slice() else { panic!("{:?}", u.models) };
    assert_eq!((llm.provider.as_deref(), llm.model.as_deref(), llm.requests), (None, None, 2));
}

// Catches: a realtime connection's acquired record (no response) and a gpt_live connection-time
// row each counted as one LLM request; only a response is one.
#[test]
fn a_realtime_connection_record_is_no_request() {
    let record = |request_id: &str, connection_duration| {
        let mut rt = lk_agents_abi::metrics::testkit::realtime();
        rt.request_id = request_id.into();
        rt.connection_duration = connection_duration;
        AgentMetrics::RealtimeModel(rt)
    };
    let mut l = Ledger::default();
    l.observe(&record("", None));
    l.observe(&record("session_1", Some(30.0)));
    l.observe(&record("resp_1", None));
    assert_eq!(l.snapshot().requests, 1);
}

// Catches: a realtime connection's acquired record, which measures no usage, hiding the token
// breakdown of the responses after it, or the connection time a duplex model is billed by.
#[test]
fn a_realtime_connection_record_leaves_the_usage_after_it_known() {
    let record = |request_id: &str, tokens, connection_duration| {
        let mut rt = lk_agents_abi::metrics::testkit::realtime();
        (rt.request_id, rt.tokens) = (request_id.into(), tokens);
        rt.connection_duration = connection_duration;
        AgentMetrics::RealtimeModel(rt)
    };
    let acquired = record("", TokenUsage::default(), None);
    let audio = |n| TokenUsage { input_audio_tokens: Some(n), ..TokenUsage::default() };

    let mut realtime = Ledger::default();
    realtime.observe(&acquired);
    realtime.observe(&record("resp_1", audio(80), None));
    realtime.observe(&acquired);
    realtime.observe(&record("resp_2", audio(5), None));
    assert_eq!(realtime.snapshot().tokens.input_audio_tokens, Some(85));

    let mut duplex = Ledger::default();
    duplex.observe(&acquired);
    duplex.observe(&record("session_1", TokenUsage::default(), Some(30.0)));
    let u = duplex.snapshot();
    let [ModelUsage::Llm(llm)] = u.models.as_slice() else { panic!("{:?}", u.models) };
    assert_eq!(llm.connection_duration, Some(30.0));
}

// A recognition stream is one request from its open; each usage report adds its period's audio,
// and creates no request of its own.
#[test]
fn a_streams_usage_reports_add_to_its_one_request() {
    let report = |secs| {
        let mut stt = lk_agents_abi::metrics::testkit::stt();
        stt.audio_duration = Some(secs);
        AgentMetrics::Stt(stt)
    };
    let mut l = Ledger::default();
    l.start(1, ModelKind::Stt, "deepgram", "nova-3");
    assert_eq!((l.snapshot().requests, l.snapshot().unmeasured_requests), (1, 1));
    l.report_delta(1, &report(2.0));
    l.report_delta(1, &report(3.0));
    l.finish(1, true);
    l.settle();
    let u = l.snapshot();
    let [ModelUsage::Stt(stt)] = u.models.as_slice() else { panic!("{:?}", u.models) };
    assert_eq!((stt.requests, stt.audio_duration), (1, Some(5.0)));
    assert!(u.complete);
}

// A report that arrives after its stream ended still belongs to the stream's one request; it adds
// its audio, creates no request, and resolves a stream that ended unmeasured.
#[test]
fn a_late_stream_report_adds_to_the_ended_request() {
    let report = |secs| {
        let mut stt = lk_agents_abi::metrics::testkit::stt();
        stt.audio_duration = Some(secs);
        AgentMetrics::Stt(stt)
    };
    let mut l = Ledger::default();
    l.start(1, ModelKind::Stt, "deepgram", "nova-3");
    l.finish_stream(1);
    assert_eq!(l.snapshot().unmeasured_requests, 1);
    l.report_delta(1, &report(2.0));
    let u = l.snapshot();
    let [ModelUsage::Stt(stt)] = u.models.as_slice() else { panic!("{:?}", u.models) };
    assert_eq!((stt.requests, stt.unmeasured_requests, stt.audio_duration), (1, 0, Some(2.0)));
}
