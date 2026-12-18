use std::time::{Duration, SystemTime, UNIX_EPOCH};

mod proto {
    pub use livekit_protocol::agent::*;
    pub use pbjson_types::Timestamp;
}
use crate::errors::Invalid;
use crate::{ChatContent, ChatItem, ChatMessage, Extra, MetricsReport, Role};
use serde_json::Value;

pub fn encode_timestamp(t: SystemTime) -> proto::Timestamp {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    proto::Timestamp { seconds: d.as_secs() as i64, nanos: d.subsec_nanos() as i32 }
}

/// The nanoseconds nearest `t` that decode to `t` exactly: decoding adds them to the seconds in
/// floating point, so the plain nearest one can land on a neighbouring value. Every epoch time
/// round-trips, so an unchanged item re-encodes to the same row.
pub fn encode_epoch_secs(t: f64) -> proto::Timestamp {
    let whole = t.floor();
    let nearest = ((t - whole) * 1e9).round() as i64;
    let stamp = |nanos: i64| proto::Timestamp {
        seconds: whole as i64 + nanos.div_euclid(1_000_000_000),
        nanos: nanos.rem_euclid(1_000_000_000) as i32,
    };
    [0, -1, 1, -2, 2]
        .into_iter()
        .map(|offset| stamp(nearest + offset))
        .find(|stamp| metric_seconds(Some(*stamp)) == Some(t))
        .unwrap_or_else(|| stamp(nearest))
}

/// `ROLES` (`_proto.py:30`). Total, so there is no default arm to get wrong.
pub fn encode_role(role: Role) -> proto::ChatRole {
    match role {
        Role::Developer => proto::ChatRole::Developer,
        Role::System => proto::ChatRole::System,
        Role::User => proto::ChatRole::User,
        Role::Assistant => proto::ChatRole::Assistant,
    }
}

/// The message metrics the protocol's report declares no field for, and a call's group: kept in
/// the item's `extra` under these keys, so a stored item reads back as written.
const METRICS_EXTRA: &str = "lk.metrics";
const GROUP_EXTRA: &str = "lk.group_id";

/// The metrics [`encode_metrics`] cannot carry, as `extra`'s JSON text; `None` when all are absent.
fn extra_metrics(m: &MetricsReport) -> Option<String> {
    let metadata = |m: &Option<super::MetricsMetadata>| {
        m.as_ref().map(
            |m| serde_json::json!({"model_name": m.model_name, "model_provider": m.model_provider}),
        )
    };
    let fields = [
        ("playback_latency", m.playback_latency.map(Value::from)),
        ("provider_request_ids", m.provider_request_ids.clone().map(Value::from)),
        ("llm_metadata", metadata(&m.llm_metadata)),
        ("tts_metadata", metadata(&m.tts_metadata)),
        ("stt_metadata", metadata(&m.stt_metadata)),
    ];
    let present: serde_json::Map<String, Value> =
        fields.into_iter().filter_map(|(name, value)| Some((name.to_owned(), value?))).collect();
    (!present.is_empty()).then(|| Value::Object(present).to_string())
}

/// [`extra_metrics`]'s fields back onto `metrics`.
fn restore_metrics(metrics: &mut MetricsReport, text: &str) {
    let Ok(Value::Object(fields)) = serde_json::from_str::<Value>(text) else { return };
    let metadata = |name: &str| {
        fields.get(name).map(|m| super::MetricsMetadata {
            model_name: m["model_name"].as_str().map(str::to_owned),
            model_provider: m["model_provider"].as_str().map(str::to_owned),
        })
    };
    metrics.playback_latency = fields.get("playback_latency").and_then(Value::as_f64);
    metrics.provider_request_ids = fields
        .get("provider_request_ids")
        .and_then(|ids| ids.as_array()?.iter().map(|id| id.as_str().map(str::to_owned)).collect());
    metrics.llm_metadata = metadata("llm_metadata");
    metrics.tts_metadata = metadata("tts_metadata");
    metrics.stt_metadata = metadata("stt_metadata");
}

/// `encode_metrics` (`_proto.py:76`). Ten of fifteen fields survive; the rest ride `extra`.
pub fn encode_metrics(m: &MetricsReport) -> proto::MetricsReport {
    proto::MetricsReport {
        started_speaking_at: m.started_speaking_at.map(encode_epoch_secs),
        stopped_speaking_at: m.stopped_speaking_at.map(encode_epoch_secs),
        transcription_delay: m.transcription_delay,
        end_of_turn_delay: m.end_of_turn_delay,
        on_user_turn_completed_delay: m.on_user_turn_completed_delay,
        llm_node_ttft: m.llm_node_ttft,
        tts_node_ttfb: m.tts_node_ttfb,
        e2e_latency: m.e2e_latency,
        llm_node_tps: m.llm_node_tps,
        llm_node_ttfs: m.llm_node_ttfs,
        // dropped: the proto declares none of the metadata fields.
    }
}

/// Each value as its JSON text, a string included (`"text"` in quotes), so a string that looks
/// like JSON reads back a string.
fn encode_extra(extra: &Extra) -> impl Iterator<Item = (String, String)> + '_ {
    extra.iter().map(|(k, v)| (k.clone(), v.to_string()))
}

/// `encode_chat_item` (`_proto.py:80`).
pub fn encode_chat_item(item: &ChatItem) -> proto::chat_context::ChatItem {
    use proto::chat_context::chat_item::Item;
    let inner = match item {
        ChatItem::Message(m) => Item::Message(encode_chat_message(m)),
        ChatItem::FunctionCall(f) => Item::FunctionCall(proto::FunctionCall {
            id: f.id.clone(),
            call_id: f.call_id.clone(),
            arguments: f.arguments.clone(),
            name: f.name.clone(),
            created_at: Some(encode_timestamp(f.created_at)),
            extra: encode_extra(&f.extra)
                .chain(f.group_id.clone().map(|group| (GROUP_EXTRA.to_owned(), group)))
                .collect(),
        }),
        ChatItem::FunctionCallOutput(f) => Item::FunctionCallOutput(proto::FunctionCallOutput {
            id: f.id.clone(),
            name: f.name.clone(),
            call_id: f.call_id.clone(),
            output: f.output.clone(),
            is_error: f.is_error,
            created_at: Some(encode_timestamp(f.created_at)),
            // dropped: reply_required
        }),
        ChatItem::AgentHandoff(h) => Item::AgentHandoff(proto::AgentHandoff {
            id: h.id.clone(),
            old_agent_id: h.old_agent_id.clone(),
            new_agent_id: h.new_agent_id.clone(),
            created_at: Some(encode_timestamp(h.created_at)),
        }),
        // An empty instructions string is absent, as in the reference (proto3 would tell them apart).
        ChatItem::AgentConfigUpdate(c) => Item::AgentConfigUpdate(proto::AgentConfigUpdate {
            id: c.id.clone(),
            instructions: c.instructions.clone().filter(|s| !s.is_empty()),
            tools_added: c.tools_added.clone().unwrap_or_default(),
            tools_removed: c.tools_removed.clone().unwrap_or_default(),
            created_at: Some(encode_timestamp(c.created_at)),
        }),
    };
    proto::chat_context::ChatItem { item: Some(inner) }
}

fn encode_chat_message(m: &ChatMessage) -> proto::ChatMessage {
    use proto::chat_message::{ChatContent as PbContent, chat_content::Payload};
    proto::ChatMessage {
        id: m.id.clone(),
        role: encode_role(m.role) as i32,
        // Image and audio content are filtered out, not rendered.
        content: m
            .content
            .iter()
            .filter_map(|c| match c {
                ChatContent::Text(t) => Some(PbContent { payload: Some(Payload::Text(t.clone())) }),
                ChatContent::Image(_) | ChatContent::Audio(_) => None,
            })
            .collect(),
        interrupted: m.interrupted,
        transcript_confidence: m.transcript_confidence,
        extra: encode_extra(&m.extra)
            .chain(extra_metrics(&m.metrics).map(|metrics| (METRICS_EXTRA.to_owned(), metrics)))
            .collect(),
        metrics: Some(encode_metrics(&m.metrics)),
        created_at: Some(encode_timestamp(m.created_at)),
    }
}

fn time(at: Option<pbjson_types::Timestamp>) -> Result<SystemTime, Invalid> {
    let at = at.unwrap_or_default();
    if !(0..1_000_000_000).contains(&at.nanos) {
        return Err(Invalid("invalid chat timestamp nanoseconds".into()));
    }
    let base = if at.seconds >= 0 {
        UNIX_EPOCH.checked_add(Duration::from_secs(at.seconds as u64))
    } else {
        UNIX_EPOCH.checked_sub(Duration::from_secs(at.seconds.unsigned_abs()))
    };
    base.and_then(|base| base.checked_add(Duration::from_nanos(at.nanos as u64)))
        .ok_or_else(|| Invalid("chat timestamp out of range".into()))
}

/// [`encode_extra`]'s JSON text; a value that is not JSON is a string, as rows written before
/// it stored a string raw.
fn native_extra(
    values: impl IntoIterator<Item = (String, String)>,
) -> serde_json::Map<String, Value> {
    // Protocol maps have no iteration order. Establish one before entering decision state,
    // including when serde_json preserves insertion order for host-facing objects.
    values
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>()
        .into_iter()
        .map(|(key, value)| {
            let decoded = serde_json::from_str(&value).unwrap_or(Value::String(value));
            (key, decoded)
        })
        .collect()
}

fn metric_seconds(at: Option<pbjson_types::Timestamp>) -> Option<f64> {
    at.and_then(|at| time(Some(at)).ok())
        .and_then(|at| at.duration_since(UNIX_EPOCH).ok())
        .map(|at| at.as_secs_f64())
}

pub fn decode_chat_item(item: proto::chat_context::ChatItem) -> Result<ChatItem, Invalid> {
    use proto::chat_context::chat_item::Item;
    Ok(match item.item.ok_or_else(|| Invalid("empty chat item".into()))? {
        Item::Message(message) => {
            let role = match proto::ChatRole::try_from(message.role) {
                Ok(proto::ChatRole::Developer) => Role::Developer,
                Ok(proto::ChatRole::System) => Role::System,
                Ok(proto::ChatRole::User) => Role::User,
                Ok(proto::ChatRole::Assistant) => Role::Assistant,
                _ => return Err(Invalid("unknown chat role".into())),
            };
            let content = message
                .content
                .into_iter()
                .filter_map(|content| content.payload)
                .map(|content| match content {
                    proto::chat_message::chat_content::Payload::Text(text) => {
                        ChatContent::Text(text)
                    }
                })
                .collect();
            use crate::MetricsReport;
            let metrics = message.metrics.unwrap_or_default();
            let mut extra = message.extra;
            let more_metrics = extra.remove(METRICS_EXTRA);
            let mut message = ChatMessage {
                id: message.id,
                role,
                content,
                interrupted: message.interrupted,
                transcript_confidence: message.transcript_confidence,
                extra: native_extra(extra),
                created_at: time(message.created_at)?,
                metrics: MetricsReport {
                    started_speaking_at: metric_seconds(metrics.started_speaking_at),
                    stopped_speaking_at: metric_seconds(metrics.stopped_speaking_at),
                    transcription_delay: metrics.transcription_delay,
                    end_of_turn_delay: metrics.end_of_turn_delay,
                    on_user_turn_completed_delay: metrics.on_user_turn_completed_delay,
                    llm_node_ttft: metrics.llm_node_ttft,
                    tts_node_ttfb: metrics.tts_node_ttfb,
                    e2e_latency: metrics.e2e_latency,
                    llm_node_tps: metrics.llm_node_tps,
                    llm_node_ttfs: metrics.llm_node_ttfs,
                    ..Default::default()
                },
            };
            if let Some(text) = more_metrics {
                restore_metrics(&mut message.metrics, &text);
            }
            ChatItem::Message(message)
        }
        Item::FunctionCall(mut call) => {
            let group_id = call.extra.remove(GROUP_EXTRA);
            ChatItem::FunctionCall(crate::FunctionCall {
                id: call.id,
                call_id: call.call_id,
                arguments: call.arguments,
                name: call.name,
                created_at: time(call.created_at)?,
                extra: native_extra(call.extra),
                group_id,
            })
        }
        Item::FunctionCallOutput(output) => {
            ChatItem::FunctionCallOutput(crate::FunctionCallOutput {
                id: output.id,
                name: output.name,
                call_id: output.call_id,
                output: output.output,
                is_error: output.is_error,
                created_at: time(output.created_at)?,
                reply_required: true,
            })
        }
        Item::AgentHandoff(handoff) => ChatItem::AgentHandoff(crate::AgentHandoffItem {
            id: handoff.id,
            old_agent_id: handoff.old_agent_id,
            new_agent_id: handoff.new_agent_id,
            created_at: time(handoff.created_at)?,
        }),
        Item::AgentConfigUpdate(update) => ChatItem::AgentConfigUpdate(crate::AgentConfigUpdate {
            id: update.id,
            instructions: update.instructions,
            tools_added: Some(update.tools_added),
            tools_removed: Some(update.tools_removed),
            created_at: time(update.created_at)?,
            tools: None,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_metadata_has_one_order_regardless_of_protocol_map_iteration() {
        let first = native_extra([("z".into(), "1".into()), ("a".into(), "2".into())]);
        let second = native_extra([("a".into(), "2".into()), ("z".into(), "1".into())]);
        assert_eq!(first.keys().collect::<Vec<_>>(), second.keys().collect::<Vec<_>>());
    }

    /// Decision 117 (Q29): `extra` crosses the proto losslessly; a raw string an earlier row
    /// stored still reads as it did.
    #[test]
    fn extra_keeps_a_string_that_looks_like_json_a_string() {
        let extra: Extra = serde_json::from_value(serde_json::json!({
            "json_like": "{\"a\": 1}", "number_like": "42", "text": "asked",
            "object": {"a": 1}, "number": 42,
        }))
        .unwrap();
        let encoded: Vec<(String, String)> = encode_extra(&extra).collect();
        assert_eq!(native_extra(encoded), extra);
        let old = [("text".to_owned(), "asked".to_owned()), ("n".to_owned(), "42".to_owned())];
        assert_eq!(
            native_extra(old),
            serde_json::json!({"text": "asked", "n": 42}).as_object().unwrap().clone()
        );
    }

    /// A stored speaking time decodes to the value encoded. Truncating `t * 1e9` lost up to a
    /// nanosecond, so each re-encode of an unchanged item moved its time and rewrote its row.
    #[test]
    fn epoch_seconds_decode_to_the_value_encoded() {
        for start in [1_797_226_639.417_412_5_f64, 1_797_226_944.592_172_1, 1_700_000_000.0] {
            let mut t = start;
            for _ in 0..100_000 {
                assert_eq!(metric_seconds(Some(encode_epoch_secs(t))), Some(t), "{t}");
                t = f64::from_bits(t.to_bits() + 1);
            }
        }
        let small = metric_seconds(Some(encode_epoch_secs(0.123_456_789_123))).unwrap();
        assert_eq!(metric_seconds(Some(encode_epoch_secs(small))), Some(small));
    }

    /// Every chat item variant crosses the proto with all of its fields.
    /// https://github.com/livekit/agents/pull/6756 https://github.com/livekit/agents/pull/5824
    /// https://github.com/livekit/agents/pull/2128 https://github.com/livekit/agents/pull/4160
    #[test]
    fn all_chat_variants_roundtrip_every_field() {
        use crate::{AgentConfigUpdate, AgentHandoffItem, FunctionCall, FunctionCallOutput};
        let at = UNIX_EPOCH + Duration::new(1_700_000_000, 123_456_000);
        let extra: Extra = serde_json::from_value(serde_json::json!({"k": {"a": 1}})).unwrap();
        let mut spoken = ChatMessage::text("m1", Role::Assistant, "half a sent", at);
        spoken.interrupted = true;
        spoken.transcript_confidence = Some(0.25);
        spoken.extra = extra.clone();
        spoken.metrics = MetricsReport {
            started_speaking_at: Some(1_700_000_000.5),
            stopped_speaking_at: Some(1_700_000_002.5),
            transcription_delay: Some(0.1),
            end_of_turn_delay: Some(0.2),
            on_user_turn_completed_delay: Some(0.3),
            llm_node_ttft: Some(0.4),
            tts_node_ttfb: Some(0.5),
            e2e_latency: Some(0.6),
            llm_node_tps: Some(42.0),
            llm_node_ttfs: Some(0.7),
            playback_latency: Some(0.8),
            provider_request_ids: Some(vec!["req_1".into()]),
            llm_metadata: Some(super::super::MetricsMetadata {
                model_name: Some("gpt".into()),
                model_provider: None,
            }),
            stt_metadata: Some(super::super::MetricsMetadata {
                model_name: Some("nova".into()),
                model_provider: Some("deepgram".into()),
            }),
            ..Default::default()
        };
        let mut failed = FunctionCallOutput::new("o1", "c1", "boom", true, at);
        failed.name = "lookup".into();
        let items: Vec<ChatItem> = vec![
            spoken.into(),
            ChatMessage::text("m2", Role::User, "plain", at).into(),
            ChatMessage::text("m3", Role::Developer, "rules", at).into(),
            FunctionCall {
                id: "f1".into(),
                call_id: "c1".into(),
                arguments: r#"{"q":1}"#.into(),
                name: "lookup".into(),
                created_at: at,
                extra,
                group_id: Some("parallel".into()),
            }
            .into(),
            failed.into(),
            AgentHandoffItem {
                id: "h1".into(),
                old_agent_id: None,
                new_agent_id: "desk".into(),
                created_at: at,
            }
            .into(),
            AgentHandoffItem {
                id: "h2".into(),
                old_agent_id: Some("desk".into()),
                new_agent_id: "office".into(),
                created_at: at,
            }
            .into(),
            AgentConfigUpdate {
                id: "u1".into(),
                instructions: Some("be brief".into()),
                tools_added: Some(vec!["a".into()]),
                tools_removed: Some(vec!["b".into(), "c".into()]),
                created_at: at,
                tools: None,
            }
            .into(),
            AgentConfigUpdate {
                id: "u2".into(),
                instructions: None,
                tools_added: Some(Vec::new()),
                tools_removed: Some(Vec::new()),
                created_at: at,
                tools: None,
            }
            .into(),
        ];
        for item in items {
            let back = decode_chat_item(encode_chat_item(&item)).unwrap();
            assert_eq!(back.kind(), item.kind(), "{}", item.id());
            assert_eq!(back, item);
        }
    }
}
