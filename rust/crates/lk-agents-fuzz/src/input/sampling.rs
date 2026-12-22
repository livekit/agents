use super::*;
use crate::record::Sink;

// These are boundary probes for the uniform/stray search, not distributions of user behavior.
// Conversation actors use API defaults, concrete workflows, measured provider timing and elapsed
// media time directly. No field inherits a numeric distribution from its unit type.

pub const COMMIT_TIMEOUT_MS: u64 = 2_000;
pub const STT_FLUSH_MS: u64 = 2_000;
pub const DTMF_TIMEOUT_MS: u64 = 4_000;
pub const AUDIO_FRAME_MS: u64 = 10;

fn deadline(s: &mut Sampler<'_>, default: u64) -> Option<Millis> {
    Some(Millis(*s.pick(&[default, 0, 1, default.saturating_sub(1), default + 1])))
}

pub(super) fn transcript_timeout(s: &mut Sampler<'_>) -> Option<Millis> {
    deadline(s, COMMIT_TIMEOUT_MS)
}
pub(super) fn stt_flush(s: &mut Sampler<'_>) -> Option<Millis> {
    deadline(s, STT_FLUSH_MS)
}
pub(super) fn ivr_silence(s: &mut Sampler<'_>) -> Option<Millis> {
    deadline(s, lk_agents_voice::ivr::IVR_MAX_SILENCE.as_millis() as u64)
}
pub(super) fn dtmf_timeout(s: &mut Sampler<'_>) -> Option<Millis> {
    deadline(s, DTMF_TIMEOUT_MS)
}
pub(super) fn filler_delay(s: &mut Sampler<'_>) -> Option<Millis> {
    // with_filler defaults to no delay; one tick and one slow tool's lifetime probe its dwell.
    Some(Millis(*s.pick(&[0, AUDIO_FRAME_MS, 5_000])))
}
pub(super) fn filler_interval(s: &mut Sampler<'_>) -> Option<Option<Millis>> {
    // Default: no repeat. The other cases deliberately probe immediate and per-tool repetition.
    Some(*s.pick(&[None, Some(Millis(0)), Some(Millis(5_000))]))
}
pub(super) fn audio_chunks(s: &mut Sampler<'_>) -> Option<Count> {
    // Empty input, one 10 ms frame, or the conversation actor's 100 ms microphone batch.
    Some(Count(*s.pick(&[0, 1, 10])))
}
pub(super) fn video_frames(s: &mut Sampler<'_>) -> Option<Count> {
    // A camera callback provides one frame; empty and paired ready frames are explicit probes.
    Some(Count(*s.pick(&[1, 0, 2])))
}
pub(super) fn clock_tick(s: &mut Sampler<'_>) -> Option<Millis> {
    // Race at the same instant or allow one audio frame to pass. Longer waits target armed timers.
    Some(Millis(*s.pick(&[0, AUDIO_FRAME_MS])))
}
pub(super) fn vad_start(_: &mut Sampler<'_>) -> Option<Millis> {
    Some(Millis(AUDIO_FRAME_MS))
}
pub(super) fn vad_end(_: &mut Sampler<'_>) -> Option<Millis> {
    // This edge starts a silence; subsequent inference ticks report its growing duration.
    Some(Millis(0))
}
pub(super) fn vad_duration(s: &mut Sampler<'_>, vad: Ref<Vad>, speaking: bool) -> Option<Millis> {
    let now = s.record.now().at_ms;
    let previous = s.record.applied().iter().rev().find_map(|a| {
        if !a.accepted {
            return None;
        }
        match a.input {
            Input::VadInference { vad: v, speaking, duration, .. } if v == vad => {
                Some((speaking, a.at.at_ms.saturating_sub(duration.0)))
            }
            Input::VadStart { vad: v, speech_ms } if v == vad => {
                Some((true, a.at.at_ms.saturating_sub(speech_ms.0)))
            }
            Input::VadEnd { vad: v, silence_ms } if v == vad => {
                Some((false, a.at.at_ms.saturating_sub(silence_ms.0)))
            }
            _ => None,
        }
    });
    let onset = previous.filter(|(state, _)| *state == speaking).map_or(now, |(_, at)| at);
    Some(Millis(now.saturating_sub(onset)))
}
pub(super) fn vad_confidence(_: &mut Sampler<'_>, speaking: bool) -> Option<Confidence> {
    Some(Confidence(if speaking { 100 } else { 0 }))
}
pub(super) fn playout_progress(s: &mut Sampler<'_>, segment: Ref<Segment>) -> Option<Millis> {
    let started = s.record.sink().iter().find_map(|(at, sink)| match sink {
        Sink::Started { segment: nth, accepted: true } if *nth == segment.nth => Some(at.at_ms),
        _ => None,
    })?;
    let length = s.record.sink().iter().rev().find_map(|(_, sink)| match sink {
        Sink::Flush { segment: nth, ms, .. } if *nth == segment.nth => Some(*ms),
        _ => None,
    })?;
    let reported: u64 = s
        .record
        .applied()
        .iter()
        .filter(|a| a.accepted)
        .filter_map(|a| match a.input {
            Input::PlayoutProgressed { segment: nth, ms } if nth == segment => Some(ms.0),
            _ => None,
        })
        .sum();
    let elapsed = s.record.now().at_ms.saturating_sub(started).min(length);
    (elapsed > reported).then_some(Millis(elapsed.saturating_sub(reported)))
}
pub(super) fn override_index(s: &mut Sampler<'_>) -> Option<Count> {
    let mut num_layers = 0usize;
    for a in s.record.applied().iter().filter(|a| a.accepted) {
        match a.input {
            Input::Override { .. } => num_layers += 1,
            Input::ReleaseOverride { .. } => num_layers = num_layers.saturating_sub(1),
            _ => {}
        }
    }
    (num_layers > 0).then(|| Count(s.index(num_layers) as u32))
}
pub(super) fn dtmf_length(s: &mut Sampler<'_>) -> Option<Count> {
    let entry = s.pick(DTMF_ENTRIES);
    Some(Count(entry.keys.len() as u32))
}
pub(super) fn toolset(s: &mut Sampler<'_>) -> Option<Vec<String>> {
    let names = *s.pick(tools::TOOL_SETS);
    Some(names.iter().map(|name| (*name).to_owned()).collect())
}
pub(super) fn tool_name(s: &mut Sampler<'_>, chat: Ref<Chat>) -> Option<String> {
    let resource = s.record.resource(Kind::Chat, chat.nth)?;
    let crate::record::Detail::Chat { tools, .. } = resource.detail() else {
        return None;
    };
    if tools.is_empty() {
        return Some("unknown_tool".into());
    }
    let tools = tools.clone();
    Some(s.pick(&tools).clone())
}
pub(super) fn tool_args(s: &mut Sampler<'_>, name: &str) -> Option<ToolArgs> {
    // Fixture-valid calls and explicit malformed calls are independent adversarial choices.
    if s.chance(80)
        && let Some(args) = tools::arguments(name, s.rng)
    {
        return Some(args);
    }
    ToolArgs::make(s)
}

pub(super) fn agent_name(s: &mut Sampler<'_>) -> Option<String> {
    Some(s.pick(AGENT_NAMES).to_string())
}
pub(super) fn keyterms(s: &mut Sampler<'_>) -> Option<Vec<String>> {
    Some(s.pick(KEYTERM_SETS).iter().map(|term| (*term).to_owned()).collect())
}
pub(super) fn history_roles(s: &mut Sampler<'_>) -> Option<Vec<Role>> {
    // Empty history, a completed exchange, or an exchange preceded by system instructions.
    let histories: &[&[Role]] =
        &[&[], &[Role::User, Role::Assistant], &[Role::System, Role::User, Role::Assistant]];
    Some(s.pick(histories).to_vec())
}

pub(super) fn instructions(s: &mut Sampler<'_>) -> Option<AgentText> {
    Some(AgentText(s.pick(INSTRUCTIONS).to_string()))
}
pub(super) fn reply_instructions(s: &mut Sampler<'_>) -> Option<Option<AgentText>> {
    if s.chance(50) { instructions(s).map(Some) } else { Some(None) }
}
