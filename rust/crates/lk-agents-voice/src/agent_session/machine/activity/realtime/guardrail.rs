use super::{RealtimeReplyRole, Settled};
use crate::agent::{Source, Visibility};
use crate::agent_session::machine::activity::scheduling::SpeechKind;
use crate::agent_session::machine::activity::speech::SpeechSpec;
use crate::agent_session::{SpeechCall, VoiceDriver};
use crate::generation::ReplySource;
use lk_agents_abi::llm::realtime::{self as rt, RealtimeCommand};
use lk_agents_abi::{ChatMessage, Role, ToolChoice, Ts};

pub(crate) enum GuardedInput {
    Audio,
    Typed {
        text: String,
        instructions: Option<String>,
        allow_interruptions: Option<bool>,
        tool_choice: Option<ToolChoice>,
        call: Option<SpeechCall>,
    },
}

impl VoiceDriver {
    pub(crate) fn guardrail_replacement(&mut self, say: Option<String>) -> Option<String> {
        let text = say.filter(|s| !s.is_empty())?;
        if self.session.tts.is_none() && self.session.outputs.plays_audio() && !self.realtime_says()
        {
            log::warn!(target: lk_agents_abi::LOG_TARGET,
                "cannot speak the guardrail replacement without TTS or native say() support");
            return None;
        }
        Some(text)
    }

    pub(crate) fn abandon_realtime_input(&mut self, input: GuardedInput) {
        if let GuardedInput::Typed { call, .. } = input {
            self.answer_waiter(call, SpeechKind::GenerateReply, Settled::Ended);
        }
    }

    pub(crate) fn resume_realtime_input(
        &mut self,
        now: Ts,
        input: GuardedInput,
        action: Option<lk_agents_abi::voice::session_effects::GuardrailAction>,
    ) {
        if let Some(block) = action.as_ref().filter(|a| a.block) {
            let (call, allow_interruptions) = match input {
                GuardedInput::Typed { text, call, allow_interruptions, .. } => {
                    let user = ChatMessage::text(
                        self.session.ids.mint("item"),
                        Role::User,
                        &text,
                        self.step.wall(),
                    );
                    let item = user.into();
                    self.session.runs.record(&item);
                    self.commit_item(item, Source::UserTyped, Visibility::Both);
                    (call, allow_interruptions)
                }
                GuardedInput::Audio => {
                    self.rt_send(RealtimeCommand::ClearAudio(rt::ClearAudio {}));
                    (None, None)
                }
            };
            let mut say = self.guardrail_replacement(block.say.clone());
            if self.realtime_says()
                && let Some(text) = say.take()
            {
                self.realtime_say(now, text, allow_interruptions, true, call);
                return;
            }
            if call.is_some() || say.is_some() {
                let allow = allow_interruptions
                    .unwrap_or(self.session.config.effective.turn.interruption.enabled());
                self.start_speech(
                    now,
                    SpeechSpec {
                        host_speech: call.as_ref().map(|c| c.speech),
                        ..SpeechSpec::new(
                            SpeechKind::Say,
                            ReplySource::Text(say.unwrap_or_default()),
                            allow,
                        )
                    },
                );
                self.answer_speech(call);
            }
            return;
        }
        match input {
            GuardedInput::Audio => {
                self.realtime_checked_turn(now, action.as_ref(), None);
            }
            GuardedInput::Typed {
                text,
                mut instructions,
                allow_interruptions,
                mut tool_choice,
                call,
            } => {
                if let Some(steer) = action {
                    if let Some(extra) = steer.instructions {
                        instructions = Some(match instructions {
                            Some(base) => format!("{base}\n{extra}"),
                            None => extra,
                        });
                    }
                    tool_choice = steer.tool_choice.or(tool_choice);
                }
                self.realtime_reply(
                    now,
                    Some(text),
                    instructions,
                    allow_interruptions,
                    tool_choice,
                    call,
                    RealtimeReplyRole::VoiceRun,
                );
            }
        }
    }
}
