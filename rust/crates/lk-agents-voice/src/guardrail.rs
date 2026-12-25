//! Guardrail policy. No callback, task or provider handles live here.
use lk_agents_abi::errors::Invalid;
use lk_agents_abi::llm::decisions::{DecisionBatch, DecisionKind};
use lk_agents_abi::voice::guardrail::{GuardrailCheck, GuardrailHook, GuardrailUpdate};
use lk_agents_abi::voice::session_effects::GuardrailAction;
use lk_agents_core::llm::decisions::validate_questions;
use lk_agents_core::tokenize::sentences::{SentenceOptions, SentenceSplitter};

/// A silent block also ends the reply, including any follow-up from a tool.
pub struct SentenceBlock {
    pub say: Option<String>,
}

/// Registration order is the tie breaker, independent of completion order.
pub fn combine(
    verdicts: impl IntoIterator<Item = Option<GuardrailAction>>,
) -> Option<GuardrailAction> {
    let mut merged = GuardrailAction::default();
    let mut instructions = Vec::new();
    for action in verdicts.into_iter().flatten() {
        if action.block {
            return Some(action);
        }
        if let Some(text) = action.instructions.filter(|s| !s.is_empty()) {
            instructions.push(text);
        }
        for call in action.tool_calls {
            if let Some(previous) = merged.tool_calls.iter().find(|c| c.name == call.name) {
                if previous.arguments != call.arguments {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, tool=call.name.as_str(); "guardrail handlers called the same tool with different arguments, keeping the first");
                }
            } else {
                merged.tool_calls.push(call);
            }
        }
        if let Some(choice) = action.tool_choice
            && merged.tool_choice.get_or_insert(choice.clone()) != &choice
        {
            log::warn!(target: lk_agents_abi::LOG_TARGET, "guardrail handlers set different tool choices, keeping the first");
        }
    }
    if !instructions.is_empty() {
        merged.instructions = Some(instructions.join("\n"));
    }
    (merged.instructions.is_some() || merged.tool_choice.is_some() || !merged.tool_calls.is_empty())
        .then_some(merged)
}

/// A changed input or a re-enabled check cannot adopt an earlier evaluation.
#[derive(Clone)]
pub struct Check {
    pub config: GuardrailCheck,
    pub revision: u64,
}

impl Check {
    pub fn new(config: GuardrailCheck, kinds: &[DecisionKind]) -> Result<Self, Invalid> {
        if config.decisions.is_empty() {
            return Err(Invalid("a guardrail check needs at least one decision".into()));
        }
        validate_questions(&config.decisions, kinds)?;
        if std::time::Duration::try_from_secs_f64(config.timeout).is_err() {
            return Err(Invalid("guardrail timeout must be finite and non-negative".into()));
        }
        Ok(Self { config, revision: 0 })
    }

    pub fn update(
        &self,
        change: &GuardrailUpdate,
        kinds: &[DecisionKind],
    ) -> Result<Self, Invalid> {
        let mut config = self.config.clone();
        if let Some(questions) = &change.decisions {
            config.decisions = questions.clone();
        }
        if let Some(history) = change.history {
            config.history = history;
        }
        if let Some(enabled) = change.enabled {
            config.enabled = enabled;
        }
        if let Some(timeout) = change.timeout {
            config.timeout = timeout;
        }
        if let Some(block) = change.block_on_error {
            config.block_on_error = block;
        }
        let mut next = Self::new(config, kinds)?;
        next.revision = self.revision
            + u64::from(
                change.decisions.is_some() || change.history.is_some() || change.enabled.is_some(),
            );
        Ok(next)
    }

    pub fn failed(&self) -> Option<GuardrailAction> {
        (self.config.block_on_error && self.config.hook != GuardrailHook::AgentTurn)
            .then(|| GuardrailAction { block: true, ..Default::default() })
    }

    pub fn batch(&self, history: &str, input: &str) -> DecisionBatch {
        let text = if !self.config.history {
            input.to_owned()
        } else if self.config.hook == GuardrailHook::AgentTurn {
            history.to_owned()
        } else {
            let separator = if history.is_empty() { "" } else { "\n" };
            if self.config.hook == GuardrailHook::UserTurn {
                format!("{history}{separator}user: {input}")
            } else {
                let text = lk_agents_core::markup::split_expr_markup(input).0;
                if text.is_empty() {
                    history.to_owned()
                } else {
                    format!("{history}{separator}assistant: {text}")
                }
            }
        };
        DecisionBatch {
            input: text,
            decisions: self.config.decisions.clone(),
            audio: None,
            extra_headers: Default::default(),
        }
    }

    pub fn can_reuse(&self, revision: u64, previous: &str, current: &str) -> bool {
        self.revision == revision && previous.split_whitespace().eq(current.split_whitespace())
    }
}

/// Keep even short sentences separate. A flush delimits speech, not the checked prefix.
#[derive(Default)]
pub struct Sentences {
    splitter: SentenceSplitter,
    pending: String,
    prefix: String,
}

pub struct Sentence {
    pub text: String,
    pub check: Option<String>,
}

impl Sentences {
    pub fn push(&mut self, delta: &str) -> Vec<Sentence> {
        self.pending.push_str(delta);
        let options = SentenceOptions { min_words: 1, retain_format: true, ..Default::default() };
        let mut parts: Vec<String> = Vec::new();
        for part in self.splitter.sentences(&self.pending, &options) {
            // An initialism may arrive over several deltas ("Okay. U" then ".S.").
            let bytes = part.text.trim_start().as_bytes();
            if let Some(last) = parts.last_mut()
                && last.trim_end().ends_with('.')
                && matches!(bytes, [b'A'..=b'Z', b'.', b'A'..=b'Z', b'.', ..])
            {
                last.push_str(&part.text);
            } else {
                parts.push(part.text);
            }
        }
        if parts.iter().map(String::len).sum::<usize>() != self.pending.len() {
            if !delta.is_empty() {
                return Vec::new();
            }
            parts = vec![self.pending.clone()];
        }
        if !delta.is_empty() {
            let last = parts.pop().unwrap_or_default();
            if last.split_whitespace().take(2).count() < 2
                && parts.last().is_some_and(|s| s.trim_end().ends_with('.'))
            {
                parts.pop();
            }
        }
        self.pending.drain(..parts.iter().map(String::len).sum::<usize>());
        parts
            .into_iter()
            .map(|text| {
                self.prefix.push_str(&text);
                let check = (!text.trim().is_empty()).then(|| self.prefix.clone());
                Sentence { text, check }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lk_agents_abi::{FunctionToolCall, ToolChoice};

    #[test]
    fn first_block_overrides_every_steer() {
        let block = |s: &str| {
            Some(GuardrailAction { block: true, say: Some(s.to_owned()), ..Default::default() })
        };
        let steer = Some(GuardrailAction { instructions: Some("a".into()), ..Default::default() });
        assert_eq!(combine([None, steer, block("first"), block("second")]), block("first"));
        assert_eq!(combine([None, None]), None);
    }

    #[test]
    fn keep_the_first_choice_and_arguments_but_apply_all_instructions() {
        let steer = |name: &str, value: &str| {
            Some(GuardrailAction {
                instructions: Some(name.to_owned()),
                tool_choice: Some(ToolChoice::Named(name.to_owned())),
                tool_calls: vec![FunctionToolCall {
                    name: "lookup".into(),
                    arguments: value.into(),
                    call_id: name.to_owned(),
                    extra: None,
                }],
                ..Default::default()
            })
        };
        let combined =
            combine([steer("first", "{}"), None, steer("second", r#"{"id":1}"#)]).unwrap();
        assert_eq!(combined.instructions.as_deref(), Some("first\nsecond"));
        assert_eq!(combined.tool_choice, Some(ToolChoice::Named("first".into())));
        assert_eq!(combined.tool_calls.len(), 1);
        assert_eq!(combined.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn checks_do_not_wait_for_the_next_unspaced_sentence() {
        let mut sentences = Sentences::default();
        let parts = sentences.push("你好！LiveKit是一个平台。今天");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1].check.as_deref(), Some("你好！LiveKit是一个平台。"));
    }

    #[test]
    fn a_later_unsettled_boundary_does_not_hold_a_complete_sentence() {
        let mut sentences = Sentences::default();
        let parts = sentences.push("Stop! Okay. U");
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].text, "Stop!");
        let parts: Vec<_> = sentences
            .push(".S. refunds are not permitted.")
            .into_iter()
            .chain(sentences.push(""))
            .collect();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].check.as_deref(), Some("Stop! Okay. U.S. refunds are not permitted."));
    }
}
