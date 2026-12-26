use crate::markup::ChatMessageExt;
use indexmap::IndexMap;
use lk_agents_abi::errors::{ApiError, ErrorKind, Invalid, ProviderError};
use lk_agents_abi::llm::decisions::{
    ChoiceResult, Decision, DecisionBatch, DecisionCapabilities, DecisionKind, DecisionResponse,
    DecisionResult, DecisionTools, ProbabilityResult, ScoreResult,
};
use lk_agents_abi::{ChatItem, Extra, Role};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub struct Decisions;

pub fn fallback_capabilities(
    models: Vec<DecisionCapabilities>,
) -> Result<DecisionCapabilities, Invalid> {
    let Some((first, rest)) = models.split_first() else {
        return Err(Invalid("at least one decision model must be provided".into()));
    };
    if models.iter().any(|m| !m.input_modalities.iter().any(|v| v == "text")) {
        return Err(Invalid("every decision model must take text input".into()));
    }
    let kinds: Vec<_> = first
        .decision_kinds
        .iter()
        .copied()
        .filter(|kind| rest.iter().all(|m| m.decision_kinds.contains(kind)))
        .collect();
    if kinds.is_empty() {
        return Err(Invalid("the decision models share no decision kind".into()));
    }
    Ok(DecisionCapabilities { decision_kinds: kinds, input_modalities: vec!["text".into()] })
}

impl DecisionTools for Decisions {
    fn decision_transcript(items: Vec<ChatItem>, include_context_events: bool) -> String {
        transcript(&items, include_context_events)
    }

    fn decision_input(
        capabilities: DecisionCapabilities,
        has_input: bool,
        audio: bool,
    ) -> Result<(), Invalid> {
        let supports = |name: &str| capabilities.input_modalities.iter().any(|v| v == name);
        match (audio, has_input) {
            (true, _) if !supports("audio") => {
                Err(Invalid("decision model does not support audio input".into()))
            }
            (false, _) if !supports("text") => {
                Err(Invalid("decision model requires audio: pass evaluate(audio=...)".into()))
            }
            (false, false) => Err(Invalid("decision input is required without audio".into())),
            _ => Ok(()),
        }
    }

    fn decision_question(definition: Decision) -> Extra {
        encode(&definition)
    }

    fn decision_answers(answers: Extra, invalid: String) -> DecisionResponse {
        decode(answers, &invalid)
    }
}

/// The input shared by every provider, eager check and recovery probe.
pub fn transcript(items: &[ChatItem], context: bool) -> String {
    let mut lines = Vec::new();
    for item in items {
        match item {
            ChatItem::Message(m) if matches!(m.role, Role::User | Role::Assistant) => {
                if let Some(text) = m.text_content().filter(|s| !s.is_empty()) {
                    let suffix = if context && m.interrupted { " [interrupted]" } else { "" };
                    lines.push(format!("{}: {text}{suffix}", m.role.as_str()));
                }
            }
            ChatItem::FunctionCall(f) if context => {
                lines.push(format!("[function call: {}({})]", f.name, f.arguments))
            }
            ChatItem::FunctionCallOutput(f) if context => {
                let label = if f.is_error { "error" } else { "output" };
                lines.push(format!("[function {label}: {}]", f.output));
            }
            ChatItem::AgentHandoff(h) if context => lines.push(format!(
                "[agent handoff: {} -> {}]",
                h.old_agent_id.as_deref().unwrap_or("None"),
                h.new_agent_id
            )),
            _ => {}
        }
    }
    lines.join("\n")
}

/// System One questions retain the application order of choice labels.
pub fn encode(definition: &Decision) -> Extra {
    let mut question = Extra::new();
    let (prompt, kind) = match definition {
        Decision::Probability(p) => (&p.prompt, "noul"),
        Decision::Choice(c) => {
            question.insert("criteria".into(), json!(c.options));
            (&c.prompt, "choice")
        }
        Decision::Score(s) => {
            question.insert("criteria".into(), json!(s.levels));
            (&s.prompt, "score")
        }
    };
    question.insert("type".into(), json!(kind));
    question.insert("instructions".into(), json!(prompt));
    question
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Answer {
    Noul { noul: f64 },
    Choice { choice: String, probabilities: IndexMap<String, f64>, confidence: Option<f64> },
    Score { score: f64, probabilities: Value, confidence: Option<f64>, legend: Value },
    Refusal,
}

fn confidence(value: Option<f64>) -> Extra {
    [("confidence".to_owned(), json!(value))].into_iter().collect()
}

fn probability(p: &f64) -> bool {
    (0.0..=1.0).contains(p)
}

fn decode_one(raw: Value, invalid: &str) -> Result<DecisionResult, &str> {
    Ok(match serde_json::from_value::<Answer>(raw).map_err(|_| invalid)? {
        Answer::Noul { noul } if probability(&noul) => {
            DecisionResult::Probability(ProbabilityResult {
                value: noul,
                provider_data: Extra::new(),
            })
        }
        Answer::Choice { choice, probabilities, confidence: level }
            if probabilities.values().all(probability) =>
        {
            DecisionResult::Choice(ChoiceResult {
                value: choice,
                probabilities: Some(probabilities),
                provider_data: confidence(level),
            })
        }
        Answer::Score { score, probabilities, confidence: level, legend } if score >= 0.0 => {
            // Serde buffers internally tagged enums. Decode numeric JSON object keys
            // from the values themselves so the JSON key deserializer sees them.
            let probabilities: BTreeMap<i64, f64> =
                serde_json::from_value(probabilities).map_err(|_| invalid)?;
            if !probabilities.values().all(probability) {
                return Err(invalid);
            }
            let levels: Vec<String> = if legend.is_array() {
                serde_json::from_value(legend).map_err(|_| invalid)?
            } else {
                let map: BTreeMap<i64, String> =
                    serde_json::from_value(legend).map_err(|_| invalid)?;
                if !map.keys().eq(probabilities.keys()) {
                    return Err("score legend does not match distribution");
                }
                map.into_values().collect()
            };
            if !probabilities.keys().copied().eq(0..levels.len() as i64) {
                return Err("score legend does not match distribution");
            }
            DecisionResult::Score(ScoreResult {
                value: score,
                probabilities,
                levels,
                provider_data: confidence(level),
            })
        }
        Answer::Refusal => return Err("the model declined this decision"),
        _ => return Err(invalid),
    })
}

pub fn decode(answers: Extra, invalid: &str) -> DecisionResponse {
    let mut response = DecisionResponse::default();
    for (name, raw) in answers {
        match decode_one(raw, invalid) {
            Ok(answer) => {
                response.results.insert(name, answer);
            }
            Err(reason) => {
                response.errors.insert(name, reason.to_owned());
            }
        }
    }
    response
}

pub fn validate_questions(
    definitions: &IndexMap<String, Decision>,
    kinds: &[DecisionKind],
) -> Result<(), Invalid> {
    for (name, decision) in definitions {
        let (kind, prompt) = match decision {
            Decision::Probability(p) => (DecisionKind::Probability, &p.prompt),
            Decision::Choice(c) => (DecisionKind::Choice, &c.prompt),
            Decision::Score(s) => (DecisionKind::Score, &s.prompt),
        };
        if name.is_empty() || prompt.trim().is_empty() {
            return Err(Invalid("decisions require a name and non-empty prompt".into()));
        }
        match decision {
            Decision::Choice(c) if c.options.len() < 2 || c.options.contains_key("") => {
                return Err(Invalid(format!(
                    "decision '{name}' requires at least two named options"
                )));
            }
            Decision::Score(s)
                if s.levels.len() < 2 || s.levels.iter().any(|l| l.trim().is_empty()) =>
            {
                return Err(Invalid(format!(
                    "decision '{name}' requires at least two described levels"
                )));
            }
            _ => {}
        }
        if !kinds.contains(&kind) {
            return Err(Invalid(format!(
                "decision model does not support '{}' required by decision '{name}'",
                kind.as_str()
            )));
        }
    }
    Ok(())
}
pub fn validate(
    batch: &DecisionBatch,
    mut response: DecisionResponse,
) -> Result<DecisionResponse, ProviderError> {
    let definitions = &batch.decisions;
    if response.results.keys().chain(response.errors.keys()).any(|k| !definitions.contains_key(k)) {
        return Err(ApiError::new(
            ErrorKind::Protocol,
            "decision response contains unknown decisions",
        )
        .into());
    }
    if response.results.keys().any(|k| response.errors.contains_key(k)) {
        return Err(ApiError::new(
            ErrorKind::Protocol,
            "decision response contains both a result and an error",
        )
        .into());
    }
    for (name, decision) in definitions {
        match response.results.get(name) {
            None => {
                response
                    .errors
                    .entry(name.clone())
                    .or_insert_with(|| "missing decision answer".into());
            }
            Some(result) => {
                if let Err(message) = validate_result(decision, result) {
                    response.results.shift_remove(name);
                    response.errors.insert(name.clone(), message.into());
                }
            }
        }
    }
    Ok(response)
}

fn validate_result(decision: &Decision, result: &DecisionResult) -> Result<(), &'static str> {
    match (decision, result) {
        (Decision::Probability(_), DecisionResult::Probability(r)) => {
            if !probability(&r.value) {
                return Err("probability is outside [0, 1]");
            }
        }
        (Decision::Choice(c), DecisionResult::Choice(r)) => {
            if !c.options.contains_key(&r.value) {
                return Err("unknown choice");
            }
            if let Some(p) = &r.probabilities {
                if !p.values().all(probability)
                    || p.len() != c.options.len()
                    || !p.keys().all(|k| c.options.contains_key(k))
                {
                    return Err("choice distribution does not match options");
                }
                if p.values().any(|v| *v > p[&r.value]) {
                    return Err("choice is not a most probable option");
                }
            }
        }
        (Decision::Score(s), DecisionResult::Score(r)) => {
            if !r.probabilities.values().all(probability)
                || r.levels != s.levels
                || !r.probabilities.keys().copied().eq(0..s.levels.len() as i64)
            {
                return Err("score distribution does not match levels");
            }
            if !(0.0..=s.levels.len().saturating_sub(1) as f64).contains(&r.value) {
                return Err("score is outside the defined scale");
            }
        }
        _ => return Err("wrong result kind"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lk_agents_abi::llm::decisions::{Choice, ChoiceResult, Score, ScoreResult};

    #[test]
    fn system_one_accepts_both_legends_and_isolates_bad_answers() {
        for legend in [json!(["low", "high"]), json!({"1":"high","0":"low"})] {
            let answers = [
                ("score".into(),json!({"type":"score","legend":legend,"probabilities":{"1":0.8,"0":0.2},"score":0.8})),
                ("invalid".into(),json!({"type":"noul","noul":2})),
                ("declined".into(),json!({"type":"refusal"})),
            ].into_iter().collect();
            let response = decode(answers, "invalid answer");
            let DecisionResult::Score(score) = &response.results["score"] else {
                panic!("missing score")
            };
            assert_eq!(score.levels, ["low", "high"]);
            assert_eq!(score.probabilities[&1], 0.8);
            assert_eq!(response.errors["invalid"], "invalid answer");
            assert_eq!(response.errors["declined"], "the model declined this decision");
        }
    }

    #[test]
    fn native_providers_obey_the_same_bounds_as_the_host_records() {
        let question = Decision::Probability(lk_agents_abi::llm::decisions::Probability {
            prompt: "Yes?".into(),
        });
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let result = DecisionResult::Probability(ProbabilityResult {
                value,
                provider_data: Extra::new(),
            });
            assert!(validate_result(&question, &result).is_err());
        }
    }

    // The caller's options are ordered, but a provider may return the distribution in a
    // different order. A tie is valid. A malformed sibling only fails its own question.
    #[test]
    fn a_tied_choice_survives_an_invalid_score() {
        let choice = Decision::Choice(Choice {
            prompt: "Which queue?".into(),
            options: [("sales".into(), "Orders".into()), ("support".into(), "Help".into())].into(),
        });
        let levels = vec!["Low".to_owned(), "High".to_owned()];
        let score = Decision::Score(Score { prompt: "Urgency?".into(), levels: levels.clone() });
        let batch = DecisionBatch {
            input: "I have a question about an order".into(),
            decisions: [("queue".into(), choice), ("urgency".into(), score)].into(),
            audio: None,
            extra_headers: Default::default(),
        };
        let answer = DecisionResult::Choice(ChoiceResult {
            value: "sales".into(),
            probabilities: Some([("support".into(), 0.5), ("sales".into(), 0.5)].into()),
            provider_data: Default::default(),
        });
        let invalid = DecisionResult::Score(ScoreResult {
            value: 0.5,
            probabilities: [(-1, 0.5), (0, 0.5)].into(),
            levels,
            provider_data: Default::default(),
        });
        let response = validate(
            &batch,
            DecisionResponse {
                results: [("urgency".into(), invalid), ("queue".into(), answer.clone())].into(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(response.results.len(), 1);
        assert_eq!(response.results["queue"], answer);
        assert_eq!(response.errors["urgency"], "score distribution does not match levels");
    }
}
