use lk_agents_core::lexer::{Hidden, ModelSyntax, Span};
/// Reasoning models don't support sampling parameters.
/// <https://platform.openai.com/docs/guides/reasoning>
const REASONING_UNSUPPORTED_PARAMS: &[&str] = &[
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "n",
];

/// xAI reasoning models only restrict these three. They still support temperature and top_p.
const XAI_REASONING_UNSUPPORTED_PARAMS: &[&str] =
    &["presence_penalty", "frequency_penalty", "stop"];

/// Model prefix -> the params to drop. Order is observable: the first matching prefix wins, as in
/// the reference's dict iteration.
const UNSUPPORTED_PARAMS: &[(&str, &[&str])] = &[
    ("o1", REASONING_UNSUPPORTED_PARAMS),
    ("o3", REASONING_UNSUPPORTED_PARAMS),
    ("o4", REASONING_UNSUPPORTED_PARAMS),
    ("gpt-5", REASONING_UNSUPPORTED_PARAMS),
    ("grok-4-1-fast-reasoning", XAI_REASONING_UNSUPPORTED_PARAMS),
    ("grok-4.20-0309-reasoning", XAI_REASONING_UNSUPPORTED_PARAMS),
    ("grok-4.20-multi-agent", XAI_REASONING_UNSUPPORTED_PARAMS),
];

/// Accepted by gpt-5.1+ only at reasoning effort `"none"`; see [`unsupported_params`].
const SAMPLING_PARAMS: &[&str] = &["temperature", "top_p"];

/// Models that don't support `reasoning_effort` when function tools are present.
const REASONING_EFFORT_TOOL_INCOMPATIBLE_PREFIXES: &[&str] = &["gpt-5.2", "gpt-5.4"];

/// Lowest supported reasoning effort per model; `"none"` requires gpt-5.1+. Exact match, unlike
/// [`UNSUPPORTED_PARAMS`]'s prefix match.
const MIN_REASONING_EFFORT: &[(&str, &str)] = &[
    ("gpt-5.1", "none"),
    ("gpt-5.2", "none"),
    ("gpt-5.4", "none"),
    ("gpt-5.4-mini", "none"),
    ("gpt-5.4-nano", "none"),
    ("gpt-5.5", "none"),
    ("gpt-5.6-luna", "none"),
    ("gpt-5.6-sol", "none"),
    ("gpt-5.6-terra", "none"),
    ("gpt-6-luna", "none"),
    ("gpt-5", "minimal"),
    ("gpt-5-mini", "minimal"),
    ("gpt-5-nano", "minimal"),
];

/// Models whose reasoning is delimited by something other than the default `<think>` pair.
/// What a model writes that is not for the person, where it differs from `<think>`.
const MODEL_SYNTAX: &[(&str, ModelSyntax)] = &[
    (
        "google/gemma-4-31b-it",
        ModelSyntax {
            spans: &[Span {
                open: "<|channel>thought",
                close: Some("<channel|>"),
                why: Hidden::Reasoning,
            }],
            ..ModelSyntax::DEFAULT
        },
    ),
    ("openai/gpt-oss-120b", ModelSyntax::HARMONY),
];

/// Strip any provider prefix: `openai/o3-pro` -> `o3-pro`.
pub fn bare_model_name(model: &str) -> &str {
    model.rsplit('/').next().unwrap_or(model)
}

/// The parameters the given model refuses. `has_tools` is `bool(tools)`; `reasoning_effort` is
/// the request's `reasoning_effort` and `reasoning` the effort of its Responses `reasoning`.
pub fn unsupported_params(
    model: &str,
    has_tools: bool,
    reasoning_effort: Option<&str>,
    reasoning: Option<&str>,
) -> Vec<&'static str> {
    unsupported_params_with_extra_body(model, has_tools, reasoning_effort, reasoning, None, None)
}

/// Like [`unsupported_params`], also accounting for `"model"` and `"reasoning_effort"` overrides in
/// Chat Completions `extra_body`.
pub fn unsupported_params_with_extra_body(
    model: &str,
    has_tools: bool,
    reasoning_effort: Option<&str>,
    reasoning: Option<&str>,
    extra_body_model: Option<&str>,
    extra_body_reasoning_effort: Option<&str>,
) -> Vec<&'static str> {
    let name = bare_model_name(model);
    let mut out = Vec::new();
    let drops_effort = has_tools
        && REASONING_EFFORT_TOOL_INCOMPATIBLE_PREFIXES.iter().any(|p| name.starts_with(p));
    if drops_effort {
        out.push("reasoning_effort");
    }
    // The first matching prefix wins; a model is never stripped by two rows.
    if let Some((_, unsupported)) =
        UNSUPPORTED_PARAMS.iter().find(|(prefix, _)| name.starts_with(prefix))
    {
        // OpenAI accepts temperature/top_p on gpt-5.1+ only at effort "none", the model's
        // lowest; a model missing from MIN_REASONING_EFFORT keeps them stripped. On gpt-5.4 with
        // tools, dropping `reasoning_effort` leaves the server-side default ("none") unless
        // `extra_body` overrides the model or effort away from `"none"`.
        let effective_effort =
            if drops_effort { None } else { extra_body_reasoning_effort.or(reasoning_effort) };
        let implicit_gpt54_tool_none = drops_effort
            && name == "gpt-5.4"
            && reasoning.is_none()
            && extra_body_model.is_none_or(|m| bare_model_name(m) == "gpt-5.4")
            && extra_body_reasoning_effort.is_none_or(|e| e == "none");
        let effort_none = effective_effort == Some("none")
            || reasoning == Some("none")
            || implicit_gpt54_tool_none;
        let keeps_sampling = std::ptr::eq(*unsupported, REASONING_UNSUPPORTED_PARAMS)
            && min_reasoning_effort(name) == Some("none")
            && effort_none;
        out.extend(unsupported.iter().filter(|p| !(keeps_sampling && SAMPLING_PARAMS.contains(p))));
    }
    out
}

/// Remove the parameters the given model refuses from a request body.
///
/// [`super::request::build_body`] keeps `"model"` in `OWNED_KEYS`, so an `extra_body.model`
/// override never reaches the wire here and must not drop `gpt-5.4` sampling parameters.
pub fn drop_unsupported_params(
    model: &str,
    params: &mut serde_json::Map<String, serde_json::Value>,
    has_tools: bool,
) {
    let extra_body = params.get("extra_body").and_then(serde_json::Value::as_object);
    let drop = unsupported_params_with_extra_body(
        model,
        has_tools,
        params.get("reasoning_effort").and_then(serde_json::Value::as_str),
        params.get("reasoning").and_then(|r| r.get("effort")).and_then(serde_json::Value::as_str),
        None,
        extra_body.and_then(|b| b.get("reasoning_effort")).and_then(serde_json::Value::as_str),
    );
    params.retain(|k, _| !drop.contains(&k.as_str()));
}

/// The lowest reasoning effort the model supports, or `None` if it has no such control.
pub fn min_reasoning_effort(model: &str) -> Option<&'static str> {
    let name = bare_model_name(model);
    MIN_REASONING_EFFORT.iter().find(|(m, _)| *m == name).map(|(_, effort)| *effort)
}

/// A model's own syntax, keyed on the full model string including the provider prefix.
pub fn model_syntax(model: &str) -> ModelSyntax {
    MODEL_SYNTAX
        .iter()
        .find(|(m, _)| *m == model)
        .map(|(_, tags)| *tags)
        .unwrap_or(ModelSyntax::DEFAULT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn params(keys: &[&str]) -> serde_json::Map<String, serde_json::Value> {
        keys.iter().map(|k| ((*k).to_owned(), json!(1))).collect()
    }

    fn keys(map: &serde_json::Map<String, serde_json::Value>) -> Vec<&str> {
        map.keys().map(String::as_str).collect()
    }

    // Catches: matching the prefixed model name against the table.
    #[test]
    fn the_provider_prefix_is_stripped_before_matching() {
        let mut p = params(&["temperature", "max_tokens"]);
        drop_unsupported_params("openai/o3-pro", &mut p, false);
        assert_eq!(keys(&p), ["max_tokens"]);

        assert_eq!(min_reasoning_effort("openai/gpt-5-mini"), Some("minimal"));
        assert_eq!(bare_model_name("gpt-4o"), "gpt-4o", "an unprefixed name is unchanged");
    }

    // Catches: applying the OpenAI reasoning set to xAI.
    #[test]
    fn xai_reasoning_models_keep_temperature_and_top_p() {
        let mut p = params(&["temperature", "top_p", "presence_penalty", "stop"]);
        drop_unsupported_params("xai/grok-4-1-fast-reasoning", &mut p, false);
        assert_eq!(keys(&p), ["temperature", "top_p"]);

        // ...and the *non*-reasoning sibling is not in the table at all, so nothing is stripped.
        let mut p = params(&["temperature", "presence_penalty"]);
        drop_unsupported_params("xai/grok-4-1-fast-non-reasoning", &mut p, false);
        assert_eq!(keys(&p), ["temperature", "presence_penalty"]);
    }

    // Catches: R2b on `if tools and ...` (an empty tool list keeps reasoning_effort).
    #[test]
    fn reasoning_effort_survives_when_the_tool_list_is_empty() {
        let mut p = params(&["reasoning_effort"]);
        drop_unsupported_params("openai/gpt-5.2", &mut p, false);
        assert_eq!(keys(&p), ["reasoning_effort"]);

        let mut p = params(&["reasoning_effort"]);
        drop_unsupported_params("openai/gpt-5.2", &mut p, true);
        assert!(p.is_empty());
    }

    // Catches: applying the prefix rule and the tools rule as if/else-if.
    #[test]
    fn both_drop_rules_can_apply_to_the_same_model() {
        let mut p = params(&["temperature", "reasoning_effort", "max_completion_tokens"]);
        drop_unsupported_params("openai/gpt-5.2", &mut p, true);
        assert_eq!(keys(&p), ["max_completion_tokens"]);
    }

    // Catches: stripping temperature/top_p from a gpt-5.1+ model at effort "none".
    #[test]
    fn effort_none_keeps_sampling_params_on_models_whose_lowest_effort_is_none() {
        let mut p = params(&["temperature", "top_p", "n"]);
        p.insert("reasoning_effort".into(), json!("none"));
        drop_unsupported_params("openai/gpt-5.6-luna", &mut p, false);
        assert_eq!(keys(&p), ["temperature", "top_p", "reasoning_effort"]);

        // The Responses API carries the effort in `reasoning`.
        let mut p = params(&["temperature"]);
        p.insert("reasoning".into(), json!({"effort": "none"}));
        drop_unsupported_params("gpt-5.1", &mut p, false);
        assert_eq!(keys(&p), ["temperature", "reasoning"]);

        // Any other effort, or a model whose lowest effort is "minimal", strips them.
        let mut p = params(&["temperature"]);
        p.insert("reasoning_effort".into(), json!("low"));
        drop_unsupported_params("openai/gpt-5.1", &mut p, false);
        assert_eq!(keys(&p), ["reasoning_effort"]);
        let mut p = params(&["temperature"]);
        p.insert("reasoning_effort".into(), json!("none"));
        drop_unsupported_params("openai/gpt-5", &mut p, false);
        assert_eq!(keys(&p), ["reasoning_effort"]);
    }

    // Catches: judging the effort before the tool rule removed it.
    #[test]
    fn an_effort_dropped_for_tools_does_not_keep_sampling_params() {
        assert_eq!(
            unsupported_params("openai/gpt-5.2", true, Some("none"), None),
            [
                "reasoning_effort",
                "temperature",
                "top_p",
                "presence_penalty",
                "frequency_penalty",
                "logit_bias",
                "logprobs",
                "top_logprobs",
                "n"
            ]
        );
        assert_eq!(
            unsupported_params("openai/gpt-5.2", false, Some("none"), None),
            [
                "presence_penalty",
                "frequency_penalty",
                "logit_bias",
                "logprobs",
                "top_logprobs",
                "n"
            ]
        );
    }

    #[test]
    fn gpt54_keeps_sampling_params_at_implicit_none_effort_with_tools() {
        let mut p = params(&["temperature", "top_p", "reasoning_effort", "presence_penalty"]);
        p.insert("reasoning_effort".into(), json!("none"));
        drop_unsupported_params("gpt-5.4", &mut p, true);
        assert_eq!(keys(&p), ["temperature", "top_p"]);

        // `extra_body.reasoning_effort` disables the implicit none guarantee and strips sampling
        // params; `extra_body.model` is ignored by `build_body` (`OWNED_KEYS`) so sampling survives
        // on the Rust transport, while `unsupported_params_with_extra_body` still honors it for
        // transports that merge `extra_body.model`.
        let mut p = params(&["temperature", "top_p", "reasoning_effort"]);
        p.insert("reasoning_effort".into(), json!("none"));
        p.insert("extra_body".into(), json!({"reasoning_effort": "medium"}));
        drop_unsupported_params("openai/gpt-5.4", &mut p, true);
        assert_eq!(keys(&p), ["extra_body"]);

        let mut p = params(&["temperature", "top_p", "reasoning_effort"]);
        p.insert("reasoning_effort".into(), json!("none"));
        p.insert("extra_body".into(), json!({"model": "openai/gpt-5.2"}));
        drop_unsupported_params("gpt-5.4", &mut p, true);
        assert_eq!(keys(&p), ["temperature", "top_p", "extra_body"]);

        let drop_with_model_override = unsupported_params_with_extra_body(
            "gpt-5.4",
            true,
            Some("none"),
            None,
            Some("openai/gpt-5.2"),
            None,
        );
        assert!(drop_with_model_override.contains(&"temperature"));

        // Without tools, `extra_body.reasoning_effort` overrides top-level `reasoning_effort`.
        let mut p = params(&["temperature", "top_p", "reasoning_effort"]);
        p.insert("reasoning_effort".into(), json!("none"));
        p.insert("extra_body".into(), json!({"reasoning_effort": "low"}));
        drop_unsupported_params("gpt-5.4", &mut p, false);
        assert_eq!(keys(&p), ["reasoning_effort", "extra_body"]);

        // Sibling models like gpt-5.4-mini still drop sampling params when tools remove effort.
        let mut p = params(&["temperature", "reasoning_effort"]);
        p.insert("reasoning_effort".into(), json!("none"));
        drop_unsupported_params("gpt-5.4-mini", &mut p, true);
        assert!(p.is_empty());
    }

    // Catches: turning MIN_REASONING_EFFORT into a prefix match.
    #[test]
    fn min_reasoning_effort_is_an_exact_match_not_a_prefix() {
        assert_eq!(min_reasoning_effort("openai/gpt-5.1"), Some("none"));
        assert_eq!(min_reasoning_effort("openai/gpt-5"), Some("minimal"));
        assert_eq!(min_reasoning_effort("openai/gpt-5-chat-latest"), None);
        assert_eq!(min_reasoning_effort("openai/gpt-5.5"), Some("none"));
        assert_eq!(min_reasoning_effort("openai/gpt-5.6"), None);
        assert_eq!(min_reasoning_effort("openai/gpt-6-luna"), Some("none"));
        assert_eq!(min_reasoning_effort("openai/gpt-4o"), None);
    }

    // Catches: stripping the provider prefix before the think-tag lookup.
    #[test]
    fn model_syntax_is_keyed_on_the_full_prefixed_model_string() {
        assert_eq!(model_syntax("google/gemma-4-31b-it").spans[0].open, "<|channel>thought");
        assert_eq!(model_syntax("gemma-4-31b-it"), ModelSyntax::DEFAULT);
        assert_eq!(model_syntax("openai/gpt-4o"), ModelSyntax::DEFAULT);
        assert!(model_syntax("openai/gpt-oss-120b").turns.is_some());
    }
}
