use super::RequestId;
use lk_agents_abi::{FunctionToolCall, LlmChunk};

/// What the request is for.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Purpose {
    /// The model's next step.
    Turn,
    /// The facing agent words a question; `ask` is what it asks. With `results`, the step that
    /// asked also settled results the person has not heard, and the reply reports them first.
    Phrase { ask: lk_agents_abi::agent::run::RunQuestion, results: bool },
    /// Select a manageable group and its wording together, retaining each source identity.
    Present { candidates: Vec<lk_agents_abi::agent::run::RunInputRequirement>, results: bool },
    /// The asking step's other results, reported before `ask`, which is said as written.
    Report(lk_agents_abi::agent::run::RunQuestion),
}

#[derive(Debug)]
pub(super) struct ModelStep {
    pub(super) request: RequestId,
    pub(super) purpose: Purpose,
    /// The id of the assistant message its text becomes.
    pub(super) message_id: String,
    /// The request forbade calls (`tool_choice="none"`): a call the model makes anyway never runs.
    tools_forbidden: bool,
    pub(super) text: String,
    /// Calls the response made so far: each is admitted as it arrives.
    calls: usize,
    presentation: Vec<FunctionToolCall>,
}

/// The finished response; its calls were taken as they arrived.
#[derive(Debug)]
pub(super) struct Response {
    pub(super) text: String,
    pub(super) presentation: Vec<FunctionToolCall>,
}

/// What one chunk adds: text to stream, and the calls it made with their index in the response.
#[derive(Debug, Default)]
pub(super) struct Added {
    pub(super) text: Option<String>,
    pub(super) calls: Vec<(usize, FunctionToolCall)>,
}

impl ModelStep {
    pub(super) fn new(
        request: RequestId,
        purpose: Purpose,
        message_id: String,
        tools_forbidden: bool,
    ) -> Self {
        ModelStep {
            request,
            purpose,
            message_id,
            tools_forbidden,
            text: String::new(),
            calls: 0,
            presentation: Vec::new(),
        }
    }

    /// Takes one chunk: the text it adds, to stream, and the calls it makes, to admit, as they
    /// arrive.
    pub(super) fn chunk(&mut self, chunk: LlmChunk) -> Added {
        let Some(delta) = chunk.delta else { return Added::default() };
        let mut added = Added::default();
        // A phrasing request offers no tools; a call it makes anyway is not one to run.
        if matches!(self.purpose, Purpose::Turn) {
            for call in delta.tool_calls {
                if self.tools_forbidden {
                    log::error!(
                        target: lk_agents_abi::LOG_TARGET,
                        function = call.name.as_str();
                        "received a tool call with tool_choice set to 'none', ignoring"
                    );
                    continue;
                }
                added.calls.push((self.calls, call));
                self.calls += 1;
            }
        } else if matches!(self.purpose, Purpose::Present { .. }) {
            self.presentation.extend(delta.tool_calls);
            // The structured prompt is admitted before any of its words are delivered.
            return added;
        }
        added.text = delta.content.filter(|t| !t.is_empty());
        if let Some(text) = &added.text {
            self.text.push_str(text);
        }
        added
    }

    pub(super) fn has_text(&self) -> bool {
        !self.text.is_empty()
    }

    pub(super) fn end(self) -> Response {
        Response { text: self.text, presentation: self.presentation }
    }
}
