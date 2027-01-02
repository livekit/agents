use super::*;

use crate::fakes::{ORDER_LOOKUP_TOOL, TRACK_DELIVERY_TOOL};
use crate::record::Id;

// The tool actor schedules external host outcomes after a body really starts. Updates and results
// arrive on this timeline while microphone, playback and model actors keep moving. A stalled body
// has no scheduled answer; production still owns cancellation and cleanup.

#[derive(Clone, Copy, Debug)]
pub(super) enum ToolMode {
    Quick,
    Slow,
    Updates,
    Stalled,
}

impl Talk {
    pub(super) fn plan_tools(&mut self) {
        let live = self.run.record.live().of(Kind::Tool);
        self.tool_events.retain(|tool, _| live.contains(tool));
        for tool in live {
            if self.tool_events.contains_key(&tool) {
                continue;
            }
            let Some(resource) = self.run.record.resource(Kind::Tool, tool) else { continue };
            let Detail::Tool { name, speech, .. } = resource.detail() else { continue };
            let (name, speech, at) = (name.clone(), *speech, resource.opened_at().at_ms);
            let mode = match self.tool_rng.u8(0..100) {
                0..45 if name != TRACK_DELIVERY_TOOL => ToolMode::Quick,
                45..80 if name != TRACK_DELIVERY_TOOL => ToolMode::Slow,
                0..95 => ToolMode::Updates,
                // a real tool gives up on a service that never answers
                _ if self.real => ToolMode::Slow,
                _ => ToolMode::Stalled,
            };
            let mut events = self.tool_schedule(tool, &name, at, mode);
            // Some legacy fixtures exercise a nested VoiceTask. Concrete order/delivery fixtures
            // keep their own business behavior rather than turning into unrelated tasks.
            if name != ORDER_LOOKUP_TOOL
                && name != TRACK_DELIVERY_TOOL
                && self.tasks.u8(0..100) < self.host.voice_tasks
            {
                let agent = (*self.tasks.choice(&["collector", "speller"]).unwrap()).into();
                let reply = self.tasks.bool();
                events.push_front((at, Input::VoiceTask { tool: Ref::new(tool), agent, reply }));
            }
            if self.tool_rng.u8(0..100) < self.host.fillers {
                let speech = self.run.record.resources(Kind::Speech).find_map(|r| {
                    matches!(r.id(), Id::Speech(id) if id.0 == speech).then_some(r.nth())
                });
                if let Some(speech) = speech {
                    let delay = Millis(0);
                    let interval = None;
                    events.push_front((
                        at,
                        Input::FillerStart {
                            tool: Ref::new(tool),
                            speech: Ref::new(speech),
                            delay,
                            interval,
                            text: Some(AgentText("Let me check that for you.".into())),
                        },
                    ));
                }
            }
            self.tool_events.insert(tool, events);
        }
    }

    /// All offsets are relative to actual body admission, never the model's proposed call.
    pub(super) fn tool_schedule(
        &mut self,
        tool: u32,
        name: &str,
        at: u64,
        mode: ToolMode,
    ) -> VecDeque<(u64, Input)> {
        let text = AgentText(match name {
            ORDER_LOOKUP_TOOL => "The order has shipped and is expected tomorrow.".into(),
            TRACK_DELIVERY_TOOL => "The carrier confirmed the package is out for delivery.".into(),
            _ => "The requested operation finished.".into(),
        });
        let answer = if name == ORDER_LOOKUP_TOOL || name == TRACK_DELIVERY_TOOL {
            if self.tool_rng.u8(0..100) < 10 { ToolAnswer::Error } else { ToolAnswer::Value }
        } else {
            match ToolAnswer::make(&mut Sampler::new(&self.run.record, &mut self.tool_rng))
                .expect("a tool outcome is always available")
            {
                ToolAnswer::Detached => ToolAnswer::Value,
                // a usual tool does not cancel itself
                ToolAnswer::Cancelled if self.real => ToolAnswer::Value,
                answer => answer,
            }
        };
        let text = if answer == ToolAnswer::Error {
            AgentText("The service is temporarily unavailable; please try again.".into())
        } else {
            text
        };
        let tool = Ref::new(tool);
        match mode {
            ToolMode::Quick | ToolMode::Slow => {
                let delay = match mode {
                    ToolMode::Quick => 100,
                    _ => 5_000,
                };
                [(at + delay, Input::ToolAnswered { tool, answer, text })].into()
            }
            ToolMode::Updates => [
                (
                    at + 1_000,
                    Input::ToolAnswered {
                        tool,
                        answer: ToolAnswer::Detached,
                        text: AgentText(
                            "I found the request and am checking with the service.".into(),
                        ),
                    },
                ),
                (
                    at + 3_000,
                    Input::ToolUpdate {
                        tool,
                        progress: Some(AgentText(
                            "The service is still processing the request.".into(),
                        )),
                        end: ToolAnswer::Value,
                    },
                ),
                (at + 5_000, Input::ToolUpdate { tool, progress: None, end: answer }),
            ]
            .into(),
            ToolMode::Stalled => VecDeque::new(),
        }
    }

    pub(super) async fn deliver_tool_due(&mut self) -> Result<(), Halt> {
        let now = self.now_ms();
        let tools: Vec<_> = self.tool_events.keys().copied().collect();
        for tool in tools {
            while self.run.record.live().has(Kind::Tool, tool) {
                let due = self.tool_events.get_mut(&tool).expect("a planned tool");
                if !due.front().is_some_and(|(at, _)| *at <= now) {
                    break;
                }
                // A body awaiting a VoiceTask normally returns after its child, with occasional
                // early completion to exercise cancellation of that await.
                if self.run.awaits_task(tool) && self.tasks.u8(0..100) < 90 {
                    due.front_mut().expect("a due event").0 = now + BEAT_MS;
                    break;
                }
                let (_, mut input) = due.pop_front().expect("a due event");
                if self.run.tool_detached(tool) {
                    input = match input {
                        Input::ToolAnswered { tool, answer: ToolAnswer::Detached, text } => {
                            Input::ToolUpdate { tool, progress: Some(text), end: ToolAnswer::Value }
                        }
                        Input::ToolAnswered { tool, answer, .. } => {
                            Input::ToolUpdate { tool, progress: None, end: answer }
                        }
                        input => input,
                    };
                }
                self.apply(input).await?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tools_tests.rs"]
mod tests;
