use lk_agents_abi::voice::events::{AgentState, UserState};
use lk_agents_voice::events::SessionEvent;

use super::{Kind, Observed, Recording};
use crate::input::{Input, ToolAnswer};

/// Observed tool activity during exploration, before the runner releases pending work.
#[derive(Clone, Debug, Default)]
pub struct ToolActivity {
    pub num_started: usize,
    pub num_slow: usize,
    pub num_with_user_speech: usize,
    pub num_with_agent_speech: usize,
    pub num_updates: usize,
    pub num_ended: usize,
}

impl Recording {
    pub fn tool_activity(&self) -> ToolActivity {
        let events = self.host_view().events();
        let mut activity = ToolActivity::default();
        for tool in self.resources(Kind::Tool) {
            let start = tool.opened_at();
            let end = tool.closed_at().unwrap_or_else(|| self.now());
            activity.num_started += 1;
            activity.num_slow += usize::from(end.at_ms.saturating_sub(start.at_ms) >= 4_000);
            activity.num_ended += usize::from(tool.closed_at().is_some());
            activity.num_with_user_speech +=
                usize::from(speaking_during(&events, start, end, |event| match event {
                    SessionEvent::UserStateChanged { new, .. } => Some(*new == UserState::Speaking),
                    _ => None,
                }));
            activity.num_with_agent_speech +=
                usize::from(speaking_during(&events, start, end, |event| match event {
                    SessionEvent::AgentStateChanged { new, .. } => {
                        Some(*new == AgentState::Speaking)
                    }
                    _ => None,
                }));
        }
        activity.num_updates = self
            .applied()
            .iter()
            .filter(|a| {
                a.accepted
                    && matches!(
                        a.input,
                        Input::ToolAnswered { answer: ToolAnswer::Detached, .. }
                            | Input::ToolUpdate { progress: Some(_), .. }
                    )
            })
            .count();
        activity
    }
}

fn speaking_during(
    events: &[(Observed, &SessionEvent)],
    start: Observed,
    end: Observed,
    state: impl Fn(&SessionEvent) -> Option<bool>,
) -> bool {
    let mut speaking = false;
    for (at, event) in events {
        if at.seq >= end.seq {
            break;
        }
        if at.seq >= start.seq && speaking {
            return true;
        }
        if let Some(new) = state(event) {
            speaking = new;
        }
        if at.seq >= start.seq && speaking {
            return true;
        }
    }
    speaking
}
