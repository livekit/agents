use super::{FrameId, RoutingError, TextSessionError, TextSessionTurn};
use crate::agent_run;
use lk_agents_abi::ChatItem;
use lk_agents_abi::agent::run::{RunResult, StreamEvent};

#[derive(Debug, Clone, PartialEq)]
pub enum SessionEffect {
    /// Native managed-turn handoff. The original task stays Working while its identified
    /// bodies remain owned; runtime acknowledges only after its fenced task commit.
    LiveTurnFinished {
        turn: u64,
        origin: lk_agents_abi::text_session::LiveTurnOrigin,
        result: Box<Result<TextSessionTurn, TextSessionError>>,
        working: bool,
        undelivered: Option<lk_agents_abi::storage::UndeliveredOutcome>,
    },
    /// This exact source's canonical delivered message must be checkpointed before its
    /// private reader is acknowledged. A failed write returns through ToolOutputCommitted.
    ToolOutputCheckpoint {
        invocation_id: String,
        output: crate::agent_run::ToolOutputId,
        state: Box<super::SessionSnapshot>,
    },
    /// A consistent accepted state before subsequent model/tool work.
    Checkpoint(Box<super::SessionSnapshot>),
    /// Saves an admitted answer before its agent is given it; `InputSaved` tells what was saved.
    SaveInput(Box<super::SessionSnapshot>),
    /// Classify presented questions before starting the current agent's turn. The runtime
    /// calls the configured separate model; the core admits its result against current state.
    RouteInput(super::InputRoutingRequest),
    /// The runtime binds this invocation to its frame and execution identity.
    InvocationStarted {
        origin: Option<lk_agents_abi::text_session::LiveTurnOrigin>,
        frame_id: FrameId,
        agent_name: String,
        invocation_id: String,
        execution_id: String,
        history: Vec<ChatItem>,
    },
    /// AgentRun has settled. Runtime finishes any selected delivery and reports its receipts
    /// before acknowledging release. Until then a child cannot merge or resume its parent.
    InvocationSettled {
        frame_id: FrameId,
        invocation_id: String,
        result: RunResult,
    },
    /// No host work remains in this parent invocation; its continuation is now routing data.
    InvocationParked {
        frame_id: FrameId,
        invocation_id: String,
    },
    Run {
        invocation_id: String,
        effect: agent_run::AgentRunEffect,
    },
    Emit {
        sequence: u64,
        frame_id: FrameId,
        agent_name: String,
        invocation_id: String,
        event: StreamEvent,
    },
    /// The call receives an error output and the parent may respond or choose another tool.
    RoutingRefused {
        frame_id: FrameId,
        call_id: String,
        error: RoutingError,
    },
    Finished {
        /// The invocation that failed, when this is an invocation failure rather than routing.
        /// Runtime uses the same identity to retain that invocation's original provider error.
        invocation_id: Option<String>,
        result: Result<TextSessionTurn, TextSessionError>,
        input_requirements: Vec<lk_agents_abi::agent::run::RunInputRequirement>,
    },
}
