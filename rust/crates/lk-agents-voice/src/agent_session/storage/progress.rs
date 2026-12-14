//! Saves accepted conversation that no agent speech saves, such as a user turn with no reply.
//!
//! Recognition is not saved before its turn is accepted: the person's words become durable with
//! the accepted user item, in the next speech checkpoint or commit. One save is in flight; new
//! changes request a fresh snapshot after its receipt. Reconciliation stays in the shared storage
//! crate. Every result (including task death) returns through the session queue.

use lk_agents_abi::storage::StorageError;
use lk_agents_abi::storage::voice::{VoiceConversationProgress, VoiceHistory};
use lk_agents_abi::{ChatItem, Ts};

use crate::agent_session::VoiceDriver;
use crate::agent_session::effects::VoiceEffect;
use crate::audio_recognition::TurnId;

#[cfg(test)]
#[path = "progress_tests.rs"]
mod tests;

#[derive(Default)]
pub(super) struct ConversationSaves {
    state: SaveState,
    /// The conversation's view revision as last saved or handed to a speech's save.
    last: Option<u64>,
    failure: Option<StorageError>,
    dirty: bool,
}

#[derive(Default)]
enum SaveState {
    #[default]
    Idle,
    InFlight {
        sequence: u64,
        edits: u64,
        queued: bool,
    },
}

impl VoiceDriver {
    pub(crate) fn conversation_failure(&self) -> Option<&StorageError> {
        self.session.storage.conversation.failure.as_ref()
    }

    pub(crate) fn conversation_changed(&mut self) {
        if self.session.storage.enabled && self.session.storage.conversation.failure.is_none() {
            self.session.storage.conversation.dirty = true;
        }
    }

    /// The accepted user item's id for `turn`, minted until the turn is accepted.
    pub(crate) fn user_input_item_id(&mut self, turn: TurnId) -> String {
        match self.session.chat_ctx.user_turn_message(turn) {
            Some(message) => message.id.clone(),
            None => self.session.ids.mint("item"),
        }
    }

    pub(crate) fn checkpoint_conversation(&mut self) {
        if !self.session.storage.enabled
            || self.session.storage.conversation.failure.is_some()
            || self.stopped
        {
            return;
        }
        self.session.storage.conversation.dirty = false;
        let revision = self.session.chat_ctx.view_revision();
        let previous = self.session.storage.conversation.last;
        // Startup publishes the agent handoff before any user turn or speech exists. Establish
        // that local baseline without acquiring a partition just to store setup.
        if previous.is_none() || previous == Some(revision) {
            self.session.storage.conversation.last = Some(revision);
            return;
        }
        // A speech's checkpoints and commit save the conversation up to its reply, the user turn
        // it answers included. This owner saves accepted conversation with no speech to save it.
        if !self.session.storage.turns.is_empty() {
            self.session.storage.conversation.last = Some(revision);
            return;
        }
        if let SaveState::InFlight { queued, .. } = &mut self.session.storage.conversation.state {
            // The running write may discover another writer's edit. Snapshot only once its
            // receipt has been reconciled, instead of later dispatching an obsolete full copy.
            *queued = true;
            return;
        }
        let sequence = self.session.storage.next_sequence();
        let progress = VoiceConversationProgress {
            sequence,
            history: self.session.storage.capture(self.session.chat_ctx.items().cloned().collect()),
        };
        let edits = self.session.chat_ctx.saving();
        self.session.storage.conversation.last = Some(revision);
        self.record_trace(crate::trace::CoreStep::ConversationCheckpointPrepared { sequence });
        self.session.storage.conversation.state =
            SaveState::InFlight { sequence, edits, queued: false };
        self.record_effect(VoiceEffect::SaveConversation(Box::new(progress)));
    }

    pub(crate) fn conversation_save_pending(&self) -> bool {
        self.session.storage.enabled
            && self.session.storage.conversation.failure.is_none()
            && (self.session.storage.conversation.dirty
                || matches!(self.session.storage.conversation.state, SaveState::InFlight { .. }))
    }

    pub(crate) fn conversation_saved(
        &mut self,
        now: Ts,
        sequence: u64,
        read: Vec<ChatItem>,
        result: Result<VoiceHistory, StorageError>,
    ) {
        if !matches!(self.session.storage.conversation.state, SaveState::InFlight { sequence: held, .. } if held == sequence)
        {
            return;
        }
        let SaveState::InFlight { edits, queued, .. } =
            std::mem::take(&mut self.session.storage.conversation.state)
        else {
            return;
        };
        match result {
            Ok(history) => {
                self.session.chat_ctx.saved(edits);
                self.storage_reloaded(read, history);
                if queued {
                    self.checkpoint_conversation();
                }
            }
            Err(error) => {
                self.conversation_state_failed(now, error);
            }
        }
    }

    pub(crate) fn conversation_state_failed(&mut self, now: Ts, error: StorageError) {
        self.session.storage.conversation.failure = Some(error.clone());
        let error = crate::events::ErrorEvent::provider(
            lk_agents_abi::voice::events::ErrorSource::Storage,
            false,
            lk_agents_abi::errors::ProviderError::Local(error.into()),
            None,
        );
        self.begin_closing(
            now,
            crate::agent_session::commands::Close {
                reason: lk_agents_abi::voice::events::CloseReason::Error,
                drain: false,
                error: Some(error),
            },
        );
    }
}
