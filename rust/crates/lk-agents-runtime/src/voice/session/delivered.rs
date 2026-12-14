use lk_agents_abi::voice::events::{AgentState, HostWire, UserState};
use lk_agents_abi::voice::session_effects::{DeliveredState, SessionEvents};
use lk_agents_abi::{ChatItem, HostRef};
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::SystemTime;

// Each event reaches the host with the state it leaves, so a callback reads the session as of
// its event and a read outside one reads the latest.

#[derive(Clone)]
struct Item {
    id: String,
    created_at: SystemTime,
    host: HostRef,
}

/// One delivered state. Never changed: each change publishes a new one.
#[derive(Clone)]
pub struct SessionState {
    history: Vec<Item>,
    agent_state: AgentState,
    user_state: UserState,
}

/// Before the first event: no history, the agent initializing, the user listening.
impl Default for SessionState {
    fn default() -> Self {
        Self {
            history: Vec::new(),
            agent_state: AgentState::Initializing,
            user_state: UserState::Listening,
        }
    }
}

impl SessionState {
    /// `ChatContext.insert`: after the last item created no later. A revised item replaces its
    /// earlier telling in place, including a restored transcript or tool call.
    fn add(&mut self, item: &ChatItem, host: HostRef) {
        let id = item.id().to_owned();
        if let Some(told) = self.history.iter_mut().find(|told| told.id == id) {
            told.host = host;
            told.created_at = item.created_at();
            return;
        }
        let created_at = item.created_at();
        let at = self.history.iter().rposition(|i| i.created_at <= created_at).map_or(0, |i| i + 1);
        self.history.insert(at, Item { id, created_at, host });
    }

    fn reload(&mut self, items: &[ChatItem], hosts: Vec<HostRef>) {
        if hosts.len() != items.len() {
            return;
        }
        self.history = items
            .iter()
            .zip(hosts)
            .map(|(item, host)| Item {
                id: item.id().to_owned(),
                created_at: item.created_at(),
                host,
            })
            .collect();
    }
}

impl DeliveredState for SessionState {}

impl lk_agents_abi::voice::session_effects::SessionState for SessionState {
    fn history(&self) -> Vec<HostRef> {
        self.history.iter().map(|item| item.host.clone()).collect()
    }

    fn agent_state(&self) -> AgentState {
        self.agent_state
    }

    fn user_state(&self) -> UserState {
        self.user_state
    }
}

/// The latest delivered state, advanced by the host drain and read by the session.
#[derive(Clone, Default)]
pub struct Delivered(Arc<Mutex<Arc<SessionState>>>, HeldTurn);

/// The user turn the host holds, from `start_user_turn()` until its `end()` answered, its
/// `cancel()`, or its delivered `user_turn_ended`: while held, another start is refused.
#[derive(Clone, Default)]
pub struct HeldTurn(Arc<Mutex<Option<u64>>>);

impl HeldTurn {
    /// Whether `id` is held now; `false`: another turn is.
    pub fn claim(&self, id: u64) -> bool {
        let mut held = self.0.lock();
        if held.is_some() {
            return false;
        }
        *held = Some(id);
        true
    }

    pub fn release(&self, id: u64) {
        let mut held = self.0.lock();
        if *held == Some(id) {
            *held = None;
        }
    }
}

impl Delivered {
    pub fn held_turn(&self) -> HeldTurn {
        self.1.clone()
    }

    pub fn latest(&self) -> Arc<SessionState> {
        Arc::clone(&self.0.lock())
    }

    /// The history the session starts on, before its first event.
    pub(super) fn open(
        &self,
        events: &dyn SessionEvents,
        items: &[ChatItem],
        thread: Option<&str>,
    ) {
        let hosts = host_items(events, thread, items);
        self.publish(|state| state.reload(items, hosts));
    }

    /// Applies `wire`, filling in the host's object for an added item, and returns the state it
    /// leaves.
    pub(super) fn apply(
        &self,
        events: &dyn SessionEvents,
        wire: &mut HostWire,
        thread: Option<&str>,
    ) -> Arc<SessionState> {
        match wire {
            HostWire::ItemAdded(added) => {
                if let Some(host) =
                    host_items(events, thread, std::slice::from_ref(&added.item)).pop()
                {
                    added.host_item = Some(host.clone());
                    self.publish(|state| state.add(&added.item, host));
                }
            }
            HostWire::HistoryReloaded(reloaded) => {
                let hosts = host_items(events, thread, &reloaded.items);
                self.publish(|state| state.reload(&reloaded.items, hosts));
            }
            HostWire::AgentStateChanged(changed) => {
                self.publish(|state| state.agent_state = changed.new_state)
            }
            HostWire::UserStateChanged(changed) => {
                self.publish(|state| state.user_state = changed.new_state)
            }
            HostWire::UserTurnEnded(ended) => self.1.release(ended.turn_id),
            _ => {}
        }
        self.latest()
    }

    fn publish(&self, change: impl FnOnce(&mut SessionState)) {
        let mut next = SessionState::clone(&self.latest());
        change(&mut next);
        // The replaced state's host objects are released after the guard.
        let replaced = std::mem::replace(&mut *self.0.lock(), Arc::new(next));
        drop(replaced);
    }
}

/// The host's objects for `items`; none when the host made none, and the history keeps what it
/// had.
fn host_items(
    events: &dyn SessionEvents,
    thread: Option<&str>,
    items: &[ChatItem],
) -> Vec<HostRef> {
    if items.is_empty() {
        return Vec::new();
    }
    match events.history_items(items.to_vec()) {
        Ok(hosts) if hosts.len() == items.len() => hosts,
        // A host that keeps no objects (a simulation's) has no history to read.
        Ok(_) => Vec::new(),
        Err(error) => {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (crate::telemetry::log_keys::THREAD_ID) = thread, (crate::telemetry::log_keys::CHANNEL) = crate::telemetry::VOICE_CHANNEL, error = error.to_string().as_str(); "the host made no history items");
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lk_agents_abi::{ChatMessage, RefRegistry, Role};

    struct HostObjects;

    impl RefRegistry for HostObjects {
        fn release(&self, _: u64) {}
    }

    #[test]
    fn a_revised_message_replaces_its_host_object_without_duplicating_history() {
        let registry: Arc<dyn RefRegistry> = Arc::new(HostObjects);
        let mut state = SessionState::default();
        let message = |text| {
            ChatItem::Message(ChatMessage::text("input", Role::User, text, SystemTime::UNIX_EPOCH))
        };
        state.add(&message(""), HostRef::new(1, &registry));
        state.add(&message("Can you hear me?"), HostRef::new(2, &registry));
        let history = lk_agents_abi::voice::session_effects::SessionState::history(&state);
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].id(), 2, "the host reads the accepted final transcript");
    }
}
