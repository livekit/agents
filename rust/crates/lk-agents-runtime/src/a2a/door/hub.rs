use std::collections::HashMap;
use std::sync::{Arc, Weak};

use lk_agents_abi::a2a::turn::TurnEvent;
use lk_agents_abi::errors::HostError;
use lk_agents_core::a2a::TurnResult;

use super::stream::{Publisher, event_task};

/// This worker's open responses by the thread and task they follow: whichever request's run
/// executes a task publishes to them. It holds no events, only the followers; a publisher's
/// entry goes with it.
#[derive(Default)]
pub struct Hub(parking_lot::Mutex<Followers>);

/// The responses following each (thread, task).
type Followers = HashMap<(String, String), Vec<Weak<Publisher>>>;

impl Hub {
    /// `publisher` follows `task_id` of its thread from now on.
    pub fn follow(&self, task_id: &str, publisher: &Arc<Publisher>) {
        let mut followers = self.0.lock();
        followers.retain(|_, list| {
            list.retain(|follower| follower.strong_count() > 0);
            !list.is_empty()
        });
        let key = (publisher.context().to_owned(), task_id.to_owned());
        followers.entry(key).or_default().push(Arc::downgrade(publisher));
    }

    /// The turn took the task a message names: the responses following the message's receipt
    /// follow that task from now on, and announce it.
    pub async fn take(&self, context: &str, receipt: &str, task_id: &str) {
        let taken: Vec<_> = {
            let mut followers = self.0.lock();
            let Some(list) = followers.remove(&(context.to_owned(), receipt.to_owned())) else {
                return;
            };
            let taken = list.iter().filter_map(Weak::upgrade).collect();
            followers.entry((context.to_owned(), task_id.to_owned())).or_default().extend(list);
            taken
        };
        for publisher in taken {
            publisher.announce(task_id).await;
        }
    }

    /// The task's live followers, read under the lock and published to after it.
    fn followers(&self, context: &str, task_id: &str) -> Vec<Arc<Publisher>> {
        let followers = self.0.lock();
        let list = followers.get(&(context.to_owned(), task_id.to_owned()));
        list.map(|list| list.iter().filter_map(Weak::upgrade).collect()).unwrap_or_default()
    }

    pub async fn event(&self, context: &str, event: &TurnEvent) {
        for publisher in self.followers(context, event_task(event)) {
            publisher.event(event).await;
        }
    }

    /// Accepted when at least one follower took the handoff.
    pub async fn exact(
        &self,
        context: &str,
        task_id: &str,
        message: &lk_agents_abi::ChatMessage,
    ) -> Result<(), HostError> {
        let mut outcome = Err(HostError::new("the exact A2A output has no live observer"));
        for publisher in self.followers(context, task_id) {
            match publisher.exact(task_id, message).await {
                Ok(()) => outcome = Ok(()),
                Err(error) if outcome.is_err() => outcome = Err(error),
                Err(_) => {}
            }
        }
        outcome
    }

    /// The task asked or ended: each response following it says so and ends.
    pub async fn finish(&self, context: &str, result: &TurnResult) {
        for publisher in self.followers(context, &result.task.task_id) {
            publisher.finish(result).await;
        }
    }
}
