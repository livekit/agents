//! What a realtime socket's fake server refused.

use super::{Observed, Recording};

/// A client frame the realtime server refused, or a request it answered from the wrong state
/// (`fakes::realtime::server`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Breach {
    /// Refused with an `error` event. `knowing`: when the client sent it, it had already been told
    /// what makes it invalid (the response it cancels was done, the one it asks over had been
    /// created, the item it names never was); otherwise it raced an event still on the wire.
    Refused { event: String, code: &'static str, why: &'static str, knowing: bool },
    /// A response asked for while the conversation ended in a function call without its output,
    /// whose output the client sent afterwards: the reply read the conversation without it.
    AskedBeforeOutput { response: String, request: Option<String>, call_id: String },
    /// A client `response.cancel` stopped the server's answer to the person's turn (its VAD ended
    /// the turn and replied), before any of its audio and with no onset told over it: the server
    /// saw no reason for it.
    /// `generation` is the reply as the run knows it (`Kind::Generation`), once the client was
    /// told of it; `None` is a cancel landing on a reply the client never heard of.
    CancelledUnprompted { response: String, generation: Option<u32> },
}

impl Recording {
    /// The n-th realtime socket's server refused a frame, or answered from the wrong state.
    pub fn record_breach(&mut self, at: Observed, socket: u32, breach: Breach) {
        self.breaches.push((at, socket, breach));
    }
}
