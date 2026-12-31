use std::collections::BTreeMap;

use lk_agents_voice::{
    events::{SessionEvent, ToolEndStatus, ToolLifecycle},
    trace::Step,
};

use crate::{
    authored::Authored,
    check::{Check, Contract, Rule, Subject},
    input::{AgentText, Input, Ref, ToolAnswer},
    record::{Detail, Kind, Recording},
};

// `ctx.update()` reaches the driver directly while the detach is heard in the model's order, so an
// update can arrive first and must wait for it, not be dropped. Updates are told as
// `<item_id>_update_<n>`, the final as `<item_id>_final`; provider IDs can repeat.

pub struct ToolUpdatesAreTold;

impl Rule for ToolUpdatesAreTold {
    const CONTRACT: Contract = Contract {
        id: "tool_updates_are_told",
        guarantee: "Every update and the final result a background tool sends are told to the host, even when they arrive before its step's join heard it detach.",
        examples: &[an_update_told, a_first_update_detaches, progress_before_body_detaches],
        counterexamples: &[an_update_dropped],
        probe: None,
    };

    fn on_complete(r: &Recording, check: &mut Check) {
        if r.inputs_view().closing_asked_at().is_some() {
            return;
        }
        let mut sent = BTreeMap::new();
        let mut detach = BTreeMap::new();
        for applied in r.inputs_view().accepted() {
            let (tool, progress, end) = match &applied.input {
                Input::ToolAnswered { tool, answer: ToolAnswer::Detached, text } => {
                    detach.insert(tool.nth, text.0.as_str());
                    continue;
                }
                Input::ToolUpdate { tool, progress, end } => (tool, progress, end),
                _ => continue,
            };
            let Some(Detail::Tool { item_id, .. }) =
                r.resource(Kind::Tool, tool.nth).map(|t| t.detail().clone())
            else {
                continue;
            };
            let entry = sent.entry(item_id).or_insert((
                tool.nth,
                0,
                0,
                progress.as_ref().map(|p| p.0.as_str()),
            ));
            match (progress, end) {
                // A body that has returned sends nothing more; the case may still draw one.
                (Some(_), _) if entry.2 > 0 => {}
                (Some(_), _) => entry.1 += 1,
                (None, ToolAnswer::Detached) => {}
                (None, _) => entry.2 += 1,
            }
        }
        // Per call: updates and finals told, cancelled, and whether it was heard to detach.
        let mut told: BTreeMap<String, (u32, u32, bool, bool)> = BTreeMap::new();
        for (_, step) in r.journal() {
            let Step::Emitted(SessionEvent::ToolExecutionUpdated(update)) = step else { continue };
            match update {
                ToolLifecycle::Updated { id, message, .. } => {
                    if let Some((nth, _, _, first)) = sent.get(id) {
                        let entry = told.entry(id.clone()).or_default();
                        entry.3 = true;
                        // A queued body answer can lose the race to the first ctx.update().
                        // That progress is then delivered under the call's own ID.
                        if *first == Some(message.as_str()) && detach.get(nth).copied() != *first {
                            entry.0 += 1;
                        }
                    } else if let Some((item_id, occurrence)) = id.rsplit_once("_update_")
                        && occurrence.parse::<u32>().is_ok()
                        && sent.contains_key(item_id)
                    {
                        told.entry(item_id.into()).or_default().0 += 1;
                    }
                }
                ToolLifecycle::Ended { id, status, .. } => {
                    let (item_id, final_update) = match id.strip_suffix("_final") {
                        Some(item_id) if sent.contains_key(item_id) => (item_id, true),
                        _ if sent.contains_key(id) => (id.as_str(), false),
                        _ => continue,
                    };
                    let entry = told.entry(item_id.into()).or_default();
                    if *status == ToolEndStatus::Cancelled {
                        entry.2 = true;
                    } else if final_update {
                        entry.1 += 1;
                    }
                }
                _ => {}
            }
        }
        for (call_id, (nth, updates, finals, _)) in sent {
            let (got_updates, got_finals, cancelled, detached) =
                told.get(&call_id).copied().unwrap_or_default();
            // A body only updates once it has detached (its first update is the detach); one
            // never heard to detach was cut first, or ended without detaching.
            if cancelled || !detached {
                continue;
            }
            let subject = Subject::Resource(Kind::Tool, nth);
            check.expect_with(subject.clone(), got_updates >= updates, || {
                format!("{call_id} sent {updates} updates, the host was told {got_updates}")
            });
            check.expect_with(subject, got_finals >= finals.min(1), || {
                format!("{call_id} sent its final, the host was never told it ended")
            });
        }
    }
}

fn update(id: &str, message: &str) -> Step {
    Step::Emitted(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Updated {
        id: id.into(),
        call_id: "c1".into(),
        message: message.into(),
    }))
}

fn sent() -> Authored {
    Authored::new()
        .tool_call("c1", 1)
        .sent(Input::ToolAnswered {
            tool: Ref::new(0),
            answer: ToolAnswer::Detached,
            text: AgentText("started".into()),
        })
        .sent(Input::ToolUpdate {
            tool: Ref::new(0),
            progress: Some(AgentText("half way".into())),
            end: ToolAnswer::Return,
        })
}

/// The update arrives before the detach is heard, and is told after it.
fn an_update_told() -> Recording {
    sent()
        .journal(update("item_c1", "started"))
        .journal(update("item_c1_update_1", "half way"))
        .done()
}

/// The body's first `ctx.update()` is its detach, told under the call's own id; its second is
/// its first later update.
fn a_first_update_detaches() -> Recording {
    let progress = |text: &str| Input::ToolUpdate {
        tool: Ref::new(0),
        progress: Some(AgentText(text.into())),
        end: ToolAnswer::Return,
    };
    Authored::new()
        .tool_call("c1", 1)
        .sent(progress("started"))
        .sent(progress("half way"))
        .journal(update("item_c1", "started"))
        .journal(update("item_c1_update_1", "half way"))
        .done()
}

/// The body and its progress are ready together. The progress releases the caller.
fn progress_before_body_detaches() -> Recording {
    sent().journal(update("item_c1", "half way")).done()
}

/// The update arrives before the detach is heard, and is lost.
fn an_update_dropped() -> Recording {
    sent().journal(update("item_c1", "started")).done()
}
