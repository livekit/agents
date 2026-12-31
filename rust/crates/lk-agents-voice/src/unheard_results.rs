//! The results the person has not heard, kept until a reply about them plays to its end.

use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::generation::{INSTRUCTIONS_MESSAGE_ID, PlanSpec, Request};
use lk_agents_abi::{ChatItem, ChatMessage, FunctionCallOutput, Role};
use std::collections::BTreeMap;
use std::time::SystemTime;

// the note quotes at most this tail of the heard reply
const HEARD_MAX_CHARS: usize = 200;
// the note is per request, never saved
const NOTE_ID: &str = "lk.unheard_results_note";
// user turns a result is kept for at most, so the person can move on from it
const TURNS: u32 = 3;

#[derive(Debug, Clone)]
struct Unheard {
    output_id: String,
    text: String,
    arrived_at: SystemTime,
    turns: u32,
}

/// Outputs that ask for a reply, until a reply whose request held them plays to its end with words.
#[derive(Debug, Default, Clone)]
pub(crate) struct UnheardResults {
    results: Vec<Unheard>,
    /// What the person heard of the reply that left the results, `None` until a reply does.
    heard: Option<String>,
    in_user_turn: bool,
    /// The last message counted; one planned again, or recorded once planned, is the same turn.
    counted: Option<String>,
    /// The outputs each speech's current step can tell, by id with the text its request held,
    /// until the step is judged.
    replies: BTreeMap<SpeechId, BTreeMap<String, String>>,
}

impl UnheardResults {
    /// An output that asks for a reply is a result, listed once with the text it has now.
    pub(crate) fn add(&mut self, output: &FunctionCallOutput) {
        if !output.reply_required {
            return;
        }
        // a step whose request held the earlier text does not tell this one
        self.results.retain(|r| r.output_id != output.id);
        for about in self.replies.values_mut() {
            about.remove(&output.id);
        }
        self.results.push(Unheard {
            output_id: output.id.clone(),
            text: output.output.clone(),
            arrived_at: output.created_at,
            turns: 0,
        });
    }

    /// The application replaced the history `was` with `now`: a result it removed goes, and one it
    /// edited has its new text, which no step planned before tells.
    pub(crate) fn history_replaced(&mut self, was: &[ChatItem], now: &[ChatItem]) {
        self.results.retain_mut(|r| {
            let Some(ChatItem::FunctionCallOutput(output)) =
                now.iter().find(|item| item.id() == r.output_id)
            else {
                // a history that never held the result, as after a hand-off, did not remove it
                return !was.iter().any(|item| item.id() == r.output_id);
            };
            r.text.clone_from(&output.output);
            true
        });
        if self.results.is_empty() {
            self.heard = None;
        }
    }

    /// The person said something: each result goes after its own fourth turn.
    pub(crate) fn user_message(&mut self, message: &ChatMessage) {
        // what the person said before a result arrived is not about it
        let about = |r: &Unheard| r.arrived_at <= message.created_at;
        if !self.results.iter().any(about)
            || message.raw_text_content().is_none_or(|text| text.is_empty())
            || self.counted.as_ref() == Some(&message.id)
        {
            return;
        }
        self.counted = Some(message.id.clone());
        // messages with no reply between them are one turn
        if !self.in_user_turn {
            self.in_user_turn = true;
            for result in self.results.iter_mut().filter(|r| about(r)) {
                result.turns += 1;
            }
            self.results.retain(|r| r.turns <= TURNS);
            if self.results.is_empty() {
                self.heard = None;
            }
        }
    }

    /// `speech` plans its next step with `request`. The step is about the results the request
    /// holds, or all of them when it has the note.
    pub(crate) fn plan(
        &mut self,
        speech: SpeechId,
        spec: &PlanSpec,
        request: &mut Request,
        now: SystemTime,
    ) {
        if spec.presents {
            return;
        }
        // the person's message can drop results here, and counts for good once it is recorded
        let mut seen = self.clone();
        if let Some(message) = spec.new_message.as_ref().filter(|m| m.role == Role::User) {
            seen.user_message(message);
        }
        let note = seen.note();
        let items = &request.chat_ctx.items;
        let held =
            |r: &&Unheard| note.is_some() || items.iter().any(|item| item.id() == r.output_id);
        let about = seen.results.iter().filter(held);
        let about = about.map(|r| (r.output_id.clone(), r.text.clone())).collect();
        self.replies.insert(speech, about);
        if let Some(note) = note {
            let items = &mut request.chat_ctx.items;
            // this reply's own instructions still end the request
            let closing = format!("{INSTRUCTIONS_MESSAGE_ID}.turn");
            let at = items.len() - usize::from(items.last().is_some_and(|i| i.id() == closing));
            items.insert(at, ChatMessage::text(NOTE_ID, Role::System, note, now).into());
        }
    }

    /// The step `speech` was planned for will not be told to the person.
    pub(crate) fn forget(&mut self, speech: SpeechId) {
        self.replies.remove(&speech);
    }

    /// No model sees the request of `speech`: its step tells no result, and still ends the turn.
    pub(crate) fn model_skipped(&mut self, speech: SpeechId) {
        if let Some(about) = self.replies.get_mut(&speech) {
            about.clear();
        }
    }

    /// The planned step of `speech` ended, having played `text`.
    pub(crate) fn reply_ended(&mut self, speech: SpeechId, text: &str, cut: bool) {
        let Some(about) = self.replies.remove(&speech) else { return };
        self.in_user_turn = false;
        if !self.results.iter().any(|r| about.contains_key(&r.output_id)) {
            return;
        }
        // a result edited since the step was planned is not told
        let told = |r: &Unheard| about.get(&r.output_id) == Some(&r.text);
        let text = text.trim();
        if cut {
            // a reply cut off before a word adds nothing to what the person heard
            if !text.is_empty() || self.heard.is_none() {
                self.heard = Some(text.to_owned());
            }
        } else if !text.is_empty() && self.results.iter().any(told) {
            self.results.retain(|r| !told(r));
            self.heard = None;
        }
    }

    /// The note for the next reply, while a reply left the results unheard.
    pub(crate) fn note(&self) -> Option<String> {
        let heard = self.heard.as_deref()?;
        let results: Vec<String> = self
            .results
            .iter()
            .enumerate()
            .map(|(i, r)| format!("{}. \"{}\"", i + 1, r.text))
            .collect();
        let heard = match heard.char_indices().rev().nth(HEARD_MAX_CHARS - 1) {
            _ if heard.is_empty() => "They heard none of that reply.".to_owned(),
            Some((at, _)) if at > 0 => format!("They heard up to: \"...{}\"", &heard[at..]),
            _ => format!("They heard up to: \"{heard}\""),
        };
        let results = results.join("\n");
        Some(format!(
            "Your last reply may not have told the user these results:\n{results}\n{heard}\nIf that already told them a result, don't repeat it. In your next reply, tell them the rest in your own words. The calls behind these results are done, so don't make them again."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lk_agents_abi::ChatContext;
    use std::time::{Duration, UNIX_EPOCH};

    const SPEECH: SpeechId = SpeechId(1);

    impl UnheardResults {
        pub(crate) fn is_empty(&self) -> bool {
            self.results.is_empty()
        }
    }

    fn at(secs: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(secs)
    }

    fn failed(results: &mut UnheardResults) {
        results.add(&FunctionCallOutput::new("c1_out", "c1", "FAILED", false, at(1)));
    }

    fn plan_on(results: &mut UnheardResults, record: &ChatContext, secs: u64) {
        let spec = PlanSpec::default();
        let mut request = spec.plan(record, "", at(secs));
        results.plan(SPEECH, &spec, &mut request, at(secs));
    }

    /// A reply planned on a request that holds the output.
    fn plan(results: &mut UnheardResults) {
        let output = FunctionCallOutput::new("c1_out", "c1", "FAILED", false, at(1));
        plan_on(results, &ChatContext::new(vec![output.into()]), 2);
    }

    fn cut(results: &mut UnheardResults, text: &str) -> Option<String> {
        plan(results);
        results.reply_ended(SPEECH, text, true);
        results.note()
    }

    fn user(results: &mut UnheardResults, text: &str, secs: u64) {
        results.user_message(&ChatMessage::text(text, Role::User, text, at(secs)));
    }

    /// Results stay unheard after a cut-off reply until one plays out; a cut before a word keeps
    /// what was heard.
    #[test]
    fn results_stay_unheard_after_a_cut_off_reply_until_one_plays_out() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        let note = cut(&mut results, "Unfortunately,").unwrap();
        assert!(note.contains("1. \"FAILED\"\nThey heard up to: \"Unfortunately,\""), "{note}");

        assert_eq!(cut(&mut results, "").as_ref(), Some(&note));

        plan(&mut results);
        results.reply_ended(SPEECH, "It failed.", false);
        assert_eq!(results.note(), None);
        assert!(results.is_empty());
    }

    /// A reply no model saw tells nothing, and the person's next words are a new turn.
    #[test]
    fn a_skipped_model_tells_nothing_and_ends_the_turn() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        let note = cut(&mut results, "The");
        for turn in 1..=4 {
            assert_eq!(results.note(), note, "turn {turn}");
            user(&mut results, &format!("Turn {turn}."), 10 * turn);
            plan(&mut results);
            results.model_skipped(SPEECH);
            results.reply_ended(SPEECH, "I can't help with that.", false);
        }
        assert!(results.is_empty());
    }

    /// A reply planned before a result arrived is not about it.
    #[test]
    fn a_reply_planned_before_the_results_is_not_about_them() {
        let mut results = UnheardResults::default();
        plan_on(&mut results, &ChatContext::new(Vec::new()), 0);
        failed(&mut results);
        results.reply_ended(SPEECH, "Checking.", true);
        assert_eq!(results.note(), None);
        assert_eq!(results.results.len(), 1);
    }

    /// A result written over an earlier output is not told by the reply that held the earlier one.
    #[test]
    fn a_result_written_over_an_output_takes_its_place() {
        let mut results = UnheardResults::default();
        results.add(&FunctionCallOutput::new("c1_out", "c1", "Not confirmed.", false, at(1)));
        plan(&mut results);
        failed(&mut results);
        results.reply_ended(SPEECH, "I will check.", false);
        let note = cut(&mut results, "It").unwrap();
        assert!(note.contains("1. \"FAILED\"") && !note.contains("Not confirmed."), "{note}");
    }

    /// A result the history lacked takes the text it comes back with.
    #[test]
    fn a_result_given_back_edited_is_quoted_as_it_is_now() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        let edited = FunctionCallOutput::new("c1_out", "c1", "[hidden]", false, at(1));
        results.history_replaced(&[], &[edited.into()]);
        let note = cut(&mut results, "The").unwrap();
        assert!(note.contains("1. \"[hidden]\""), "{note}");
    }

    /// A reply planned before the history was replaced tells a result only if its text stayed.
    #[test]
    fn a_reply_planned_before_an_edit_does_not_tell_the_edited_result() {
        for (text, told) in [("FAILED", true), ("[hidden]", false)] {
            let mut results = UnheardResults::default();
            failed(&mut results);
            plan(&mut results);
            let output = |text| FunctionCallOutput::new("c1_out", "c1", text, false, at(1)).into();
            results.history_replaced(&[output("FAILED")], &[output(text)]);
            results.reply_ended(SPEECH, "It failed.", false);
            assert_eq!(results.is_empty(), told, "{text}");
        }
    }

    /// A cut reply planned before an edit leaves a note with the new text and the words that played.
    #[test]
    fn a_cut_reply_planned_before_an_edit_leaves_a_note() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        plan(&mut results);
        let output = |text| FunctionCallOutput::new("c1_out", "c1", text, false, at(1)).into();
        results.history_replaced(&[output("FAILED")], &[output("[hidden]")]);
        results.reply_ended(SPEECH, "Unfortunately,", true);
        let note = results.note().unwrap_or_default();
        assert!(note.contains("1. \"[hidden]\"\nThey heard up to: \"Unfortunately,\""), "{note}");
    }

    /// A reply that plays out after an edit leaves the note an earlier cut gave the edited result.
    #[test]
    fn a_reply_planned_before_an_edit_does_not_end_the_note() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        cut(&mut results, "Unfortunately,");
        plan(&mut results);
        let output = |text| FunctionCallOutput::new("c1_out", "c1", text, false, at(1)).into();
        results.history_replaced(&[output("FAILED")], &[output("[hidden]")]);
        results.reply_ended(SPEECH, "It failed.", false);
        assert!(results.note().is_some_and(|note| note.contains("1. \"[hidden]\"")));
    }

    /// The instructions of a reply end its request, after the note.
    #[test]
    fn a_note_comes_before_the_replys_own_instructions() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        let note = cut(&mut results, "The");
        let spec = PlanSpec { turn_instructions: Some("Be brief.".into()), ..Default::default() };
        let mut request = spec.plan(&ChatContext::new(Vec::new()), "", at(3));
        results.plan(SPEECH, &spec, &mut request, at(3));
        let texts = request.chat_ctx.items.iter().map(|i| i.as_message()?.raw_text_content());
        assert_eq!(texts.collect::<Vec<_>>(), [note, Some("Be brief.".into())]);
    }

    /// The note quotes the last 200 characters of what was heard.
    #[test]
    fn a_note_quotes_the_tail_of_a_long_heard_reply() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        let heard = format!("{}{}", "a".repeat(100), "b".repeat(200));
        let note = cut(&mut results, &heard).unwrap();
        assert!(note.contains(&format!("They heard up to: \"...{}\"", "b".repeat(200))), "{note}");
    }

    /// A result's own text is quoted as it is.
    #[test]
    fn a_note_quotes_a_result_that_reads_like_a_placeholder() {
        let mut results = UnheardResults::default();
        results.add(&FunctionCallOutput::new("c1_out", "c1", "{heard} {results}", false, at(1)));
        let note = cut(&mut results, "The").unwrap();
        assert!(note.contains("1. \"{heard} {results}\"\nThey heard up to: \"The\""), "{note}");
    }

    /// The results are dropped on the fourth user turn; messages with no reply between are one.
    #[test]
    fn results_are_kept_for_three_user_turns_at_most() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        let turns =
            [&["Reschedule."][..], &["Tuesday.", "In the morning."], &["At ten."], &["Bye."]];
        for (turn, said) in turns.iter().enumerate() {
            cut(&mut results, "The");
            for (i, text) in said.iter().enumerate() {
                user(&mut results, text, 10 * turn as u64 + 3 + i as u64);
            }
            assert_eq!(results.is_empty(), turn == 3, "turn {turn}");
        }
    }

    /// A message that cuts a reply is planned as its answer starts, and again once the cut reply
    /// is recorded: it is one turn.
    #[test]
    fn a_message_planned_again_counts_one_turn() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        for turn in 1..=4 {
            plan(&mut results);
            let said = ChatMessage::text(format!("user_{turn}"), Role::User, "Sorry?", at(9));
            let spec = PlanSpec { new_message: Some(said), ..Default::default() };
            let answer = SpeechId(1 + turn);
            let mut request = spec.plan(&ChatContext::new(Vec::new()), "", at(9));
            results.plan(answer, &spec, &mut request, at(9));
            results.user_message(spec.new_message.as_ref().unwrap());
            results.reply_ended(SPEECH, "The", true);
            results.plan(answer, &spec, &mut request, at(9));
            assert_eq!(results.is_empty(), turn == 4, "turn {turn}");
            results.reply_ended(answer, "It", true);
        }
    }

    /// Words planned ahead of their turn and then dropped do not use up a result's last turn.
    #[test]
    fn a_dropped_turn_does_not_expire_a_result() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        for turn in 1..=3 {
            cut(&mut results, "The");
            user(&mut results, &format!("Turn {turn}."), 10 * turn);
        }
        let note = cut(&mut results, "The");
        let said = ChatMessage::text("early", Role::User, "Hmm.", at(40));
        let spec = PlanSpec { new_message: Some(said), ..Default::default() };
        let mut request = spec.plan(&ChatContext::new(Vec::new()), "", at(40));
        results.plan(SPEECH, &spec, &mut request, at(40));
        assert_eq!(request.chat_ctx.items.len(), 1, "its own request is past the last turn");
        results.forget(SPEECH);
        assert_eq!(results.note(), note);
    }

    /// A result no request holds, as after a hand-off, goes on its own fourth turn while newer
    /// ones arrive and are told.
    #[test]
    fn a_newer_result_does_not_keep_an_older_one() {
        let mut results = UnheardResults::default();
        failed(&mut results);
        for turn in 1..=4 {
            user(&mut results, &format!("Balance {turn}?"), 10 * turn);
            let id = format!("balance_{turn}");
            let output = FunctionCallOutput::new(id, "c2", "Ten.", false, at(10 * turn + 1));
            results.add(&output);
            plan_on(&mut results, &ChatContext::new(vec![output.into()]), 10 * turn + 2);
            results.reply_ended(SPEECH, "It is ten.", false);
            assert_eq!(results.is_empty(), turn == 4, "turn {turn}");
        }
    }
}
