use std::marker::PhantomData;

pub(crate) mod calibration;
pub(crate) mod sampling;
pub(crate) mod tools;

use fastrand::Rng;

use lk_agents_abi::{
    Vocabulary,
    utils::vocabulary::{Coverage, Covers},
};
use lk_agents_voice::agent_session::{
    IoKind, activity_command_vocabulary as activity, assert_command_is_covered,
    command_vocabulary as command, speech_command_vocabulary as speech,
    turn_command_vocabulary as turn,
};
use lk_agents_voice::amd::amd_command_vocabulary as amd;

use crate::record::{Kind, Live, Recording};

// This file defines the voice fuzzer's input space and payload distributions. Changing a table
// row, a corpus, or a `Make` implementation changes which situations random exploration reaches.
// Handwritten cases use the same `Input` enum but can supply values outside these distributions.
// See [a handwritten playback case](../../tests/regressions/speech/playback.rs), in
// `console_reply_plays_out::a_console_say_finishes_on_the_cli_receipt`.
//
// Start with the `inputs!` table below: each row declares an action or external event, its payload
// types, and optional hints about resources it can open. For example:
//
//     LlmText { chat: Ref<Chat>, text: AgentText };
//
// `Input::available` samples one candidate per eligible row. `Ref<Chat>` picks a live chat;
// without one, this row has no candidate. `AgentText` picks from `AGENT_TURNS`. Field samplers
// therefore define both payload distributions and resource availability.
//
// Candidate generation is adversarial exploration, not a probability model of human behavior:
// - Field samplers named with `=>` choose explicit API boundary cases or use observed run facts.
//   Milliseconds and counts do not have implicit sampling behavior.
// - Normal conversation actors use configured defaults, measured provider timing and coherent
//   workflows. For example, keypad workflows define their exact expected keys and length.
// - Playback progress comes from elapsed playback and received audio, not arbitrary positions.
// - Text corpora and `plain_enum!` enumerate coverage cases, not usage frequencies.
// - `Ref<K>` samples live resources; `Gone<K>` explicitly samples previously closed ones.
// - `opens [...]` helps search reach missing resource kinds; `never true` reserves runner inputs.
//
// This is not the complete distribution of a conversation: `search/` chooses among candidates,
// supplies actor-specific inputs, and controls timing and setup. More payload choices do not give
// a row more candidates. A candidate is an attempt, not a promise that production will accept it.
// `drive/apply/` executes inputs; rules judge observations independently of how inputs were chosen.
//
// Sampling uses the run's seeded RNG. Row and field order, corpus contents, and random draws all
// affect seed replay, even when an edit leaves the set of possible inputs unchanged.

/// The n-th resource of kind `K` this run opened, counting from zero: an index rather than an
/// identity, so a case reproduces although ids differ per run.
pub struct Ref<K> {
    pub nth: u32,
    kind: PhantomData<fn() -> K>,
}

impl<K> Ref<K> {
    pub fn new(nth: u32) -> Self {
        Ref { nth, kind: PhantomData }
    }
}

impl<K> Clone for Ref<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for Ref<K> {}
impl<K> PartialEq for Ref<K> {
    fn eq(&self, other: &Self) -> bool {
        self.nth == other.nth
    }
}
impl<K: Resource> std::fmt::Debug for Ref<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}#{}", K::KIND, self.nth)
    }
}

/// The n-th resource of kind `K` this run opened and has since closed: what a late answer names.
pub struct Gone<K> {
    pub nth: u32,
    kind: PhantomData<fn() -> K>,
}

impl<K> Gone<K> {
    pub fn new(nth: u32) -> Self {
        Gone { nth, kind: PhantomData }
    }
}

impl<K> Clone for Gone<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for Gone<K> {}
impl<K> PartialEq for Gone<K> {
    fn eq(&self, other: &Self) -> bool {
        self.nth == other.nth
    }
}
impl<K: Resource> std::fmt::Debug for Gone<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gone {:?}#{}", K::KIND, self.nth)
    }
}

impl<K: Resource> Make for Gone<K> {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        let live = s.live().of(K::KIND);
        let gone: Vec<u32> = (0..s.live().opened(K::KIND)).filter(|n| !live.contains(n)).collect();
        (!gone.is_empty()).then(|| Gone::new(*s.pick(&gone)))
    }
}

/// A kind of thing a run can open. The marker types are what `Ref` is parameterised by.
pub trait Resource {
    const KIND: Kind;
}

macro_rules! resources {
    ($($name:ident),* $(,)?) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name;
        impl Resource for $name {
            const KIND: Kind = Kind::$name;
        }
    )*};
}

resources!(
    Speech,
    Answer,
    Hold,
    Filler,
    Hook,
    Chat,
    Tts,
    Stt,
    Vad,
    Eot,
    Prediction,
    Interruption,
    Mic,
    Utterance,
    Tool,
    Segment,
    Stream,
    Output,
    Video,
    Realtime,
    Generation,
    AmdTurn,
    AmdAsk
);

// Realistic on purpose: normalisation, tokenisation and chunk boundaries are where a driver
// goes wrong.

/// What the agent says.
pub const AGENT_TURNS: &[&str] = &[
    "Sure, I can help with that.",
    "Let me pull up your account -- one moment.",
    "I found three appointments: Tuesday at 9, Wednesday at 2:30, and Friday at 11 a.m. Which works best?",
    "Okay. I've cancelled the 2:30 and moved you to Friday. You'll get a confirmation by text.",
    "I'm sorry, I didn't catch that. Could you say the last four digits again?",
    "Your balance is $1,204.55 as of today, and the next payment of $87.20 is due on 03/14.",
    "That's outside what I can do here, so I'll pass you to someone who can.",
    // Unnormalised on purpose.
    "Dr. Alvarez is at 1600 Pennsylvania Ave. NW, Ste. 200 -- call (202) 555-0147 ext. 12.",
    "Ref #A1B2-C3D4; ETA ~15 min; cost is EUR 12.50 (approx. USD 13.60).",
    "Yes... no, wait -- actually, let me check that again.",
    // Markdown and emoji, which the voice must never be given.
    "# Your options\n\n1. **Upgrade** to _Premium_ \u{1F680}\n2. Keep `basic` -- see [the plan](https://example.com/plans).\n",
    "Done \u{2705} Your refund of ~~$40~~ **$45** is on its way! \u{1F389}\u{1F44D}\u{1F3FD}",
    "> Note: *the office is closed* on Monday.\n- Tuesday 9-5\n- Wednesday 9-1 \u{2615}",
    "",
];

/// What the caller says.
pub const USER_TURNS: &[&str] = &[
    "yeah hi um I'm calling about my order",
    "can you hear me",
    "no no not that one, the other one",
    "uh let me think... okay so it was last tuesday I think? maybe wednesday",
    "WAIT stop stop stop",
    "my number is five five five, oh one four seven",
    "what",
    "okay thanks bye",
    "",
];

/// Agent identities and vocabulary for the order-support application fixtures.
pub const INSTRUCTIONS: &[&str] = &[
    "Help the caller with their order. Use get_order_status before reporting its status.",
    "Help with billing questions. Ask for clarification before making changes.",
    "Help track deliveries. Ask for the tracking number before using track_delivery.",
];
pub const AGENT_NAMES: &[&str] = &["order_support", "billing_agent", "delivery_support"];
pub const KEYTERM_SETS: &[&[&str]] = &[&[], &["order", "refund"], &["Tuesday", "Wednesday"]];

/// Samples values, knowing what the run still holds.
pub struct Sampler<'a> {
    record: &'a Recording,
    rng: &'a mut Rng,
}

impl<'a> Sampler<'a> {
    pub fn new(record: &'a Recording, rng: &'a mut Rng) -> Self {
        Sampler { record, rng }
    }

    /// What the run still holds, which is what a reference can point at.
    pub fn live(&self) -> &Live {
        self.record.live()
    }

    /// An index into `0..n`. `n == 0` gives 0, which no caller indexes with.
    pub fn index(&mut self, n: usize) -> usize {
        if n <= 1 { 0 } else { self.rng.usize(0..n) }
    }

    /// True this percent of the time.
    pub fn chance(&mut self, percent: u8) -> bool {
        self.rng.u8(0..100) < percent
    }

    /// One of these. Panics on an empty slice, which no caller passes.
    pub fn pick<'b, T>(&mut self, of: &'b [T]) -> &'b T {
        &of[self.index(of.len())]
    }
}

/// How one value of this type is sampled; `None` means there is nothing to point at, which makes
/// the input unavailable.
pub trait Make: Sized {
    fn make(s: &mut Sampler<'_>) -> Option<Self>;
}

impl<K: Resource> Make for Ref<K> {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        let live = s.live().of(K::KIND);
        (!live.is_empty()).then(|| Ref::new(*s.pick(&live)))
    }
}

impl Make for bool {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        Some(s.chance(50))
    }
}

impl<T: Make> Make for Option<T> {
    /// Half the draws omit the argument. The other half try `T`; if `T` is unavailable, the
    /// whole input is unavailable rather than falling back to an omitted argument.
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        if s.chance(50) { T::make(s).map(Some) } else { Some(None) }
    }
}

/// Text an agent would say: replies, instructions, what a `say` speaks.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentText(pub String);

/// Text a caller would say: transcripts, `user_input`.
#[derive(Clone, Debug, PartialEq)]
pub struct UserText(pub String);

/// A duration in milliseconds. Each sampled field declares how to obtain its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Millis(pub u64);

/// A count. Each sampled field declares how to obtain its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count(pub u32);

impl Make for AgentText {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        Some(AgentText(s.pick(AGENT_TURNS).to_string()))
    }
}
impl Make for UserText {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        Some(UserText(s.pick(USER_TURNS).to_string()))
    }
}
/// `Agent(turn_handling=)`: the one option of an agent's own layer, among those the host layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentTurn {
    pub knob: Knob,
    pub mode: TurnMode,
    pub ms: Millis,
}

impl Make for AgentTurn {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        let knob = *s.pick(&[Knob::Detection, Knob::MinEndpointing, Knob::MaxEndpointing]);
        Some(AgentTurn { knob, mode: TurnMode::make(s)?, ms: knob.sample_delay(s)? })
    }
}

/// A detector's confidence, in percent. Sampled from a spread that straddles the thresholds a
/// driver decides on, so hysteresis and flicker are reached rather than hoped for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Confidence(pub u8);

/// Tool arguments as JSON text on the wire. `Make` draws generic adversarial objects, including
/// empty and truncated ones; conversation search supplies matching arguments for concrete fixtures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolArgs(pub String);

impl Make for ToolArgs {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        Some(ToolArgs(
            (*s.pick(&[
                "{}",
                r#"{"label":"human"}"#,
                r#"{"label":"machine-vm"}"#,
                r#"{"seconds":3}"#,
                // A chat-template token leaked into the arguments, which end there.
                r#"{"label":"human<|im_end|>"#,
            ]))
            .to_owned(),
        ))
    }
}

/// Who a recogniser says was speaking, when it diarises: a small id, the same person keeping the
/// same one. `None` on an event is a recogniser that does not say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Speaker(pub u8);

impl Make for Speaker {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        Some(Speaker(*s.pick(&[0, 1, 2])))
    }
}

impl Make for Confidence {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        Some(Confidence(*s.pick(&[0, 5, 20, 45, 50, 55, 70, 90, 100])))
    }
}
impl Make for IoKind {
    fn make(s: &mut Sampler<'_>) -> Option<Self> {
        Some(*s.pick(&[IoKind::AudioInput, IoKind::AudioOutput, IoKind::Transcription]))
    }
}

/// An enum whose variants are all payload-free and equally interesting.
macro_rules! plain_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Vocabulary)]
        pub enum $name { $($variant),* }
        impl Make for $name {
            fn make(s: &mut Sampler<'_>) -> Option<Self> {
                Some(*s.pick(&[$($name::$variant),*]))
            }
        }
    };
}

plain_enum! {
    /// What a `say` speaks: words given up front, a stream the case feeds, or caller audio.
    SayInput { Words, TextStream, Audio }
}
plain_enum! {
    /// What a tool body answers with. `Detached` is `ctx.update()`: the step is answered with a
    /// progress message and the tool keeps running, its real end coming later as a deferred reply.
    /// `AfterIdle` is `async with ctx.foreground()` inside the body: the tool asks the agent to go
    /// idle, from its own origin, holds the floor and returns once it has. `AwaitOwnSpeech` is
    /// `await ctx.speech_handle` inside the body, refused because that speech waits on the tool,
    /// then returns. `Recorded` is `ToolResult(text, reply_required=False)`, `Verbatim`
    /// `ToolResult(text, verbatim=True)`; `Completed`, `Failed`, `Rejected`, `Ask`
    /// (`InputRequired`), `AskVerbatim` and `Working` are the transitions.
    ToolAnswer {
        Return, Value, Error, StopResponse, Cancelled, Detached, AfterIdle, AwaitOwnSpeech,
        Recorded, Verbatim, Completed, Failed, Rejected, Ask, AskVerbatim, Working
    }
}
plain_enum! {
    /// Something the realtime server did of its own accord: its VAD heard the person start or
    /// stop speaking (`speech_started`, `speech_stopped`: the commit, and with `create_response`
    /// a reply, follow), it dropped the connection or took it back, opened a response unasked, finished the one it is generating at once, sent an
    /// `error`, failed the response (`status: failed`) or the last transcription, or sent an
    /// `error` the session cannot go on after (the account's quota).
    RtEvent {
        Disconnected, Reconnected, SecondGeneration, GenerationDone, SpeechStarted,
        SpeechStopped, ServerError, ResponseFailed, TranscriptionFailed, OldestTranscriptionFailed, FatalError
    }
}
plain_enum! {
    /// What the host answers a hook call with. Any answer may go to any hook; the driver decides
    /// what a mismatched one means and the journal says so.
    HookAnswer { Returned, Failed, TurnInstructions, TurnStop, Filler }
}
plain_enum! {
    /// One field of the live session configuration, changed alone so a finding names it.
    Knob {
        Detection, MinEndpointing, MaxEndpointing, Interruptions, MinInterruptionWords, UserAway,
        MaxToolSteps, UserTurnMaxWords, PushToTalk,
    }
}
impl Knob {
    fn sample_delay(self, s: &mut Sampler<'_>) -> Option<Millis> {
        // Public defaults and their immediate neighbours, plus immediate expiry. These are
        // configuration probes; normal conversation construction keeps its configured settings.
        let default: u64 = match self {
            Knob::MinEndpointing => 500,
            Knob::MaxEndpointing => 3_000,
            Knob::UserAway => 15_000,
            _ => return Some(Millis(0)),
        };
        Some(Millis(*s.pick(&[default, 0, 1, default - 1, default + 1])))
    }

    fn sample_count(self, s: &mut Sampler<'_>) -> Option<Count> {
        let default: u32 = match self {
            Knob::MinInterruptionWords => 0,
            Knob::MaxToolSteps => 3,
            // The public API's example enables a 50-word user-turn limit; it is otherwise off.
            Knob::UserTurnMaxWords => 50,
            _ => return Some(Count(0)),
        };
        Some(Count(*s.pick(&[default, 0, 1, default.saturating_sub(1), default + 1])))
    }
}

plain_enum! {
    /// Which turn-taking mode the session runs in.
    TurnMode { Default, Stt, Manual }
}
plain_enum! {
    /// What the console's CLI asks the session (`SessionRequest`), one of each kind.
    ConsoleAsk { Ping, History, AgentInfo, RunInput, State, RtcStats, Usage, Framework, Mute, Finalize }
}
plain_enum! {
    /// What happens in the room the session is in: the person joining and leaving, the
    /// connection dropping (`StateChanged`: reconnecting) and resuming, the room closing, the
    /// person typing in the chat, their microphone unsubscribed and subscribed again (the same
    /// track, a new stream), and a second person joining with a microphone of their own and
    /// leaving.
    RoomIn { Linked, Unlinked, StateChanged, Reconnected, Closed, Chat, Resubscribed, GuestJoined, GuestLeft }
}
plain_enum! {
    /// What `GetDtmfTask`'s event half is told: start collecting, the person pressing a key, a
    /// guest on the call pressing one (never the session's to hear), stop.
    DtmfInput { Start, Digit, GuestDigit, Stop }
}
plain_enum! {
    /// The complete DTMF alphabet as the room reports it, plus an explicit malformed-key case.
    /// This corpus is sampled by adversarial exploration; its frequencies are not caller behavior.
    DtmfKey {
        Zero, One, Two, Three, Four, Five, Six, Seven, Eight, Nine,
        Star, Pound, A, B, C, D, Unknown
    }
}

// A workflow fixes the number of expected keys. These are concrete scripted interactions, not
// assumptions about the probability of a human choosing any particular sequence length.

pub struct DtmfEntry {
    pub keys: &'static [DtmfKey],
    pub submit: bool,
}

pub const DTMF_ENTRIES: &[DtmfEntry] = &[
    DtmfEntry { keys: &[DtmfKey::Two], submit: false },
    // Four-digit PIN, preserving a leading zero.
    DtmfEntry { keys: &[DtmfKey::Zero, DtmfKey::Four, DtmfKey::Seven, DtmfKey::Two], submit: true },
    // Six-digit verification code.
    DtmfEntry {
        keys: &[
            DtmfKey::Four,
            DtmfKey::Eight,
            DtmfKey::One,
            DtmfKey::Two,
            DtmfKey::Zero,
            DtmfKey::Five,
        ],
        submit: true,
    },
];

impl DtmfKey {
    /// `ev.digit`, raw.
    pub fn digit(self) -> &'static str {
        match self {
            DtmfKey::Zero => "0",
            DtmfKey::One => "1",
            DtmfKey::Two => "2",
            DtmfKey::Three => "3",
            DtmfKey::Four => "4",
            DtmfKey::Five => "5",
            DtmfKey::Six => "6",
            DtmfKey::Seven => "7",
            DtmfKey::Eight => "8",
            DtmfKey::Nine => "9",
            DtmfKey::Star => "*",
            DtmfKey::Pound => "#",
            DtmfKey::A => "A",
            DtmfKey::B => "B",
            DtmfKey::C => "C",
            DtmfKey::D => "D",
            DtmfKey::Unknown => "E",
        }
    }
}

plain_enum! {
    /// A host wait on a speech handle: `wait_until_created`, `wait_scheduled`,
    /// `wait_for_playout` (`await handle`), the first generation step, the latest generation,
    /// the first step's authorization, and the host's `speech_done` delivery.
    SpeechWait { Created, Scheduled, Playout, Generation, LatestGeneration, StepAuthorized, Reported }
}
plain_enum! {
    /// What the scripted AMD answerer decides for a turn, as the spec §10.1 rows produce it:
    /// `Allow` replies under the agent's own instructions (a direct human), `Deny` and `Wait`
    /// deny (`Wait` is the `wait` category), `Stage` replies with stage instructions, `Silence`
    /// with stage instructions after `machine_silence_threshold` of silence (a machine stage),
    /// `Ivr` with stage instructions, silence and the DTMF tool (`machine-ivr`). `Held` replies
    /// after silence under the agent's own instructions (a likely human held in a machine stage),
    /// and `HeldIvr` also offers the DTMF tool (a likely human held in `machine-ivr`).
    AmdVerdict { Allow, Deny, Wait, Stage, Silence, Ivr, Held, HeldIvr }
}

impl AmdVerdict {
    /// The reply carries stage instructions.
    pub fn staged(self) -> bool {
        matches!(self, AmdVerdict::Stage | AmdVerdict::Silence | AmdVerdict::Ivr)
    }

    /// The reply waits for the participant's silence.
    pub fn waits_for_silence(self) -> bool {
        matches!(
            self,
            AmdVerdict::Silence | AmdVerdict::Ivr | AmdVerdict::Held | AmdVerdict::HeldIvr
        )
    }

    /// The reply may offer AMD's DTMF tool.
    pub fn offers_dtmf(self) -> bool {
        matches!(self, AmdVerdict::Ivr | AmdVerdict::HeldIvr)
    }

    /// The reply's request is the one a plain reply would send: it may adopt the preemptive
    /// generation.
    pub fn plain(self) -> bool {
        matches!(self, AmdVerdict::Allow | AmdVerdict::Held)
    }
}
plain_enum! {
    /// What AMD's opening is: words to say, or instructions to generate from.
    AmdOpening { Text, Instructions }
}
plain_enum! {
    /// What AMD's fake models answer one request with. The first seven are a `record_result`
    /// call (an LLM) or a choice (a decision model) naming that category. `Menu` is a menu with
    /// two options and `NoMenu` one with none. `Garbled` is a call whose arguments do not
    /// validate (no choice, for a decision model); `Failed` a provider error; `Crashed` a failure
    /// outside the provider taxonomy. `TwoCalls` is two `record_result` calls, `WrongTool` one
    /// call to another tool, and `TimedOut` a provider timeout (`APITimeoutError`).
    AmdSays { Human, Ivr, Screening, Voicemail, Unavailable, Wait, Uncertain, Menu, NoMenu, Garbled, Failed, Crashed, TwoCalls, WrongTool, TimedOut }
}
plain_enum! {
    /// Which models a swap replaces.
    Models { Stt, Llm, Tts, LlmAndTts, All }
}
plain_enum! {
    /// Who is speaking in a history item the host supplies.
    Role { System, User, Assistant }
}

/// Declares every input once.
///
/// `Name { fields } opens [kinds] leaf production::Variant;`
///
/// * `field: Type => sampler` explicitly selects a field sampler; other fields use `Make`.
///   A sampler expression may refer to a preceding field;
/// * fields sample in declaration order; an unavailable field excludes the row;
/// * `opens` is what tends to appear when it is applied, which is how the sampler reaches a
///   chain rather than waiting to hit its second half by luck. It is a hint, not a promise: the
///   run records what actually opened;
/// * `leaf` names the production command this becomes, and every named leaf is checked against
///   the production vocabulary below, so a new driver command does not compile until it is here;
/// * `never true` reserves a row for explicit actor or runner inputs, excluding it from sampling.
macro_rules! inputs {
    (@sample $s:ident, $ty:ty => $distribution:expr) => {
        ($distribution)($s)
    };
    (@sample $s:ident, $ty:ty) => {
        <$ty as Make>::make($s)
    };
    ($(
        $(#[$meta:meta])*
        $name:ident { $($field:ident : $ty:ty $(=> $distribution:expr)?),* $(,)? }
        $(opens [$($opens:ident),*])?
        $(leaf $vocab:ident :: $leaf:ident)?
        $(never $never:literal)?
        ;
    )*) => {
        /// Everything the test can send the driver.
        #[derive(Clone, Debug, PartialEq, Vocabulary)]
        pub enum Input {
            $($(#[$meta])* $name { $($field: $ty),* },)*
        }

        impl Input {
            /// The variant's name, for reports and for the sampler's own bookkeeping.
            pub fn name(&self) -> &'static str {
                match self { $(Input::$name { .. } => stringify!($name),)* }
            }

            /// A call the host program makes: the row becomes a production command (`leaf`).
            /// Everything else is a person, a model, an output, the room or the clock.
            pub fn is_command(&self) -> bool {
                match self { $(Input::$name { .. } => false $(|| stringify!($leaf) != "")?,)* }
            }

            /// What tends to come of sending this input.
            ///
            /// These are search hints declared in the table, not observed outcomes or availability
            /// requirements. The survey reports a row that opens a resource kind it never named.
            pub fn outcomes(&self) -> &'static [Kind] {
                match self { $(Input::$name { .. } => &[$($(Kind::$opens),*)?],)* }
            }

            /// Sample one candidate per row, excluding rows marked `never true`.
            ///
            /// Fields draw in declaration order, using their named sampler or `Make`.
            /// An unavailable field skips the rest of that row. Search chooses among the returned
            /// candidates; this method does not choose a row.
            pub fn available(s: &mut Sampler<'_>) -> Vec<Input> {
                let mut out = Vec::new();
                $(
                    let sendable = true $(&& !$never)?;
                    if sendable
                        $(&& let Some($field) = inputs!(@sample s, $ty $(=> $distribution)?))*
                    {
                        out.push(Input::$name { $($field),* });
                    }
                )*
                out
            }
        }

        /// Proof that every production command leaf is in the table. Implementing `Covers` for
        /// each one is what makes a new driver command a compile error here.
        pub struct Table;
        $($(impl Covers<$vocab::$leaf> for Table {
            type With = ();
            fn coverage() -> Coverage<()> {
                Coverage::Covered(())
            }
        })?)*
    };
}

inputs! {
    /// `say()`: speak these words, no model.
    Say { text: AgentText, input: SayInput, allow: Option<bool>, to_ctx: bool }
        opens [Speech, Stream, Answer] leaf speech::Say;
    /// `generate_reply()`: reply now, with no end of turn behind it.
    GenerateReply { user_input: Option<UserText>, instructions: Option<AgentText> => sampling::reply_instructions, allow: Option<bool> }
        opens [Speech, Answer] leaf speech::GenerateReply;
    /// `interrupt()`: stop everything being said. `wait` asks for the settle answer.
    Interrupt { force: bool, wait: bool } opens [Answer] leaf speech::Interrupt;
    /// `SpeechHandle.interrupt()`: stop one speech, done or not.
    InterruptSpeech { speech: Ref<Speech>, force: bool } leaf speech::InterruptSpeech;
    SetAllowInterruptions { speech: Ref<Speech>, allow: bool } leaf speech::SetAllowInterruptions;
    /// `commit_user_turn()`: flush the recogniser and commit whatever the turn holds.
    CommitUserTurn {
        transcript_timeout: Millis => sampling::transcript_timeout,
        stt_flush: Millis => sampling::stt_flush,
        skip_reply: bool,
    }
        opens [Answer] leaf speech::CommitUserTurn;
    /// `wait_for_idle()`. Naming a hold is how its own holder passes through.
    WaitForIdle { hold: Option<Ref<Hold>> } opens [Answer] leaf speech::WaitForIdle;
    WaitForIdleAndHold { } opens [Hold, Answer] leaf speech::WaitForIdleAndHold;
    ReleaseIdleHold { hold: Ref<Hold> } leaf speech::ReleaseIdleHold;
    ClaimUserTurn { } leaf speech::ClaimUserTurn;
    ReleaseUserTurn { } leaf speech::ReleaseUserTurn;
    /// A background tool speaking again after its first `ctx.update()`.
    /// `progress: None` is its end, answered as `end`.
    ToolUpdate { tool: Ref<Tool>, progress: Option<AgentText>, end: ToolAnswer } leaf speech::ToolUpdate;
    /// `EndCallTool`'s body: close the session once this tool's speech is done.
    EndCall { tool: Ref<Tool> } leaf speech::EndCall;
    /// `with_filler()` entered: the filler speaks while the tool runs.
    FillerStart {
        tool: Ref<Tool>,
        speech: Ref<Speech>,
        delay: Millis => sampling::filler_delay,
        interval: Option<Millis> => sampling::filler_interval,
        text: Option<AgentText>,
    }
        opens [Filler] leaf speech::FillerStart;
    FillerStop { filler: Ref<Filler> } leaf speech::FillerStop;
    CommitTurn { skip_reply: bool } leaf turn::Commit;
    /// `start_user_turn()`: a turn opens; the driver keeps its handle.
    StartUserTurn { } leaf turn::StartUser;
    /// The last started turn's `end(reply=)`.
    EndUserTurn { reply: bool } opens [Answer] leaf turn::EndUser;
    /// The last started turn's `cancel()`.
    CancelUserTurn { } leaf turn::CancelUser;
    ClearTurn { } leaf turn::Clear;
    /// One live option changed, alone, so a finding names the option that mattered.
    Configure {
        knob: Knob,
        mode: TurnMode,
        ms: Millis => |s| knob.sample_delay(s),
        on: bool,
        words: Count => |s| knob.sample_count(s),
    } leaf turn::Configure;
    /// `override_options()` entered with one option the host can layer.
    Override {
        knob: Knob,
        mode: TurnMode,
        ms: Millis => |s| knob.sample_delay(s),
    } leaf turn::Override;
    /// An `override_options()` block ends: the `nth` held layer, oldest first, in any order.
    ReleaseOverride { nth: Count => sampling::override_index } leaf turn::ReleaseOverride;
    /// A handoff to another agent, with the same fakes behind it and its own turn handling.
    Handoff { agent: String => sampling::agent_name, instructions: AgentText => sampling::instructions, tools: Vec<String> => sampling::toolset, turn: Option<AgentTurn> }
        opens [Answer] leaf activity::Update;
    UpdateInstructions { text: AgentText => sampling::instructions } leaf activity::UpdateInstructions;
    UpdateTools { tools: Vec<String> => sampling::toolset } leaf activity::UpdateTools;
    SetAudioInput { attach: bool } leaf activity::SetAudioInput;
    SetVideoInput { attach: bool } leaf activity::SetVideoInput;
    SetIoEnabled { leg: IoKind, enabled: bool } leaf activity::SetIoEnabled;
    UpdateChatCtx { items: Vec<Role> => sampling::history_roles, text: AgentText } leaf activity::UpdateChatCtx;
    SetAudioOutput { attach: bool } opens [Output] leaf activity::SetAudioOutput;
    SetTranscriptionOutput { attach: bool } opens [Output] leaf activity::SetTranscriptionOutput;
    UpdateModels { models: Models } leaf activity::UpdateModels;
    /// `drain()`: the frame's `on_exit`, then scheduling pauses and the session stays open, idle.
    /// `wait` asks for the answer.
    Drain { wait: bool } opens [Answer] leaf activity::Drain;
    /// One camera frame, as the host-minted key the driver moves without inspecting.
    PushVideo { } leaf command::Video;
    Close { drain: bool } leaf command::Close;
    /// The answer to a hook call the driver is waiting on.
    HookDone { hook: Ref<Hook>, answer: HookAnswer, text: AgentText } leaf command::HookDone;
    /// The host answers a hook the driver has stopped waiting for.
    HookDoneLate { hook: Gone<Hook>, answer: HookAnswer, text: AgentText };
    HostMetrics { } leaf command::HostMetrics;
    /// The avatar lifecycle's report that the avatar did not join in time.
    AvatarError { } leaf command::AvatarError;
    SetStaticKeyterms { terms: Vec<String> => sampling::keyterms } leaf command::SetStaticKeyterms;
    /// `GetDtmfTask`'s event half: `Start` a collection of `num_digits` keys (`#` stops,
    /// `confirm` reads the sequence back, `timeout` is the per-digit debounce), forward the SIP
    /// `key`, or `Stop`. `Start` opens the collection's answer.
    Dtmf {
        input: DtmfInput,
        key: DtmfKey,
        num_digits: Count => sampling::dtmf_length,
        confirm: bool,
        timeout: Millis => sampling::dtmf_timeout,
    }
        opens [Answer] leaf command::Dtmf;
    Recorder { attach: bool } leaf command::Recorder;
    /// `VoiceTask(agent=...).run()` awaited inside this running tool's body: `agent` takes the floor
    /// with the agent's tools, opening with a reply when `reply` (no `on_enter`).
    /// The body waits on it; answering the tool first is the await cancelled. Made by the
    /// conversation's tool bodies, never drawn uniformly.
    VoiceTask { tool: Ref<Tool>, agent: String => sampling::agent_name, reply: bool } opens [Answer] leaf command::VoiceTask never true;
    Run { user_input: Option<UserText> } leaf command::Run;
    /// A new AMD run attaches to the session: the reply gate installs and holds every reply, or,
    /// with `gate_replies` false, an observer that holds nothing (spec §17). Made only by the
    /// scripted AMD answerer, which then answers every turn it observes.
    AmdAttach { gate_replies: bool } leaf amd::Attach never true;
    /// The attached run starts listening, with or without an opening (spec §5.2, §10.6). AMD's
    /// answers are session inputs, not commands.
    AmdActivate { opening: Option<AmdOpening> } never true;
    /// The run's decision for a turn it observed: the latest, or an older one the session drops.
    AmdDecide { turn: Ref<AmdTurn>, verdict: AmdVerdict } never true;
    /// The attached run's decision for the turn after the latest it observed: one the session
    /// has not committed, which it must drop.
    AmdDecideAhead { verdict: AmdVerdict } never true;
    /// The run completes. `category` is its last category; it builds `pending` as the machine
    /// will: a `Wait` category or `forbid` denies, anything else allows with no instructions,
    /// DTMF or silence. `forbid` cancels every speech with no playout yet.
    AmdDetach { category: AmdVerdict, forbid: bool } never true;
    /// `async with AMD(session, ...)` through the runtime's AMD executor (`voice::amd::enter`),
    /// with `Setup::amd`'s models and options: the executor answers the gate. Made only by a case
    /// whose setup carries AMD.
    AmdEnter { } opens [Answer, AmdAsk] never true;
    /// `aclose()` on the latest run `AmdEnter` attached.
    AmdClose { } never true;

    FeedText { stream: Ref<Stream>, text: AgentText };
    FeedAudio { stream: Ref<Stream>, chunks: Count => sampling::audio_chunks };
    FeedEnd { stream: Ref<Stream> };

    LlmText { chat: Ref<Chat>, text: AgentText };
    LlmToolCall { chat: Ref<Chat>, name: String => |s| sampling::tool_name(s, chat), args: ToolArgs => |s| sampling::tool_args(s, &name) } opens [Tool];
    LlmEnd { chat: Ref<Chat> };
    LlmFail { chat: Ref<Chat> };
    /// One of AMD's fake models answers a request its executor made.
    AmdReply { ask: Ref<AmdAsk>, says: AmdSays };
    /// Queue what the product pushes to a synthesis stream instead of producing it.
    TtsHold { tts: Ref<Tts> };
    TtsRelease { tts: Ref<Tts> };
    TtsFail { tts: Ref<Tts> };
    /// The recogniser gives up mid-stream; the stream is spent.
    SttFail { stt: Ref<Stt> };
    /// The recogniser's connection drops and it reconnects: the stream carries on, the speech it
    /// was in ended there.
    SttDrop { stt: Ref<Stt> };
    /// The person speaks into the microphone: this many 10 ms frames, forwarded by the driver to
    /// every provider listening. What they contained is for VAD and STT to report.
    MicFrames { mic: Ref<Mic>, chunks: Count => sampling::audio_chunks };
    /// One detector tick: confidence, verdict, and the duration of what it is reporting -- of
    /// the speech when `speaking`, of the silence otherwise. A real detector restates that total on
    /// every inference, and the driver decides a interruption from exactly this number.
    VadInference {
        vad: Ref<Vad>,
        speaking: bool,
        probability: Confidence => |s| sampling::vad_confidence(s, speaking),
        duration: Millis => |s| sampling::vad_duration(s, vad, speaking),
    };
    VadStart { vad: Ref<Vad>, speech_ms: Millis => sampling::vad_start };
    VadEnd { vad: Ref<Vad>, silence_ms: Millis => sampling::vad_end };
    /// The predictor's answer: how likely the turn is over, and, from a model that scores it, how
    /// fitting a backchannel would be at this pause.
    EotAnswer { prediction: Ref<Prediction>, probability: Confidence, backchannel: Option<Confidence> };
    /// The predictor fails that request instead.
    EotFail { prediction: Ref<Prediction> };
    /// The interruption detector's judgement of the current overlap: a real interruption, or not.
    OverlapVerdict { port: Ref<Interruption>, is_interruption: bool, agent_ended: bool };
    OverlapFail { port: Ref<Interruption> };
    /// The caller starts speaking on a recognition stream.
    SttStart { stt: Ref<Stt> } opens [Utterance];
    SttInterim { utterance: Ref<Utterance>, text: UserText, speaker: Option<Speaker> };
    SttPreflight { utterance: Ref<Utterance>, text: UserText, speaker: Option<Speaker> };
    SttFinal { utterance: Ref<Utterance>, text: UserText, speaker: Option<Speaker> };
    SttEnd { utterance: Ref<Utterance> };
    /// The recogniser's usage report (`recognition_usage`): every corpus model sends one just
    /// before each final.
    SttUsage { utterance: Ref<Utterance> };
    ToolAnswered { tool: Ref<Tool>, answer: ToolAnswer, text: AgentText };
    /// The speaker began emitting this segment: the first of its audio is leaving for the
    /// listener. Legal from the segment's first frame; the driver marks the agent as speaking here.
    PlayoutStarted { segment: Ref<Segment> };
    /// The voice provider goes down, or comes back: while down, every synthesis fails at the
    /// open. A synthesis lives inside one input's application, so only a standing failure lands.
    TtsOutage { down: bool };
    /// The speaker finished this segment. Refused by the output while the segment is still taking
    /// frames: nothing has finished playing before it was flushed.
    PlayoutFinished { segment: Ref<Segment> };
    /// The speaker finished this segment and its report was lost on the way, as a transport
    /// drops one: the output owes nothing more of it and the driver hears nothing. Refused like
    /// `PlayoutFinished` while the segment is still taking frames.
    PlayoutFinishLost { segment: Ref<Segment> };
    /// The speaker reports a stretch of this segment as played: what a real output says at a
    /// discontinuity, and what the driver's played position moves on. Refused before the start.
    PlayoutProgressed { segment: Ref<Segment>, ms: Millis => |s| sampling::playout_progress(s, segment) };
    /// The output threw its playback count away, as a republished track does: every segment it
    /// owed is reported cut, and the driver hears a reset it did not ask for.
    SinkReset { output: Ref<Output> };
    /// Frames from a camera the case attached.
    VideoFrames { video: Ref<Video>, frames: Count => sampling::video_frames };
    /// The realtime server did something of its own accord on this socket. `GenerationDone`
    /// ends its oldest open turn: a server takes time to finish speaking, and until the case says
    /// it has, the turn is open -- which is when a second generation over it is a real event.
    RealtimeEvent { socket: Ref<Realtime>, event: RtEvent } opens [Generation];
    /// Something the room did. Refused by a session with no room legs, which is most of them.
    Room { event: RoomIn };
    /// The console's CLI asks the session something. Refused by a session with no console.
    Console { ask: ConsoleAsk };

    /// Virtual time passes with nobody acting.
    Advance { ms: Millis => sampling::clock_tick };
    /// Runner synchronization for authored cases; random actors must keep delivering while
    /// the caller waits, rather than blocking all external events on this helper.
    AwaitAnswer { answer: Ref<Answer> } never true;
    /// Wait for one speech to finish.
    AwaitSpeech { speech: Ref<Speech> } never true;
    /// Wait for the driver loop to end.
    AwaitExit { } never true;
    /// The host starts awaiting one of a speech's waits and keeps the await, created or not:
    /// `every_wait_resolves` judges whether and when it ends.
    Probe { speech: Ref<Speech>, wait: SpeechWait };

    /// The case stops adding work; from here the runner releases what is pending.
    Release { } never true;
    /// Nothing is left to release; from here outcomes are only awaited.
    Settle { } never true;
}

/// Production leaves the table deliberately does not carry, each with the reason.
macro_rules! not_sent {
    ($($vocab:ident :: $leaf:ident => $why:literal;)*) => {$(
        impl Covers<$vocab::$leaf> for Table {
            type With = ();
            fn coverage() -> Coverage<()> {
                Coverage::Skipped($why)
            }
        }
    )*};
}

not_sent! {
    command::Speech => "a family, not a leaf: its leaves are in the table";
    command::Turn => "a family, not a leaf: its leaves are in the table";
    command::Activity => "a family, not a leaf: its leaves are in the table";
    command::Amd => "a family, not a leaf: its leaves are in the table";
    command::DelegateUsage => "an agent tool's in-process child reports its usage; no fake runs one";
}

/// Compiles only while every production command leaf is either in the table or excused above.
pub fn every_command_is_sendable() {
    assert_command_is_covered::<Table, ()>();
}

#[cfg(test)]
#[path = "input_tests.rs"]
mod tests;
