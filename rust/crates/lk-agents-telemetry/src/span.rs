use lk_agents_abi::Ts;
use lk_agents_abi::telemetry::decl::{
    Attrs, Current, EventDecl, HasEvent, MetricDecl, Observability, ParentOf, SpanDecl, SpanEnd,
    finish_span,
};
use lk_agents_abi::telemetry::errors::ErrorType;
use lk_agents_abi::telemetry::record::{
    EventRecord, FRAMEWORK, JobKey, Key, KeyValues, Measurement, Number, Record, SpanContext,
    SpanKind, SpanRecord, Status,
};
use lk_agents_abi::telemetry::spans::common::{EverySpan, Exception};
use lk_agents_abi::telemetry::spans::session::AgentSession;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::time::{Duration, SystemTime};

// A declaration's `#[at]` field dates a start, end or event before the step that records it.

/// Where span and trace ids come from: random in production, seeded in the DST.
pub type IdSource = Box<dyn FnMut() -> u64 + Send>;

/// A deterministic id source (splitmix64).
pub fn seeded_ids(seed: u64) -> IdSource {
    let mut n = 0;
    Box::new(move || {
        n += 1;
        lk_agents_abi::types::ids::splitmix64(seed, n)
    })
}

/// A span context allocated before its owner opens it: startup work in the runtime runs under
/// it before the voice core learns the session started, so the core opens the span with this
/// context and start instead of drawing its own.
pub struct Reserved<D: SpanDecl> {
    pub context: SpanContext,
    /// Unix nanoseconds: when the work it describes began.
    pub start: u64,
    _decl: PhantomData<fn() -> D>,
}

impl<D: SpanDecl> Reserved<D> {
    pub fn new(context: SpanContext, start: u64) -> Self {
        Reserved { context, start, _decl: PhantomData }
    }
}

impl<D: SpanDecl> Clone for Reserved<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: SpanDecl> Copy for Reserved<D> {}

impl<D: SpanDecl> std::fmt::Debug for Reserved<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reserved").field("name", &D::NAME).field("span", &self.context).finish()
    }
}

impl<D: SpanDecl> PartialEq for Reserved<D> {
    fn eq(&self, other: &Self) -> bool {
        self.context == other.context && self.start == other.start
    }
}

struct Open {
    context: SpanContext,
    parent: Option<u64>,
    name: &'static str,
    kind: SpanKind,
    start: u64,
    attributes: KeyValues,
    labels: KeyValues,
    events: Vec<EventRecord>,
    status: Status,
    error_type: Option<ErrorType>,
    /// The latest end of its children: a backdated end never ends it before them.
    children_end: u64,
    /// Opening order, for the close sweep.
    order: u64,
}

/// The session's span state: the id source, the wall-clock anchor, the open spans and the ended
/// ones not yet drained.
pub struct Trace {
    ids: IdSource,
    /// The step's instant, set once at the machine's step entry.
    now: Ts,
    /// The machine's root span (`agent_session`): the parent [`Trace::open`] implies.
    root: Option<SpanContext>,
    /// The root ended: spans opened after it record nothing.
    closed: bool,
    anchor: (Ts, SystemTime),
    job: Option<JobKey>,
    conversation_id: Option<String>,
    thread: Option<String>,
    channel: Option<String>,
    open: BTreeMap<u64, Open>,
    opened: u64,
    swept: u32,
    records: Vec<Record>,
}

impl Trace {
    /// `at` and `wall` are one instant on the monotonic and wall clocks (the `ProcessEnv` clock).
    pub fn new(
        ids: IdSource,
        at: Ts,
        wall: SystemTime,
        job: Option<JobKey>,
        conversation_id: Option<String>,
    ) -> Self {
        Trace {
            ids,
            now: at,
            root: None,
            closed: false,
            anchor: (at, wall),
            job,
            conversation_id,
            thread: None,
            channel: None,
            open: BTreeMap::new(),
            opened: 0,
            swept: 0,
            records: Vec::new(),
        }
    }

    /// The same trace, every span carrying `lk.thread_id`: the session's resolved thread.
    pub fn with_thread(mut self, thread: Option<String>) -> Self {
        self.thread = thread;
        self
    }

    /// The same trace, every span carrying `lk.channel`.
    pub fn with_channel(mut self, channel: Option<String>) -> Self {
        self.channel = channel;
        self
    }

    /// The step's instant, once at the machine's step entry. No other call takes a time.
    pub fn step(&mut self, now: Ts) {
        self.now = self.now.max(now);
    }

    /// The step's instant.
    pub fn now(&self) -> Ts {
        self.now
    }

    /// Opens the machine's root span, under `parent` (a span outside this trace) or as a trace
    /// root, with the reservation's context and start when one was made: what
    /// [`Trace::open`] implies as parent.
    pub fn open_root<D: SpanDecl<Audience = Observability>>(
        &mut self,
        parent: Option<SpanContext>,
        reserved: Option<Reserved<D>>,
        decl: D,
    ) -> ManualSpan<D>
    where
        Current: ParentOf<D>,
    {
        let span = match reserved {
            Some(r) => self.start(r.start, parent, Some(r.context), decl),
            None => {
                let at = self.start_of(None, &decl);
                self.start(at, parent, None, decl)
            }
        };
        self.root = Some(span.context);
        span
    }

    /// Opens a span under the root, at the step's instant or its declaration's `#[at]`.
    pub fn open<D: SpanDecl<Audience = Observability>>(&mut self, decl: D) -> ManualSpan<D>
    where
        AgentSession: ParentOf<D>,
    {
        let Some(root) = self.root.filter(|_| !self.closed) else { return ManualSpan::dormant() };
        let at = self.start_of(Some(root), &decl);
        self.start(at, Some(root), None, decl)
    }

    /// Opens a child of `parent`, at the step's instant or its declaration's `#[at]`, clamped to
    /// the parent's start.
    pub fn open_in<P, D: SpanDecl<Audience = Observability>>(
        &mut self,
        parent: &ManualSpan<P>,
        decl: D,
    ) -> ManualSpan<D>
    where
        P: SpanDecl + ParentOf<D>,
    {
        if !parent.recording {
            return ManualSpan::dormant();
        }
        let at = self.start_of(Some(parent.context), &decl);
        self.start(at, Some(parent.context), None, decl)
    }

    /// Opens a child of `parent` reserved before this trace knew of it, with the reservation's
    /// context and start, clamped to the parent's start.
    pub fn open_in_reserved<P, D: SpanDecl<Audience = Observability>>(
        &mut self,
        parent: &ManualSpan<P>,
        reserved: Reserved<D>,
        decl: D,
    ) -> ManualSpan<D>
    where
        P: SpanDecl + ParentOf<D>,
    {
        if !parent.recording {
            return ManualSpan::dormant();
        }
        let at = reserved.start.max(self.floor(parent.context));
        self.start(at, Some(parent.context), Some(reserved.context), decl)
    }

    /// Ends `span` with its end attributes or its failure ([`SpanEnd`]), at the step's instant
    /// or the end's `#[at]`.
    pub fn end<D: SpanDecl>(&mut self, mut span: ManualSpan<D>, outcome: impl SpanEnd<D>) {
        span.ended = true;
        let Some(mut open) = self.open.remove(&span.context.span_id) else { return };
        let end = outcome.attributes();
        let at = self.wall(end.and_then(Attrs::at).unwrap_or(self.now));
        if let Some(error) = outcome.error() {
            let exception = Exception {
                kind: error.exception_type().into_owned(),
                message: error.message(),
                stacktrace: error.stacktrace(),
            };
            let mut attributes = KeyValues::new();
            exception.write(&mut attributes);
            let time_unix_nanos = self.wall(self.now).max(open.start);
            open.events.push(EventRecord {
                name: Key::Borrowed(Exception::NAME),
                time_unix_nanos,
                attributes,
            });
            open.status = Status::Error(exception.message);
            open.error_type = Some(error.error_type());
        }
        self.finish(open, at, end, true);
    }

    /// Adds a declared event, at the step's instant or the event's `#[at]`.
    pub fn event<D, E: EventDecl>(&mut self, span: &ManualSpan<D>, event: E)
    where
        D: SpanDecl + HasEvent<E>,
    {
        let at = self.wall(event.at().unwrap_or(self.now));
        push_event(self, span.context.span_id, at, E::NAME, &event);
    }

    /// At session close, split the declared SIP fields from the open set of custom headers.
    /// Only the exact phoneNumber key is private on the 1.x wire.
    pub fn session_sip(
        &mut self,
        span: &ManualSpan<AgentSession>,
        mut fields: BTreeMap<String, String>,
    ) -> lk_agents_abi::telemetry::spans::session::SipAttrs {
        use lk_agents_abi::telemetry::{decl::Content, record::Value, spans::session::SipAttrs};
        let fixed = SipAttrs {
            sip_phone_number: fields.remove("phoneNumber").map(Content),
            call_id: fields.remove("callID"),
            call_id_full: fields.remove("callIDFull"),
            trunk_id: fields.remove("trunkID"),
            rule_id: fields.remove("ruleID"),
        };
        if let Some(open) = self.open.get_mut(&span.context.span_id) {
            open.attributes.extend(
                fields.into_iter().map(|(key, value)| {
                    (Key::Owned(format!("lk.sip.{key}")), Value::String(value))
                }),
            );
        }
        fixed
    }

    /// Replaces `span`'s start attributes, as OpenTelemetry's `set_attributes` does on a live
    /// span: for what the entity learns after the span opened.
    pub fn set<D: SpanDecl>(&mut self, span: &ManualSpan<D>, decl: D) {
        let Some(open) = self.open.get_mut(&span.context.span_id) else { return };
        open.attributes.clear();
        decl.write(&mut open.attributes);
        open.labels.clear();
        decl.labels(&mut open.labels);
    }

    /// What a child, a link or an effect of `span` carries; `None` for a span that records
    /// nothing (opened outside the root's life).
    pub fn context<D: SpanDecl>(&self, span: &ManualSpan<D>) -> Option<SpanContext> {
        span.recording.then_some(span.context)
    }

    /// The root ended: later spans record nothing, and the sweep ends what is still open.
    pub fn close_root(&mut self) -> u32 {
        self.closed = true;
        let now = self.now;
        self.close(now)
    }

    /// A span's start: its declaration's `#[at]`, else the step's instant, never before its
    /// parent's start.
    fn start_of<D: SpanDecl>(&self, parent: Option<SpanContext>, decl: &D) -> u64 {
        let at = self.wall(decl.at().unwrap_or(self.now));
        parent.map_or(at, |p| at.max(self.floor(p)))
    }

    /// The start of open span `span`, or 0.
    fn floor(&self, span: SpanContext) -> u64 {
        self.open.get(&span.span_id).map_or(0, |o| o.start)
    }

    /// Ended spans and measurements since the last drain.
    pub fn drain(&mut self) -> Vec<Record> {
        std::mem::take(&mut self.records)
    }

    /// Ends every span still open, child first, as cancelled. The owner ends its spans before
    /// closing; a span reaching this sweep is a bug the DST reports. Returns how many it ended.
    pub fn close(&mut self, now: Ts) -> u32 {
        let at = self.wall(now);
        let depth = |id: u64, open: &BTreeMap<u64, Open>| {
            let mut depth = 0u32;
            let mut parent = open.get(&id).and_then(|o| o.parent);
            while let Some(p) = parent.and_then(|p| open.get(&p)) {
                depth += 1;
                parent = p.parent;
            }
            depth
        };
        let mut ids: Vec<(u32, u64, u64)> =
            self.open.iter().map(|(id, o)| (depth(*id, &self.open), o.order, *id)).collect();
        ids.sort_by(|a, b| b.cmp(a));
        let swept = ids.len() as u32;
        for (_, _, id) in ids {
            if let Some(open) = self.open.remove(&id) {
                self.finish::<()>(open, at, None, false);
            }
        }
        self.swept += swept;
        swept
    }

    /// Spans the close sweep has ended so far.
    pub fn swept(&self) -> u32 {
        self.swept
    }

    /// Records one measurement of a declared instrument, labeled by `metric`.
    pub fn measure<M: MetricDecl<Audience = Observability>>(&mut self, metric: &M, value: Number) {
        let mut labels = KeyValues::new();
        metric.write(&mut labels);
        self.records.push(Record::Measurement(Measurement {
            instrument: M::NAME,
            kind: M::KIND,
            unit: M::UNIT,
            bounds: M::BOUNDS,
            value,
            labels,
            job: self.job.clone(),
        }));
    }

    /// Unix nanoseconds of a session instant.
    fn wall(&self, ts: Ts) -> u64 {
        let (at, wall) = self.anchor;
        let wall = if ts >= at {
            wall + ts.saturating_duration_since(at)
        } else {
            wall.checked_sub(at.saturating_duration_since(ts)).unwrap_or(wall)
        };
        let since = wall.duration_since(SystemTime::UNIX_EPOCH).unwrap_or(Duration::ZERO);
        u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
    }

    fn next_id(&mut self) -> u64 {
        loop {
            let id = (self.ids)();
            if id != 0 {
                return id;
            }
        }
    }

    fn start<D: SpanDecl<Audience = Observability>>(
        &mut self,
        at: u64,
        parent: Option<SpanContext>,
        reserved: Option<SpanContext>,
        decl: D,
    ) -> ManualSpan<D> {
        const {
            assert!(D::MANUAL, "a ManualSpan opens only a `handle = Manual` declaration");
        }
        debug_assert!(
            reserved.zip(parent).is_none_or(|(r, p)| r.trace_id == p.trace_id),
            "{} reserved in another trace than its parent's",
            D::NAME
        );
        let context = reserved.unwrap_or_else(|| {
            let trace_id = match parent {
                Some(p) => p.trace_id,
                None => u128::from(self.next_id()) << 64 | u128::from(self.next_id()),
            };
            SpanContext {
                trace_id,
                span_id: self.next_id(),
                sampled: parent.is_none_or(|p| p.sampled),
            }
        });
        let mut attributes = KeyValues::new();
        decl.write(&mut attributes);
        let mut labels = KeyValues::new();
        decl.labels(&mut labels);
        self.opened += 1;
        let open = Open {
            context,
            parent: parent.map(|p| p.span_id),
            name: D::NAME,
            kind: D::KIND,
            start: at,
            attributes,
            labels,
            events: Vec::new(),
            status: Status::Unset,
            error_type: None,
            children_end: at,
            order: self.opened,
        };
        self.open.insert(context.span_id, open);
        ManualSpan { context, ended: false, recording: true, _decl: PhantomData }
    }

    /// Ends `open` at `at`, or after its children; not `ended` by its owner, swept as cancelled.
    fn finish<E: Attrs>(&mut self, open: Open, at: u64, end: Option<&E>, ended: bool) {
        let Open {
            context,
            parent,
            name,
            kind,
            start,
            attributes,
            labels,
            events,
            status,
            error_type,
            children_end,
            order: _,
        } = open;
        let at = at.max(children_end);
        if let Some(parent) = parent.and_then(|p| self.open.get_mut(&p)) {
            parent.children_end = parent.children_end.max(at);
        }
        let every = EverySpan {
            conversation_id: self.conversation_id.clone(),
            thread_id: self.thread.clone(),
            channel: self.channel.clone(),
            error_type,
            cancelled: (!ended).then_some(true),
        };
        let span = SpanRecord {
            context,
            parent,
            name: Key::Borrowed(name),
            kind,
            start_unix_nanos: start,
            end_unix_nanos: at,
            attributes,
            events,
            links: Vec::new(),
            status,
            scope: Key::Borrowed(FRAMEWORK),
            job: self.job.clone(),
        };
        let records = &mut self.records;
        finish_span(span, labels, Vec::new(), end, every, &mut |r| records.push(r));
    }
}

/// A span ended only by the entity that owns it, through its machine's [`Trace`].
#[must_use = "a ManualSpan is ended by its owner"]
pub struct ManualSpan<D: SpanDecl> {
    context: SpanContext,
    ended: bool,
    /// `false`: opened outside its trace's root life; it records nothing.
    recording: bool,
    _decl: PhantomData<fn() -> D>,
}

impl<D: SpanDecl> std::fmt::Debug for ManualSpan<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManualSpan").field("name", &D::NAME).field("span", &self.context).finish()
    }
}

impl<D: SpanDecl> ManualSpan<D> {
    /// A span opened outside its trace's root life: every call on it records nothing.
    fn dormant() -> Self {
        let none = SpanContext { trace_id: 0, span_id: 0, sampled: false };
        ManualSpan { context: none, ended: false, recording: false, _decl: PhantomData }
    }

    /// The span's context, recording or not; the machine reads it through [`Trace::context`].
    #[cfg(test)]
    pub(crate) fn context(&self) -> SpanContext {
        self.context
    }
}

fn push_event(trace: &mut Trace, span: u64, at: u64, name: &'static str, event: &dyn Attrs) {
    let Some(open) = trace.open.get_mut(&span) else { return };
    let mut attributes = KeyValues::new();
    event.write(&mut attributes);
    let time_unix_nanos = at.max(open.start);
    open.events.push(EventRecord { name: Key::Borrowed(name), time_unix_nanos, attributes });
}

impl<D: SpanDecl> Drop for ManualSpan<D> {
    fn drop(&mut self) {
        debug_assert!(
            self.ended || std::thread::panicking(),
            "the {} span was dropped without end",
            D::NAME
        );
    }
}

#[cfg(test)]
#[path = "span_tests.rs"]
mod tests;
