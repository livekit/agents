use serde_json::{Map, Value};

use super::StorageError;

/// The host's declared field contract and its already validated JSON value.
#[crate::host(record(module = "storage_context", extract, emit))]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContextField {
    pub name: String,
    pub schema: Value,
    pub value: Value,
}

/// One application's declaration, retained to detect removed or renamed fields on reload.
#[crate::host(record(module = "storage_context", extract, emit))]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContextManifest {
    pub identity: String,
    pub fields: Vec<String>,
}

/// One scope's committed data. Revisions and schema metadata are separate from app values.
#[crate::host(record(module = "storage_context", extract, emit))]
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContextScope {
    pub scope_id: String,
    pub revision: i64,
    pub fields: Map<String, Value>,
    pub contracts: Map<String, Value>,
    pub manifests: Vec<ContextManifest>,
}

/// A scope replacement conditional on the revision this activation loaded.
#[crate::host(record(module = "storage_context", extract, emit))]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContextScopeWrite {
    pub expected_revision: i64,
    pub scope: ContextScope,
}

/// One application SQL statement a managed transaction staged for the turn's commit. `params`
/// are JSON scalars: null, booleans, numbers and strings.
#[crate::host(record(module = "storage_context", extract, emit))]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AppStatement {
    pub sql: String,
    pub params: Vec<Value>,
}

/// Values to hydrate in the host after the core accepted their schema contracts.
#[crate::host(record(module = "storage_context", extract, emit))]
#[derive(Debug, Clone, PartialEq)]
pub struct ContextValues {
    pub revision: i64,
    pub fields: Map<String, Value>,
}

/// The context stores of one storage namespace's partitions.
#[crate::host(class(name = "_core_ContextStores"))]
pub trait ContextStores: Send + Sync + Sized + 'static {
    #[host(class(name = "Storage"))]
    type Namespace: Send + Sync + 'static;
    #[host(class(name = "_core_ContextActivation"))]
    type Activation: Send + Sync + 'static;

    #[host(new)]
    fn new(namespace: std::sync::Arc<Self::Namespace>) -> Self;

    /// A field store whose explicit saves commit outside a managed turn.
    #[host(await)]
    async fn bound(
        &self,
        thread_id: String,
        partition_key: String,
    ) -> Result<Self::Activation, StorageError>;

    /// A managed turn's field store over the scopes and routing state its run loaded: saves
    /// and `transaction()` writes stage for the turn's commit.
    #[host(await)]
    async fn turn(
        &self,
        thread_id: String,
        partition_key: String,
        scopes: Vec<ContextScope>,
        #[host(kw, default = None)] routing_state: Option<Value>,
        #[host(default = false)] read_only: bool,
    ) -> Result<Self::Activation, StorageError>;
}

/// Activation state and revision/schema decisions. Application type validation stays in the host.
#[crate::host(class(name = "_core_ContextActivation"))]
pub trait ContextActivation: Send + Sync + Sized + 'static {
    #[host(class(name = "_core_AppTransaction"))]
    type Transaction: Send + Sync + 'static;
    #[host(class(name = "_core_PersistedSessionState"))]
    type View: super::session::PersistedSessionState;

    #[host(new)]
    fn new(
        scopes: Vec<ContextScope>,
        routing_state: Option<Value>,
        read_only: bool,
    ) -> Result<Self, StorageError>;

    /// The partition opened by storage. In-memory activations have no thread.
    #[host(getter)]
    fn resolved_thread_id(&self) -> Option<String>;

    /// Check manifests before restoring values or accepting defaults for absent fields.
    #[host(await)]
    async fn load(
        &self,
        scope_id: String,
        identity: String,
        fields: Vec<ContextField>,
    ) -> Result<ContextValues, StorageError>;

    /// Stage validated fields and an explicitly assigned detached session snapshot together;
    /// a stale activation cannot overwrite either part of a newer revision.
    #[host(await)]
    async fn save(
        &self,
        scope_id: String,
        identity: String,
        revision: i64,
        fields: Vec<ContextField>,
        #[host(default = None)] session: Option<Value>,
    ) -> Result<ContextValues, StorageError>;

    /// A detached read of committed routing state; never starts an execution.
    #[host(await)]
    async fn load_session(&self) -> Result<Option<Value>, StorageError>;

    #[host(await)]
    async fn load_session_snapshot(&self) -> Result<String, StorageError>;

    #[host(call)]
    fn declare_binding(
        &self,
        context: crate::HostRef,
        store: crate::HostRef,
        view: Option<Self::View>,
    ) -> Result<super::session::BoundContext, StorageError>;

    #[host(await)]
    async fn flush_bound_session(
        &self,
        history: Option<Vec<crate::ChatItem>>,
    ) -> Result<(), StorageError>;

    /// The managed turn's checkpoint channel, owned by the run holding the lease.
    #[host(call)]
    fn set_session_sink(
        &self,
        sink: std::sync::Arc<dyn crate::a2a::turn::HandlerPort>,
    ) -> Result<(), StorageError>;

    /// Persist the previously accepted session state, without saving application fields.
    #[host(await)]
    async fn flush_session(&self, history: Vec<crate::ChatItem>) -> Result<(), StorageError>;

    /// Stage framework-owned session state without saving ordinary application fields.
    #[host(call)]
    fn stage_session(&self, state: Value) -> Result<(), StorageError>;

    #[host(getter)]
    fn session_state(&self) -> Option<Value>;

    #[host(getter)]
    fn writes(&self) -> Vec<ContextScopeWrite>;

    /// The application statements managed transactions staged for the turn's commit.
    #[host(getter)]
    fn statements(&self) -> Vec<AppStatement>;

    /// Application SQL: `independent`
    /// commits when the transaction ends; otherwise it joins the managed turn's commit, or
    /// commits like an independent one outside a managed turn.
    #[host(await)]
    async fn transaction(&self, independent: bool) -> Result<Self::Transaction, StorageError>;

    #[host(call)]
    fn acknowledge(&self);

    #[host(getter)]
    fn closed(&self) -> bool;

    /// End the activation, refusing subsequent loads or saves.
    #[host(call)]
    fn close(&self);
}

/// One application transaction. Reads observe committed records; writes are staged and
/// applied atomically when the transaction ends, so a read after a write in the same
/// transaction is refused.
#[crate::host(class(name = "_core_AppTransaction"))]
pub trait AppTransaction: Send + Sync + Sized + 'static {
    /// Stages one statement; `params` are JSON scalars.
    #[host(await)]
    async fn execute(
        &self,
        sql: String,
        #[host(default = None)] params: Option<Vec<Value>>,
    ) -> Result<(), StorageError>;

    /// One read's rows, each a list of column values in select order.
    #[host(await)]
    async fn fetch(
        &self,
        sql: String,
        #[host(default = None)] params: Option<Vec<Value>>,
    ) -> Result<Vec<Vec<Value>>, StorageError>;

    /// The first row of one read, `None` when it has none.
    #[host(await)]
    async fn fetch_one(
        &self,
        sql: String,
        #[host(default = None)] params: Option<Vec<Value>>,
    ) -> Result<Option<Vec<Value>>, StorageError>;

    /// Ends the transaction: its writes commit (independent) or join the turn's commit.
    #[host(await)]
    async fn commit(&self) -> Result<(), StorageError>;

    /// Ends the transaction, discarding its writes.
    #[host(call)]
    fn rollback(&self);
}

/// `storage.Transaction`: application SQL in one transaction.
///
/// Reads observe committed records. Writes are staged and applied together when the
/// transaction ends, so read before the first write: a read after one is refused.
#[crate::host(facade(
    path = "livekit.agents.storage",
    name = "Transaction",
    native = AppTransaction,
    from_native
))]
pub trait TransactionFacade {
    /// Runs one statement when the transaction commits.
    #[host(annotation(params = "collections.abc.Sequence[..storage.context.SqlValue] | None"))]
    async fn execute(
        &self,
        sql: String,
        #[host(default = None)] params: Option<Vec<Value>>,
    ) -> Result<(), StorageError>;

    /// The rows of one read.
    #[host(annotation(
        params = "collections.abc.Sequence[..storage.context.SqlValue] | None",
        ret = "list[..storage.context.Row]"
    ))]
    async fn fetch(
        &self,
        sql: String,
        #[host(default = None)] params: Option<Vec<Value>>,
    ) -> Result<Vec<Vec<Value>>, StorageError>;

    /// The first row of one read, `None` when it has none.
    #[host(annotation(
        params = "collections.abc.Sequence[..storage.context.SqlValue] | None",
        ret = "..storage.context.Row | None"
    ))]
    async fn fetch_one(
        &self,
        sql: String,
        #[host(default = None)] params: Option<Vec<Value>>,
    ) -> Result<Option<Vec<Value>>, StorageError>;
}

/// `storage.ContextStore`'s transactions, through its activation.
#[crate::host(facade(path = "livekit.agents.storage.context", name = "ContextStore", extended))]
pub trait ContextStoreFacade {
    /// The store's activation, which the store sets.
    #[host(delegate = "_activation")]
    type Activation: ContextActivation;

    /// Declare live updates without performing I/O. Execution activates the binding and
    /// tools receive the original context. Ordinary application fields still require saves.
    /// Omit context when the session has no application data.
    #[host(via = Activation, native = declare_binding, bind(store = "self", view = "_binding_view(context)"),
        annotation(context = ".storage_session.Context_T | None", ret = ".storage_session.BoundContext[Context_T] | .storage_session.BoundContext[None]"),
        overloads(with_context(context = ".storage_session.Context_T", ret = ".storage_session.BoundContext[Context_T]"),
        without_context(ret = ".storage_session.BoundContext[None]")))]
    fn bind(
        &self,
        #[host(default = None)] context: crate::HostRef,
    ) -> Result<super::session::BoundContext, StorageError>;

    /// Return a detached snapshot of committed conversation state.
    #[host(via = Activation, native = load_session_snapshot, returns = "..storage.session_state.SessionState")]
    async fn load_session(&self) -> Result<String, StorageError>;

    /// Flush accepted conversation state without committing staged application fields or SQL.
    #[host(via = Activation, native = flush_bound_session, bind(history = "_session_history()"))]
    async fn flush(&self) -> Result<(), StorageError>;

    /// A transaction, committed as the block ends and rolled back when it raises.
    #[host(
        via = Activation,
        native = transaction,
        exit = AppTransaction::commit,
        abort = AppTransaction::rollback,
        returns = "..storage.Transaction"
    )]
    async fn _transaction(&self, #[host(kw)] independent: bool) -> Result<(), StorageError>;
}
