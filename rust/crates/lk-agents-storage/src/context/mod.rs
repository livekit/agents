use std::collections::{BTreeMap, BTreeSet};

use lk_agents_abi::storage::context::{
    ContextField, ContextManifest, ContextScope, ContextScopeWrite, ContextValues,
};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::StorageError;
use crate::sql::{Bind, Cells, Row, SqlValue, Statement};
use crate::thread::db::{Fence, STATE_LIMIT};

pub(crate) mod checkpoint;
pub mod store;
pub mod transaction;

/// One activation's mutable scope state. Runtime owns serialization between callers.
pub struct ContextActivation {
    scopes: BTreeMap<String, ContextScope>,
    committed_scopes: BTreeMap<String, ContextScope>,
    base_revisions: BTreeMap<String, i64>,
    writes: BTreeMap<String, ContextScopeWrite>,
    routing_state: Option<Value>,
    committed_routing: Option<Value>,
    read_only: bool,
    closed: bool,
}

impl ContextActivation {
    pub fn new(
        scopes: Vec<ContextScope>,
        routing_state: Option<Value>,
        read_only: bool,
    ) -> Result<Self, StorageError> {
        let mut by_id = BTreeMap::new();
        let mut base_revisions = BTreeMap::new();
        for scope in scopes {
            if scope.scope_id.is_empty() || scope.revision < 0 {
                return Err(StorageError::Invalid(
                    "invalid context scope identity or revision".into(),
                ));
            }
            base_revisions.insert(scope.scope_id.clone(), scope.revision);
            if by_id.insert(scope.scope_id.clone(), scope).is_some() {
                return Err(StorageError::Invalid("duplicate context scope".into()));
            }
        }
        Ok(Self {
            committed_scopes: by_id.clone(),
            scopes: by_id,
            base_revisions,
            writes: BTreeMap::new(),
            committed_routing: routing_state.clone(),
            routing_state,
            read_only,
            closed: false,
        })
    }

    pub(crate) fn ensure_open(&self) -> Result<(), StorageError> {
        if self.closed {
            return Err(StorageError::Invalid("the context store's activation has ended".into()));
        }
        Ok(())
    }

    pub fn load(
        &mut self,
        scope_id: &str,
        identity: &str,
        fields: &[ContextField],
    ) -> Result<ContextValues, StorageError> {
        self.ensure_open()?;
        if scope_id.is_empty() || identity.is_empty() {
            return Err(StorageError::Invalid(
                "context scope and schema identities are required".into(),
            ));
        }
        let mut scope = self.scopes.get(scope_id).cloned().unwrap_or_else(|| ContextScope {
            scope_id: scope_id.to_owned(),
            ..Default::default()
        });
        check_manifest(&mut scope, identity, fields)?;
        let values = fields
            .iter()
            .filter_map(|field| {
                scope.fields.get(&field.name).map(|value| (field.name.clone(), value.clone()))
            })
            .collect();
        let revision = scope.revision;
        self.scopes.insert(scope_id.to_owned(), scope);
        Ok(ContextValues { revision, fields: values })
    }

    pub fn save(
        &mut self,
        scope_id: &str,
        identity: &str,
        revision: i64,
        fields: &[ContextField],
        session: Option<Value>,
    ) -> Result<ContextValues, StorageError> {
        self.ensure_open()?;
        if self.read_only {
            return Err(StorageError::Invalid(
                "context writes require an exclusive managed turn".into(),
            ));
        }
        let mut scope = self.scopes.get(scope_id).cloned().ok_or_else(|| {
            StorageError::Invalid("load_context must be called before save_context".into())
        })?;
        if scope.revision != revision {
            return Err(StorageError::VersionConflict {
                partition_key: scope_id.into(),
                expected: revision,
            });
        }
        if !scope.manifests.iter().any(|manifest| manifest.identity == identity) {
            return Err(StorageError::Invalid(
                "load_context must be called before save_context".into(),
            ));
        }
        check_manifest(&mut scope, identity, fields)?;
        scope.fields.extend(fields.iter().map(|field| (field.name.clone(), field.value.clone())));
        scope.revision = scope.revision.checked_add(1).ok_or_else(|| {
            StorageError::Invalid(format!("context scope {scope_id} exhausted its revision"))
        })?;
        check_state_size(
            session
                .as_ref()
                .or(self.routing_state.as_ref())
                .map(crate::session_snapshot::routing_budget)
                .as_ref(),
            self.scopes.values().filter(|other| other.scope_id != scope_id).chain([&scope]),
        )?;
        let values = ContextValues { revision: scope.revision, fields: scope.fields.clone() };
        let write = ContextScopeWrite {
            expected_revision: *self.base_revisions.get(scope_id).unwrap_or(&0),
            scope: scope.clone(),
        };
        self.scopes.insert(scope_id.to_owned(), scope);
        self.writes.insert(scope_id.to_owned(), write);
        if let Some(session) = session {
            self.routing_state = Some(session);
        }
        Ok(values)
    }

    /// Moves a staged save onto `stored` when a sibling source of the same owner committed the
    /// scope after this activation loaded it: only the fields this activation changed since its
    /// load are written, a field changed on both sides is refused, and a save that leaves the
    /// stored scope as it is writes nothing.
    pub fn rebase_save(
        &mut self,
        scope_id: &str,
        stored: Option<ContextScope>,
    ) -> Result<ContextValues, StorageError> {
        let working = self.scopes.get(scope_id).cloned().ok_or_else(|| {
            StorageError::Invalid("load_context must be called before save_context".into())
        })?;
        let base = self.committed_scopes.get(scope_id).cloned().unwrap_or_default();
        let stored = stored.unwrap_or_else(|| ContextScope {
            scope_id: scope_id.to_owned(),
            ..Default::default()
        });
        if stored.revision == base.revision {
            return Ok(ContextValues { revision: working.revision, fields: working.fields });
        }
        let mut merged = stored.clone();
        for (name, value) in &working.fields {
            let loaded = base.fields.get(name);
            if loaded == Some(value) {
                continue;
            }
            let now = stored.fields.get(name);
            if now != loaded && now != Some(value) {
                // the refused values are never committed with the turn
                self.writes.remove(scope_id);
                return Err(StorageError::VersionConflict {
                    partition_key: scope_id.into(),
                    expected: base.revision,
                });
            }
            merged.fields.insert(name.clone(), value.clone());
        }
        for (name, schema) in &working.contracts {
            if merged.contracts.get(name).is_some_and(|other| other != schema) {
                return Err(StorageError::Invalid(format!(
                    "context scope {scope_id} has an incompatible contract for field {name}"
                )));
            }
            merged.contracts.insert(name.clone(), schema.clone());
        }
        for manifest in &working.manifests {
            match merged.manifests.iter_mut().find(|m| m.identity == manifest.identity) {
                Some(previous) => previous.clone_from(manifest),
                None => merged.manifests.push(manifest.clone()),
            }
        }
        if merged == stored {
            self.writes.remove(scope_id);
        } else {
            merged.revision = stored.revision.checked_add(1).ok_or_else(|| {
                StorageError::Invalid(format!("context scope {scope_id} exhausted its revision"))
            })?;
            let write =
                ContextScopeWrite { expected_revision: stored.revision, scope: merged.clone() };
            self.writes.insert(scope_id.to_owned(), write);
        }
        let values = ContextValues { revision: merged.revision, fields: merged.fields.clone() };
        self.scopes.insert(scope_id.to_owned(), merged);
        Ok(values)
    }

    pub fn session_state(&self) -> Option<Value> {
        self.routing_state.clone()
    }

    pub fn committed_session(&self) -> Option<Value> {
        self.committed_routing.clone()
    }

    pub fn stage_session(&mut self, state: Value) -> Result<(), StorageError> {
        self.ensure_open()?;
        if self.read_only {
            return Err(StorageError::Invalid("session writes require an exclusive turn".into()));
        }
        check_state_size(
            Some(&crate::session_snapshot::routing_budget(&state)),
            self.scopes.values(),
        )?;
        self.routing_state = Some(state);
        Ok(())
    }

    pub fn writes(&self) -> Vec<ContextScopeWrite> {
        self.writes.values().cloned().collect()
    }

    /// A receipt covers its submitted snapshot, never changes staged while that write waited.
    pub fn acknowledge_session(&mut self, saved: Option<Value>) {
        self.committed_routing = saved;
    }

    pub fn acknowledge(&mut self) {
        self.committed_routing = self.routing_state.clone();
        for (id, write) in &self.writes {
            self.base_revisions.insert(id.clone(), write.scope.revision);
            self.committed_scopes.insert(id.clone(), write.scope.clone());
        }
        self.writes.clear();
    }

    pub fn rebase(
        &mut self,
        scopes: Vec<ContextScope>,
        routing_state: Option<Value>,
    ) -> Result<(), StorageError> {
        self.ensure_open()?;
        if !self.writes.is_empty() {
            return Err(StorageError::Invalid("context saves are still pending".into()));
        }
        let incoming = Self::new(scopes, routing_state, self.read_only)?;
        if incoming.scopes == self.committed_scopes {
            self.committed_routing = incoming.routing_state.clone();
            self.routing_state = incoming.routing_state;
        } else {
            *self = incoming;
        }
        Ok(())
    }

    /// Discard staged fields after an abandoned activation without claiming a durable save.
    pub fn abandon(&mut self) {
        self.routing_state = self.committed_routing.clone();
        self.scopes = self.committed_scopes.clone();
        self.base_revisions =
            self.committed_scopes.iter().map(|(id, scope)| (id.clone(), scope.revision)).collect();
        self.writes.clear();
    }

    pub fn closed(&self) -> bool {
        self.closed
    }

    pub fn close(&mut self) {
        self.closed = true;
    }
}

fn check_manifest(
    scope: &mut ContextScope,
    identity: &str,
    fields: &[ContextField],
) -> Result<(), StorageError> {
    let names: BTreeSet<_> = fields.iter().map(|field| field.name.as_str()).collect();
    if names.len() != fields.len() || names.contains("") {
        return Err(StorageError::Invalid(
            "persisted field names must be unique and nonempty".into(),
        ));
    }
    if let Some(previous) = scope.manifests.iter().find(|manifest| manifest.identity == identity) {
        for name in &previous.fields {
            if !names.contains(name.as_str()) {
                return Err(StorageError::Invalid(format!(
                    "context {identity} removed or renamed persisted field {name}; a migration is required"
                )));
            }
        }
    }
    for field in fields {
        if let Some(previous) = scope.contracts.get(&field.name)
            && previous != &field.schema
        {
            return Err(StorageError::Invalid(format!(
                "context scope {} has an incompatible contract for field {}",
                scope.scope_id, field.name
            )));
        }
    }
    for field in fields {
        scope.contracts.insert(field.name.clone(), field.schema.clone());
    }
    let manifest = ContextManifest {
        identity: identity.to_owned(),
        fields: names.into_iter().map(str::to_owned).collect(),
    };
    if let Some(previous) = scope.manifests.iter_mut().find(|m| m.identity == identity) {
        *previous = manifest;
    } else {
        scope.manifests.push(manifest);
    }
    Ok(())
}

/// The complete keyed data snapshot, counting every scope once and excluding schema metadata.
pub fn check_state_size<'a>(
    routing: Option<&Value>,
    scopes: impl IntoIterator<Item = &'a ContextScope>,
) -> Result<(), StorageError> {
    #[derive(Serialize)]
    struct Snapshot<'a> {
        scopes: BTreeMap<&'a str, &'a Map<String, Value>>,
        routing: Option<&'a Value>,
    }
    let snapshot = Snapshot {
        scopes: scopes.into_iter().map(|scope| (scope.scope_id.as_str(), &scope.fields)).collect(),
        routing,
    };
    struct Budget {
        bytes: usize,
        exceeded: bool,
    }
    impl std::io::Write for Budget {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.bytes = self.bytes.saturating_add(bytes.len());
            if self.bytes >= STATE_LIMIT {
                self.exceeded = true;
                return Err(std::io::Error::other("state exceeds its byte budget"));
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut budget = Budget { bytes: 0, exceeded: false };
    let result = serde_json::to_writer(&mut budget, &snapshot);
    if budget.exceeded {
        return Err(StorageError::TooLarge { what: "state".into(), limit: STATE_LIMIT });
    }
    result.map_err(|error| StorageError::NotSerializable("state".into(), error.to_string()))
}

pub fn scopes_from_rows(rows: &[Row]) -> Result<Vec<ContextScope>, StorageError> {
    rows.iter()
        .map(|row| {
            let columns =
                Cells::new(row, &["scope_id", "revision", "fields", "contracts", "manifests"])?;
            let fields: Value = columns.get(2)?;
            let contracts: Value = columns.get(3)?;
            let manifests: Value = columns.get(4)?;
            Ok(ContextScope {
                scope_id: columns.get(0)?,
                revision: columns.get(1)?,
                fields: serde_json::from_value(fields).map_err(decode)?,
                contracts: serde_json::from_value(contracts).map_err(decode)?,
                manifests: serde_json::from_value(manifests).map_err(decode)?,
            })
        })
        .collect()
}

fn decode(error: serde_json::Error) -> StorageError {
    StorageError::Invalid(format!("context scope: {error}"))
}

/// A revision mismatch fails a NOT NULL constraint, rolling back the enclosing batch. A
/// mismatched partition fence writes nothing, so the commit reports VersionConflict.
pub fn scope_write(
    partition_key: &str,
    write: &ContextScopeWrite,
    fence: Option<&Fence>,
) -> Result<Statement, StorageError> {
    if write.scope.scope_id.is_empty()
        || write.expected_revision < 0
        || write.scope.revision <= write.expected_revision
    {
        return Err(StorageError::Invalid("invalid context scope revision write".into()));
    }
    Ok(crate::thread::schema::UpsertScope {
        scope_id: &write.scope.scope_id,
        partition_key,
        expected_revision: write.expected_revision,
        revision: write.scope.revision,
        fields: SqlValue::json(&write.scope.fields),
        contracts: SqlValue::json(&write.scope.contracts),
        manifests: SqlValue::json(&write.scope.manifests),
        version: fence.map(|fence| fence.version),
        token: fence.map(|fence| fence.token.as_str()),
    }
    .bind())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::sqlite::{batch, query};
    use serde_json::json;

    fn field(name: &str, value: Value) -> ContextField {
        ContextField { name: name.into(), schema: json!({"type": "string"}), value }
    }

    #[test]
    fn scope_revisions_and_contracts_survive_restart_without_colliding() {
        let mut activation = ContextActivation::new(Vec::new(), None, false).unwrap();
        let first = vec![field("draft", json!("first"))];
        let second = vec![field("draft", json!("second"))];
        for (id, fields) in [("booking_a", &first), ("booking_b", &second)] {
            let loaded = activation.load(id, "Booking", fields).unwrap();
            activation.save(id, "Booking", loaded.revision, fields, None).unwrap();
        }
        let scopes = activation.writes().into_iter().map(|write| write.scope).collect();
        let mut restored = ContextActivation::new(scopes, None, false).unwrap();
        let a = restored.load("booking_a", "Booking", &second).unwrap();
        let b = restored.load("booking_b", "Booking", &first).unwrap();
        assert_eq!((a.revision, a.fields["draft"].clone()), (1, json!("first")));
        assert_eq!((b.revision, b.fields["draft"].clone()), (1, json!("second")));
        restored.save("booking_a", "Booking", a.revision, &second, None).unwrap();
        assert!(matches!(
            restored.save("booking_a", "Booking", a.revision, &first, None),
            Err(StorageError::VersionConflict { .. })
        ));
        assert_eq!(restored.writes()[0].expected_revision, 1);
        assert!(matches!(
            restored.load("booking_a", "Booking", &[field("renamed", json!("default"))]),
            Err(StorageError::Invalid(_))
        ));
        let mut incompatible = field("draft", json!(0));
        incompatible.schema = json!({"type": "integer"});
        assert!(matches!(
            restored.load("booking_a", "Shared", &[incompatible]),
            Err(StorageError::Invalid(_))
        ));
        assert_eq!(restored.writes()[0].scope.fields["draft"], json!("second"));
    }

    #[test]
    fn aggregate_size_refusal_preserves_every_staged_scope() {
        let mut activation = ContextActivation::new(Vec::new(), None, false).unwrap();
        let fields = vec![field("draft", json!("é\\\"".repeat(6000)))];
        let a = activation.load("a", "Booking", &fields).unwrap();
        activation.save("a", "Booking", a.revision, &fields, None).unwrap();
        let before = activation.writes();
        let b = activation.load("b", "Booking", &fields).unwrap();
        assert!(matches!(
            activation.save("b", "Booking", b.revision, &fields, None),
            Err(StorageError::TooLarge { .. })
        ));
        assert_eq!(activation.writes(), before);
        activation.close();
        assert!(activation.load("a", "Booking", &fields).is_err());
    }

    #[test]
    fn the_complete_encoded_state_must_be_strictly_under_the_limit() {
        let mut scope = ContextScope { scope_id: "root".into(), ..Default::default() };
        let empty = serde_json::to_vec(&json!({
            "scopes": {"root": {"draft": ""}}, "routing": null,
        }))
        .unwrap()
        .len();
        scope.fields.insert("draft".into(), json!("x".repeat(STATE_LIMIT - empty - 1)));
        assert!(check_state_size(None, [&scope]).is_ok());
        scope.fields.insert("draft".into(), json!("x".repeat(STATE_LIMIT - empty)));
        assert!(matches!(check_state_size(None, [&scope]), Err(StorageError::TooLarge { .. })));

        scope.fields.insert("draft".into(), json!("x".repeat(32_000)));
        let routing = json!({"frames": "x".repeat(34_000)});
        assert!(matches!(
            check_state_size(Some(&routing), [&scope]),
            Err(StorageError::TooLarge { .. })
        ));
    }

    #[test]
    fn scope_saves_are_durable_and_stale_revisions_rollback_the_entire_batch() {
        let mut conn = rusqlite::Connection::open_in_memory().unwrap();
        batch(&mut conn, &crate::thread::db::bootstrap()).unwrap();
        let field = ContextField {
            name: "draft".into(),
            schema: json!({"type": "string"}),
            value: json!("saved"),
        };
        let mut activation = ContextActivation::new(Vec::new(), None, false).unwrap();
        activation.load("root", "Booking", std::slice::from_ref(&field)).unwrap();
        activation.save("root", "Booking", 0, &[field], None).unwrap();
        let first = activation.writes().remove(0);
        batch(&mut conn, &[scope_write("desk", &first, None).unwrap()]).unwrap();
        let saved = scopes_from_rows(
            &query(&conn, &crate::thread::schema::SelectScopes { partition_key: "desk" }.bind())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(saved, vec![first.scope.clone()]);
        assert!(
            scopes_from_rows(
                &query(
                    &conn,
                    &crate::thread::schema::SelectScopes { partition_key: "other" }.bind()
                )
                .unwrap()
            )
            .unwrap()
            .is_empty()
        );

        let stale = scope_write("desk", &first, None).unwrap();
        let result = batch(&mut conn, &[Statement::raw("CREATE TABLE partial (body TEXT)"), stale]);
        assert!(result.is_err());
        assert!(
            query(&conn, &Statement::raw("SELECT name FROM sqlite_master WHERE name = 'partial'"))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            scopes_from_rows(
                &query(
                    &conn,
                    &crate::thread::schema::SelectScopes { partition_key: "desk" }.bind()
                )
                .unwrap()
            )
            .unwrap(),
            saved
        );
    }
}
