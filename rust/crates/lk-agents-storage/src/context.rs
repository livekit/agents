use std::collections::BTreeMap;

use lk_agents_abi::storage::context::{AppStatement, ContextScope, ContextScopeWrite};
use serde::Serialize;
use serde_json::{Map, Number, Value};

use crate::StorageError;
use crate::sql::{Bind, Cells, Row, SqlValue, Statement};
use crate::thread::db::{Fence, STATE_LIMIT};

/// The complete keyed data snapshot, counting every scope once and excluding schema metadata.
pub fn check_state_size<'a>(
    state: Option<&Value>,
    scopes: impl IntoIterator<Item = &'a ContextScope>,
) -> Result<(), StorageError> {
    #[derive(Serialize)]
    struct Snapshot<'a> {
        scopes: BTreeMap<&'a str, &'a Map<String, Value>>,
        state: Option<&'a Value>,
    }
    let snapshot = Snapshot {
        scopes: scopes.into_iter().map(|scope| (scope.scope_id.as_str(), &scope.fields)).collect(),
        state,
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

/// An application statement as the data plane executes it.
pub fn statement(s: &AppStatement) -> Result<Statement, StorageError> {
    let params = s.params.iter().map(param).collect::<Result<_, _>>()?;
    Ok(Statement::app(s.sql.clone(), params))
}

fn param(value: &Value) -> Result<SqlValue, StorageError> {
    let invalid = || {
        StorageError::Invalid(format!(
            "SQL parameter {value}: expected null, a boolean, an integer, a float or a string"
        ))
    };
    Ok(match value {
        Value::Null => SqlValue::Null,
        Value::Bool(b) => (*b).into(),
        Value::Number(n) if n.is_f64() => SqlValue::Double(n.as_f64().ok_or_else(invalid)?),
        Value::Number(n) => SqlValue::Int(n.as_i64().ok_or_else(invalid)?),
        Value::String(s) => SqlValue::Text(s.clone()),
        Value::Array(_) | Value::Object(_) => return Err(invalid()),
    })
}

/// An application row's cell as the host reads it.
pub fn cell(value: &SqlValue) -> Result<Value, StorageError> {
    Ok(match value {
        SqlValue::Null => Value::Null,
        SqlValue::Int(i) => (*i).into(),
        SqlValue::Double(d) => Number::from_f64(*d).map_or(Value::Null, Value::Number),
        SqlValue::Text(s) => s.clone().into(),
        SqlValue::Blob(_) => {
            return Err(StorageError::Invalid(
                "a BLOB column cannot be read as an application row value: select hex(...)".into(),
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::sqlite::{batch, query};
    use serde_json::json;

    #[test]
    fn the_complete_encoded_state_must_be_strictly_under_the_limit() {
        let mut scope = ContextScope { scope_id: "root".into(), ..Default::default() };
        let empty = serde_json::to_vec(&json!({
            "scopes": {"root": {"draft": ""}}, "state": null,
        }))
        .unwrap()
        .len();
        scope.fields.insert("draft".into(), json!("x".repeat(STATE_LIMIT - empty - 1)));
        assert!(check_state_size(None, [&scope]).is_ok());
        scope.fields.insert("draft".into(), json!("x".repeat(STATE_LIMIT - empty)));
        assert!(matches!(check_state_size(None, [&scope]), Err(StorageError::TooLarge { .. })));

        scope.fields.insert("draft".into(), json!("x".repeat(32_000)));
        let state = json!({"frames": "x".repeat(34_000)});
        assert!(matches!(
            check_state_size(Some(&state), [&scope]),
            Err(StorageError::TooLarge { .. })
        ));
    }

    #[test]
    fn scope_saves_are_durable_and_stale_revisions_rollback_the_entire_batch() {
        let mut conn = rusqlite::Connection::open_in_memory().unwrap();
        batch(&mut conn, &crate::thread::db::bootstrap()).unwrap();
        let mut scope = ContextScope { scope_id: "root".into(), revision: 1, ..Default::default() };
        scope.fields.insert("draft".into(), json!("saved"));
        let first = ContextScopeWrite { expected_revision: 0, scope };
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
