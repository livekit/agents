use parking_lot::Mutex;

use lk_agents_abi::storage::context::{AppStatement, AppTransaction};
use serde_json::Value;

use super::store::{ContextStore, Database};
use lk_agents_storage::StorageError;
use lk_agents_storage::context::{cell, statement};

// Both data planes execute reads and atomic batches, never an interactive transaction: writes are
// staged and applied together at the end, so a read after a write in the same transaction is refused.

/// One application transaction: independent, or joining the managed turn it began in.
pub struct Transaction {
    database: Database,
    /// The managed turn the writes join, and that turn's generation.
    joins: Option<(ContextStore, u64)>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    staged: Vec<AppStatement>,
    ended: bool,
}

impl Transaction {
    pub(crate) fn new(database: Database, joins: Option<(ContextStore, u64)>) -> Self {
        Self { database, joins, state: Mutex::default() }
    }

    fn state(&self) -> parking_lot::MutexGuard<'_, State> {
        self.state.lock()
    }

    fn ensure_open(state: &State) -> Result<(), StorageError> {
        if state.ended {
            return Err(StorageError::Invalid("the transaction has ended".into()));
        }
        Ok(())
    }
}

impl AppTransaction for Transaction {
    async fn execute(&self, sql: String, params: Option<Vec<Value>>) -> Result<(), StorageError> {
        let write = AppStatement { sql, params: params.unwrap_or_default() };
        statement(&write)?;
        let mut state = self.state();
        Self::ensure_open(&state)?;
        state.staged.push(write);
        Ok(())
    }

    async fn fetch(
        &self,
        sql: String,
        params: Option<Vec<Value>>,
    ) -> Result<Vec<Vec<Value>>, StorageError> {
        let read = statement(&AppStatement { sql, params: params.unwrap_or_default() })?;
        {
            let state = self.state();
            Self::ensure_open(&state)?;
            if !state.staged.is_empty() {
                return Err(StorageError::Invalid(
                    "a transaction reads committed records only: read before its first write, \
                     or in a transaction after this one commits"
                        .into(),
                ));
            }
        }
        let rows = self.database.query(read).await?;
        rows.iter().map(|row| row.iter().map(cell).collect()).collect()
    }

    async fn fetch_one(
        &self,
        sql: String,
        params: Option<Vec<Value>>,
    ) -> Result<Option<Vec<Value>>, StorageError> {
        Ok(self.fetch(sql, params).await?.into_iter().next())
    }

    async fn commit(&self) -> Result<(), StorageError> {
        let staged = {
            let mut state = self.state();
            Self::ensure_open(&state)?;
            state.ended = true;
            std::mem::take(&mut state.staged)
        };
        if staged.is_empty() {
            return Ok(());
        }
        match &self.joins {
            Some((store, turn)) => store.join_turn(*turn, staged).await,
            None => {
                let statements = staged.iter().map(statement).collect::<Result<_, _>>()?;
                self.database.batch(statements).await
            }
        }
    }

    fn rollback(&self) {
        let mut state = self.state();
        state.ended = true;
        state.staged.clear();
    }
}
