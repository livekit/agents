use std::borrow::Cow;

use serde::Serialize;
use serde_json::Value;

use crate::StorageError;
pub use crate::thread::schema::StatementKind;

/// One SQLite storage class, as a bind parameter or a cell.
#[derive(Debug, Clone, PartialEq)]
pub enum SqlValue {
    Null,
    Int(i64),
    Double(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl SqlValue {
    /// A JSON column's bind value: its text, for `jsonb(..)`.
    pub fn json<T: Serialize + ?Sized>(v: &T) -> SqlValue {
        SqlValue::Text(serde_json::to_string(v).expect("a JSON-shaped value"))
    }

    /// `NULL` for `None`, else [`SqlValue::json`].
    pub fn opt_json<T: Serialize>(v: Option<&T>) -> SqlValue {
        v.map_or(SqlValue::Null, SqlValue::json)
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            SqlValue::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            SqlValue::Text(s) => Some(s),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, SqlValue::Null)
    }
}

impl From<&str> for SqlValue {
    fn from(s: &str) -> Self {
        SqlValue::Text(s.to_owned())
    }
}

impl From<String> for SqlValue {
    fn from(s: String) -> Self {
        SqlValue::Text(s)
    }
}

impl From<i64> for SqlValue {
    fn from(i: i64) -> Self {
        SqlValue::Int(i)
    }
}

impl From<bool> for SqlValue {
    fn from(b: bool) -> Self {
        SqlValue::Int(i64::from(b))
    }
}

impl From<f64> for SqlValue {
    fn from(d: f64) -> Self {
        SqlValue::Double(d)
    }
}

impl From<Vec<u8>> for SqlValue {
    fn from(b: Vec<u8>) -> Self {
        SqlValue::Blob(b)
    }
}

impl<T: Into<SqlValue>> From<Option<T>> for SqlValue {
    fn from(v: Option<T>) -> Self {
        v.map_or(SqlValue::Null, Into::into)
    }
}

pub type Row = Vec<SqlValue>;

/// The first cell of the first row: a `RETURNING version`, a `COUNT(*)`, a single column read.
pub fn first_cell(rows: &[Row]) -> Option<&SqlValue> {
    rows.first().and_then(|row| row.first())
}

/// One executable statement: SQL with positional `?N` parameters and the values they bind. The
/// framework's own statements are declared with `statement!`; nothing else builds one but a
/// schema's DDL and the application's own SQL.
#[derive(Debug, Clone, PartialEq)]
pub struct Statement {
    sql: Cow<'static, str>,
    params: Vec<SqlValue>,
    kind: Option<StatementKind>,
}

impl Statement {
    /// A schema's DDL: binds nothing.
    pub fn ddl(sql: &'static str) -> Self {
        Self { sql: Cow::Borrowed(sql), params: Vec::new(), kind: None }
    }

    /// SQL the application wrote, with its values.
    pub(crate) fn app(sql: String, params: Vec<SqlValue>) -> Self {
        Self { sql: sql.into(), params, kind: None }
    }

    /// Any SQL, binding nothing: a test's setup or probe.
    #[cfg(any(test, feature = "testing"))]
    pub fn raw(sql: impl Into<Cow<'static, str>>) -> Self {
        Self { sql: sql.into(), params: Vec::new(), kind: None }
    }

    /// A test's statement with these values.
    #[cfg(any(test, feature = "testing"))]
    pub fn with(self, params: Vec<SqlValue>) -> Self {
        Self { params, ..self }
    }

    pub fn sql(&self) -> &str {
        &self.sql
    }

    pub fn params(&self) -> &[SqlValue] {
        &self.params
    }

    /// What a framework statement does, when it is one a connection may tell apart.
    pub fn kind(&self) -> Option<StatementKind> {
        self.kind
    }
}

/// One statement's answer in a batch: the rows it returned, or the rows it changed.
#[derive(Debug, Clone, PartialEq)]
pub enum StatementResult {
    Rows(Vec<Row>),
    Exec { rows_affected: i64, last_insert_id: i64 },
}

impl StatementResult {
    /// The rows of a statement that returned some; empty for one that did not.
    pub fn rows(&self) -> &[Row] {
        match self {
            StatementResult::Rows(r) => r,
            StatementResult::Exec { .. } => &[],
        }
    }

    pub fn rows_affected(&self) -> i64 {
        match self {
            StatementResult::Rows(_) => 0,
            StatementResult::Exec { rows_affected, .. } => *rows_affected,
        }
    }

    /// The first cell as an integer: a `RETURNING version`, a `COUNT(*)`.
    pub fn first_int(&self) -> Option<i64> {
        first_cell(self.rows()).and_then(SqlValue::as_i64)
    }
}

/// An atomic batch's answer: one result per statement, in order. Its existence means the batch
/// committed.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchResult {
    pub results: Vec<StatementResult>,
}

impl BatchResult {
    /// The result of the statement at `i`; a missing one is a malformed answer, never a
    /// zero-row success.
    pub fn at(&self, i: usize) -> Result<&StatementResult, StorageError> {
        self.results.get(i).ok_or_else(|| {
            StorageError::Invalid(format!(
                "a batch answered {} results, statement {i} has none",
                self.results.len()
            ))
        })
    }
}

/// Typed reads of one row's cells, positional, each failure naming the column.
pub struct Cells<'a> {
    row: &'a [SqlValue],
    columns: &'static [&'static str],
}

impl<'a> Cells<'a> {
    pub fn new(
        row: &'a [SqlValue],
        columns: &'static [&'static str],
    ) -> Result<Self, StorageError> {
        if row.len() != columns.len() {
            return Err(StorageError::Invalid(format!(
                "expected {} columns, got {}",
                columns.len(),
                row.len()
            )));
        }
        Ok(Self { row, columns })
    }

    /// Cell `i`, typed; a mismatch names the column.
    pub fn get<T: FromCell>(&self, i: usize) -> Result<T, StorageError> {
        T::from_cell(&self.row[i]).map_err(|expected| {
            StorageError::Invalid(format!("{}: expected {expected}", self.columns[i]))
        })
    }

    /// A record following a named prefix in a joined or paged row.
    pub fn followed_by<T: Table>(
        row: &'a [SqlValue],
        prefix: &'static [&'static str],
    ) -> Result<(Self, T), StorageError> {
        if row.len() != prefix.len() + T::COLUMNS.len() {
            return Err(StorageError::Invalid("invalid paged row width".into()));
        }
        let (head, tail) = row.split_at(prefix.len());
        Ok((Self::new(head, prefix)?, T::from_row(tail)?))
    }
}

/// A column's Rust type, read from its cell; the error is what was expected.
/// A record read from one table's rows: `#[table]` (lk-agents-host-derive) implements it.
pub trait Table: Sized {
    /// The columns, in declaration order.
    const COLUMNS: &'static [&'static str];
    /// The column list a read selects: `json(col)` for a JSONB column.
    const SELECT: &'static str;
    /// The record of a row read with [`Self::SELECT`].
    fn from_row(row: &[SqlValue]) -> Result<Self, StorageError>;
}

pub trait FromCell: Sized {
    fn from_cell(cell: &SqlValue) -> Result<Self, StorageError>;
}

impl FromCell for i64 {
    fn from_cell(cell: &SqlValue) -> Result<Self, StorageError> {
        cell.as_i64().ok_or_else(|| StorageError::Invalid("an integer".into()))
    }
}

impl FromCell for String {
    fn from_cell(cell: &SqlValue) -> Result<Self, StorageError> {
        cell.as_str().map(str::to_owned).ok_or_else(|| StorageError::Invalid("text".into()))
    }
}

/// A JSONB column, read as `json(col)` text.
impl FromCell for Value {
    fn from_cell(cell: &SqlValue) -> Result<Self, StorageError> {
        let text = cell.as_str().ok_or_else(|| StorageError::Invalid("JSON text".into()))?;
        serde_json::from_str(text).map_err(|e| StorageError::Invalid(format!("JSON: {e}")))
    }
}

/// A typed JSONB column.
macro_rules! json_cell {
    ($($t:ty),*) => {$(
        impl $crate::sql::FromCell for $t {
            fn from_cell(cell: &$crate::sql::SqlValue) -> Result<Self, $crate::StorageError> {
                serde_json::from_value(<serde_json::Value as $crate::sql::FromCell>::from_cell(cell)?).map_err(|e| $crate::StorageError::Invalid(format!("JSON: {e}")))
            }
        }
    )*};
}

impl<T: FromCell> FromCell for Option<T> {
    fn from_cell(cell: &SqlValue) -> Result<Self, StorageError> {
        if cell.is_null() { Ok(None) } else { T::from_cell(cell).map(Some) }
    }
}

/// Whether `column` is a column of `table` in `ddl`, JSONB exactly when `json`, nullable exactly
/// when `nullable`. Each `#[table]` record asserts it of each field at compile time.
pub const fn is_column(ddl: &str, table: &str, column: &str, json: bool, nullable: bool) -> bool {
    let (d, t, c) = (ddl.as_bytes(), table.as_bytes(), column.as_bytes());
    let mut i = 0;
    while !(at(d, i, b"CREATE TABLE ") && at(d, i + 13, t) && at(d, i + 13 + t.len(), b" (")) {
        i += 1;
        if i >= d.len() {
            return false;
        }
    }
    // one column per line until the table's `);`
    loop {
        while i < d.len() && d[i] != b'\n' {
            i += 1;
        }
        while i < d.len() && (d[i] == b'\n' || d[i] == b' ') {
            i += 1;
        }
        if i >= d.len() || at(d, i, b");") {
            return false;
        }
        if at(d, i, c) && i + c.len() < d.len() && d[i + c.len()] == b' ' {
            let mut j = i + c.len();
            while d[j] == b' ' {
                j += 1;
            }
            let is_json = at(d, j, b"JSONB");
            let mut not_null = false;
            while j < d.len() && d[j] != b'\n' && !at(d, j, b"--") {
                not_null = not_null || at(d, j, b"NOT NULL") || at(d, j, b"PRIMARY KEY");
                j += 1;
            }
            return is_json == json && not_null != nullable;
        }
    }
}

const fn at(d: &[u8], i: usize, pat: &[u8]) -> bool {
    if i + pat.len() > d.len() {
        return false;
    }
    let mut k = 0;
    while k < pat.len() {
        if d[i + k] != pat[k] {
            return false;
        }
        k += 1;
    }
    true
}

/// A declared statement: its SQL, with `:field` placeholders, and the values it binds, as fields.
pub(crate) trait Bind {
    /// As written, with `:field` placeholders.
    const SQL: &'static str;
    /// The fields, in the order their values are sent.
    const FIELDS: &'static [&'static str];
    const KIND: Option<StatementKind> = None;
    /// As sent: each `:field` as `?N`.
    fn sql() -> &'static str;
    /// The values, in [`Self::FIELDS`] order.
    fn values(self) -> Vec<SqlValue>;
    /// The executable statement with this declaration's values.
    fn bind(self) -> Statement
    where
        Self: Sized,
    {
        Statement { sql: Cow::Borrowed(Self::sql()), params: self.values(), kind: Self::KIND }
    }
}

/// [`Statement::SQL`] with each `:field` as `?N`, `N` the field's position in `fields`.
pub(crate) fn numbered(sql: &str, fields: &[&str]) -> String {
    let mut out = String::with_capacity(sql.len());
    let mut rest = sql;
    while let Some(at) = rest.find(':') {
        out.push_str(&rest[..at]);
        let tail = &rest[at + 1..];
        let len =
            tail.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(tail.len());
        let name = &tail[..len];
        let i = fields
            .iter()
            .position(|f| *f == name)
            .unwrap_or_else(|| panic!("`:{name}` is not a field of the statement {sql}"));
        out.push_str(&format!("?{}", i + 1));
        rest = &tail[len..];
    }
    out.push_str(rest);
    out.trim().to_owned()
}

/// Whether `sql`'s `:placeholders` are exactly `fields`: each placeholder a field, each field used.
/// Checked when a statement is declared, so a mismatch does not compile.
pub(crate) const fn placeholders_are(sql: &str, fields: &[&str]) -> bool {
    let sql = sql.as_bytes();
    let mut used = [false; 16];
    let mut i = 0;
    while i < sql.len() {
        if sql[i] == b':' {
            let start = i + 1;
            let mut end = start;
            while end < sql.len() && (sql[end].is_ascii_alphanumeric() || sql[end] == b'_') {
                end += 1;
            }
            let mut f = 0;
            while f < fields.len()
                && !(end - start == fields[f].len() && at(sql, start, fields[f].as_bytes()))
            {
                f += 1;
            }
            if f == fields.len() {
                return false;
            }
            used[f] = true;
            i = end;
        } else {
            i += 1;
        }
    }
    let mut f = 0;
    while f < fields.len() {
        if !used[f] {
            return false;
        }
        f += 1;
    }
    true
}

/// Declares a statement: `Name<'a> { field: Type, .. } => "SQL with :field placeholders"`, with
/// `as Kind` before the `=>` when it is a [`StatementKind`]. A JSON column's field is a
/// [`SqlValue`] made with [`SqlValue::json`].
macro_rules! statement {
    (
        $(#[$doc:meta])*
        $name:ident $(<$lt:lifetime>)? { $($field:ident: $ty:ty),* $(,)? } $(as $kind:ident)? => $sql:literal
    ) => {
        $(#[$doc])*
        pub(crate) struct $name$(<$lt>)? {
            $(pub $field: $ty,)*
        }

        const _: () = assert!(
            $crate::sql::placeholders_are($sql, &[$(stringify!($field)),*]),
            concat!(stringify!($name), ": every :placeholder must be a field and every field used"),
        );

        impl$(<$lt>)? $crate::sql::Bind for $name$(<$lt>)? {
            const SQL: &'static str = $sql;
            const FIELDS: &'static [&'static str] = &[$(stringify!($field)),*];
            $(const KIND: Option<$crate::sql::StatementKind> =
                Some($crate::sql::StatementKind::$kind);)?
            fn sql() -> &'static str {
                static SENT: std::sync::LazyLock<String> =
                    std::sync::LazyLock::new(|| $crate::sql::numbered(<$name>::SQL, <$name>::FIELDS));
                &SENT
            }
            fn values(self) -> Vec<$crate::sql::SqlValue> {
                vec![$(self.$field.into()),*]
            }
        }
    };
}

pub(crate) use {json_cell, statement};

/// Split table/index DDL into statements for an atomic connection batch.
pub fn schema_statements(schema: &str) -> impl Iterator<Item = &str> {
    SchemaStatements { schema, start: 0, i: 0, lex: Lex::Code, has_sql: false }
}

/// What the DDL splitter is reading.
#[derive(Clone, Copy)]
enum Lex {
    Code,
    LineComment,
    BlockComment,
    /// Inside a quoted string or name, ending at this byte.
    Quoted(u8),
}

struct SchemaStatements<'a> {
    schema: &'a str,
    /// Where the current statement starts.
    start: usize,
    /// The next byte to read.
    i: usize,
    lex: Lex,
    /// The current statement holds more than whitespace and comments.
    has_sql: bool,
}

impl<'a> Iterator for SchemaStatements<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        let bytes = self.schema.as_bytes();
        while self.i < bytes.len() {
            let byte = bytes[self.i];
            let next = bytes.get(self.i + 1).copied();
            self.i += 1;
            if let Some(statement) = self.step(byte, next) {
                return Some(statement);
            }
        }
        if !self.has_sql {
            return None;
        }
        self.has_sql = false;
        let schema = self.schema;
        Some(schema[self.start..].trim())
    }
}

impl<'a> SchemaStatements<'a> {
    /// Reads one byte; a `;` outside comments and quotes ends a statement.
    fn step(&mut self, byte: u8, next: Option<u8>) -> Option<&'a str> {
        match self.lex {
            Lex::Code => return self.code(byte, next),
            Lex::LineComment if byte == b'\n' => self.lex = Lex::Code,
            Lex::LineComment => {}
            Lex::BlockComment if byte == b'*' && next == Some(b'/') => {
                self.lex = Lex::Code;
                self.i += 1;
            }
            Lex::BlockComment => {}
            Lex::Quoted(end) => self.quoted(byte, next, end),
        }
        None
    }

    fn code(&mut self, byte: u8, next: Option<u8>) -> Option<&'a str> {
        match (byte, next) {
            (b'-', Some(b'-')) => {
                self.lex = Lex::LineComment;
                self.i += 1;
            }
            (b'/', Some(b'*')) => {
                self.lex = Lex::BlockComment;
                self.i += 1;
            }
            (b'\'' | b'"' | b'`' | b'[', _) => {
                self.lex = Lex::Quoted(if byte == b'[' { b']' } else { byte });
                self.has_sql = true;
            }
            (b';', _) => return self.end_statement(),
            _ => self.has_sql |= !byte.is_ascii_whitespace(),
        }
        None
    }

    /// A doubled closing quote escapes itself, except in a bracketed name.
    fn quoted(&mut self, byte: u8, next: Option<u8>, end: u8) {
        if byte != end {
            return;
        }
        if end != b']' && next == Some(end) {
            self.i += 1;
        } else {
            self.lex = Lex::Code;
        }
    }

    /// Ends the statement at the `;` just read; one of only comments and whitespace is skipped.
    fn end_statement(&mut self) -> Option<&'a str> {
        let schema = self.schema;
        let statement = &schema[self.start..self.i];
        self.start = self.i;
        if !self.has_sql {
            return None;
        }
        self.has_sql = false;
        Some(statement.trim())
    }
}

#[cfg(test)]
mod schema_tests {
    use super::*;
    use crate::thread::schema::THREAD_SCHEMA;

    #[test]
    fn a_fresh_thread_schema_accepts_a_task() {
        // Keep the regression even when an upstream schema revision rewords its comments.
        let schema = THREAD_SCHEMA.replace(
            "CREATE TABLE tasks (",
            "CREATE TABLE tasks (\n-- Task states; submitted, working, completed.\n",
        );
        let mut db = rusqlite::Connection::open_in_memory().unwrap();
        let tx = db.transaction().unwrap();
        for statement in schema_statements(&schema) {
            tx.execute(statement, []).unwrap_or_else(|e| panic!("{e}: {statement}"));
        }
        tx.commit().unwrap();
        db.execute(
            "INSERT INTO tasks (task_id, partition_key, message_id, status, updated_at_ms, data) \
             VALUES ('AST_first', 'front-desk', 'first', 'submitted', 1, '{}')",
            [],
        )
        .unwrap();
        let task: (String, String) = db
            .query_row(
                "SELECT message_id, status FROM tasks WHERE task_id = 'AST_first'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(task, ("first".into(), "submitted".into()));
    }

    #[test]
    fn schema_comments_and_quoted_values_preserve_statement_boundaries() {
        let schema = r#"
-- A semicolon here; must not terminate a statement.
/* Nor here; */ CREATE TABLE "semi;colon" (
    [key;name] TEXT DEFAULT 'it''s; -- /* text */',
    `value;name` TEXT
);
INSERT INTO "semi;colon" (`value;name`) VALUES ('hello;world');
; -- A comment-only tail;
/* with another semicolon; */
"#;
        let db = rusqlite::Connection::open_in_memory().unwrap();
        for statement in schema_statements(schema) {
            db.execute(statement, []).unwrap_or_else(|e| panic!("{e}: {statement}"));
        }
        let row: (String, String) = db
            .query_row(r#"SELECT * FROM "semi;colon""#, [], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap();
        assert_eq!(row, ("it's; -- /* text */".into(), "hello;world".into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread::schema::THREAD_SCHEMA;

    #[test]
    fn a_column_matches_by_name_nullability_and_json() {
        let ddl = THREAD_SCHEMA;
        assert!(is_column(ddl, "tasks", "internal", true, true));
        assert!(!is_column(ddl, "tasks", "internal", false, true), "JSONB read as text");
        assert!(!is_column(ddl, "tasks", "status", false, true), "NOT NULL read as an Option");
        assert!(!is_column(ddl, "tasks", "nope", false, false));
        assert!(!is_column(ddl, "items", "status", false, false), "another table's column");
        assert!(is_column(ddl, "events", "id", false, false), "a primary key is not null");
    }

    #[test]
    fn a_json_column_reads_back_the_float_it_was_written_with() {
        let cell = SqlValue::json(&0.10850024223327637_f64);
        assert_eq!(Value::from_cell(&cell).unwrap(), serde_json::json!(0.10850024223327637_f64));
    }

    #[test]
    fn placeholders_are_fields_and_sent_numbered() {
        assert!(placeholders_are("x = :a AND y = :b AND z = :a", &["a", "b"]));
        assert!(!placeholders_are("x = :a", &["a", "b"]), "an unused field");
        assert!(!placeholders_are("x = :ab", &["a"]), "a placeholder that is no field");
        assert_eq!(
            numbered("x = :b AND y = :a AND z = :b", &["a", "b"]),
            "x = ?2 AND y = ?1 AND z = ?2"
        );
    }
}
