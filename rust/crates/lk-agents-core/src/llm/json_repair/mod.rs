// Translation of json_repair v0.60.1's schema-free, non-streaming recovery path.
// Copyright (c) 2023 Stefano Baccianella. MIT; see fixtures/json_repair/LICENSE.

use serde_json::{Map, Value};
mod string;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Context {
    Key,
    Value,
    Array,
}
struct Parser {
    chars: Vec<char>,
    index: usize,
    contexts: Vec<Context>,
    depth: usize,
    limit_hit: bool,
}
fn empty() -> Value {
    Value::String(String::new())
}
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
        Value::Number(v) => v.as_f64() != Some(0.0),
    }
}
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, v)| b.get(k).is_some_and(|b| same(v, b)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Null, Value::Null)
        | (Value::Bool(_), Value::Bool(_))
        | (Value::String(_), Value::String(_)) => true,
        (Value::Number(a), Value::Number(b)) => a.is_f64() == b.is_f64(),
        _ => false,
    }
}
/// The span of an object's two braces; a longer empty object had a body it could not read.
const BRACES: usize = 2;
/// A `[` where a key was expected continues `prev`, the previous value's array. When `prev`'s
/// arrays share one width, its trailing scalars are regrouped into rows of that width.
fn merge_into_previous_array(prev: &mut Vec<Value>, next: Vec<Value>) {
    let lengths: Vec<usize> = prev.iter().filter_map(|v| v.as_array().map(Vec::len)).collect();
    let width = lengths.first().copied().filter(|n| *n > 0 && lengths.iter().all(|x| x == n));
    let Some(width) = width else {
        if let [Value::Array(inner)] = next.as_slice() {
            prev.extend(inner.iter().cloned());
        } else {
            prev.extend(next);
        }
        return;
    };
    let tail_start = prev.iter().rposition(Value::is_array).map(|i| i + 1).unwrap_or(0);
    let tail = prev.split_off(tail_start);
    if tail.len().is_multiple_of(width) {
        prev.extend(tail.chunks(width).map(|c| Value::Array(c.to_vec())));
    } else {
        prev.extend(tail);
    }
    if next.is_empty() {
        return;
    }
    if next.iter().all(Value::is_array) {
        prev.extend(next);
    } else {
        prev.push(Value::Array(next));
    }
}
fn quote(c: char) -> bool {
    matches!(c, '"' | '\'' | '“' | '”')
}
fn closing(c: char) -> char {
    if c == '“' { '”' } else { c }
}
impl Parser {
    fn at(&self, offset: isize) -> Option<char> {
        self.index.checked_add_signed(offset).and_then(|i| self.chars.get(i)).copied()
    }
    fn current(&self) -> Option<Context> {
        self.contexts.last().copied()
    }
    fn has(&self, c: Context) -> bool {
        self.contexts.contains(&c)
    }
    fn scroll(&self, mut i: isize) -> isize {
        while self.at(i).is_some_and(char::is_whitespace) {
            i += 1;
        }
        i
    }
    fn ws(&mut self) {
        self.index += self.scroll(0) as usize;
    }
    fn skip(&self, targets: &[char], mut i: isize) -> isize {
        let mut slashes = 0;
        while let Some(c) = self.at(i) {
            if c == '\\' {
                slashes += 1;
            } else {
                if targets.contains(&c) && slashes % 2 == 0 {
                    break;
                }
                slashes = 0;
            }
            i += 1;
        }
        i
    }
    fn slice(&self, a: usize, b: usize) -> String {
        self.chars[a.min(self.chars.len())..b.min(self.chars.len())].iter().collect()
    }
    fn in_context(&mut self, c: Context, f: impl FnOnce(&mut Self) -> Value) -> Value {
        self.contexts.push(c);
        let v = f(self);
        self.contexts.pop();
        v
    }
    fn json(&mut self) -> Value {
        if self.depth >= 64 {
            self.limit_hit = true;
            self.index = self.chars.len();
            return empty();
        }
        self.depth += 1;
        let value = loop {
            match self.at(0) {
                None => break empty(),
                Some('{') => {
                    self.index += 1;
                    break self.object();
                }
                Some('[') => {
                    self.index += 1;
                    break self.array(']');
                }
                Some('(') => {
                    if self.current().is_none() && !self.top_paren() {
                        self.index += 1;
                        continue;
                    }
                    let tuple = self.explicit_tuple();
                    self.index += 1;
                    let mut arr = self.array(')');
                    if !tuple
                        && let Value::Array(ref mut a) = arr
                        && a.len() == 1
                        && let Some(only) = a.pop()
                    {
                        arr = only;
                    }
                    break arr;
                }
                Some(c) if self.current().is_some() && (quote(c) || c.is_alphabetic()) => {
                    break self.string();
                }
                Some(c)
                    if self.current().is_some() && (c.is_ascii_digit() || c == '-' || c == '.') =>
                {
                    break self.number();
                }
                Some('#' | '/') => break self.comment(),
                _ => self.index += 1,
            }
        };
        self.depth -= 1;
        value
    }
    fn comment(&mut self) -> Value {
        loop {
            match (self.at(0), self.at(1)) {
                (Some('#'), _) => {
                    while self.at(0).is_some_and(|c| {
                        !matches!(c, '\n' | '\r')
                            && !(c == ']' && self.has(Context::Array))
                            && !(c == '}' && self.has(Context::Value))
                    }) {
                        self.index += 1;
                    }
                }
                (Some('/'), Some('/')) => {
                    self.index += "//".len();
                    while self.at(0).is_some_and(|c| !matches!(c, '\n' | '\r')) {
                        self.index += 1;
                    }
                }
                (Some('/'), Some('*')) => self.skip_block_comment(),
                _ => self.index += 1,
            }
            if self.current().is_some() {
                return empty();
            }
            self.ws();
            if !matches!(self.at(0), Some('#' | '/')) {
                return self.json();
            }
        }
    }
    /// From `/*` past the closing `*/`, or to the end of input.
    fn skip_block_comment(&mut self) {
        self.index += "/*".len();
        while self.at(0).is_some() {
            if self.at(0) == Some('*') && self.at(1) == Some('/') {
                self.index += "*/".len();
                return;
            }
            self.index += 1;
        }
    }
    fn number(&mut self) -> Value {
        let start = self.index;
        let mut number = String::new();
        while let Some(c) = self.at(0) {
            if !"0123456789-.eE/,_".contains(c)
                || (c == ',' && self.current() == Some(Context::Array))
            {
                break;
            }
            if c != '_' {
                number.push(c);
            }
            self.index += 1;
        }
        if self.at(0).is_some_and(char::is_alphabetic) {
            self.index = start;
            return self.string();
        }
        if number.ends_with(['-', 'e', 'E', '/', ',']) {
            number.pop();
            self.index = self.index.saturating_sub(1);
        }
        if number.contains(',') {
            return Value::String(number);
        }
        if let Ok(n) = number.parse::<i64>() {
            return n.into();
        }
        if let Ok(n) = number.parse::<u64>() {
            return n.into();
        }
        if let Ok(n) = number.parse::<f64>()
            && let Some(n) = serde_json::Number::from_f64(n)
        {
            return n.into();
        }
        Value::String(number)
    }
    fn array(&mut self, end: char) -> Value {
        if self.depth >= 64 {
            self.limit_hit = true;
            self.index = self.chars.len();
            return empty();
        }
        self.depth += 1;
        let result = self.array_body(end);
        self.depth -= 1;
        result
    }
    fn array_body(&mut self, end: char) -> Value {
        self.in_context(Context::Array, |p| {
            let mut arr = Vec::new();
            p.ws();
            while p.at(0).is_some_and(|c| c != end && c != '}') {
                let before = p.index;
                let value = if let Some(q) = p.at(0).filter(|c| quote(*c)) {
                    let i = p.skip(&[q], 1);
                    let i = p.scroll(i + 1);
                    if p.at(i) == Some(':') { p.object() } else { p.string() }
                } else {
                    p.json()
                };
                if matches!(&value,Value::String(s) if s.is_empty())
                    || matches!(&value,Value::Array(a) if a.is_empty())
                    || matches!(&value,Value::Object(o) if o.is_empty())
                {
                    if !matches!(p.at(0),Some(c) if c==end||c==',') {
                        p.index += 1;
                    } else {
                        arr.push(value);
                    }
                } else if !(value == Value::String("...".into()) && p.at(-1) == Some('.')) {
                    arr.push(value);
                }
                while p.at(0).is_some_and(|c| c != end && (c.is_whitespace() || c == ',')) {
                    p.index += 1;
                }
                if p.index == before {
                    p.index += 1;
                }
            }
            p.index += 1;
            Value::Array(arr)
        })
    }
    fn object(&mut self) -> Value {
        if self.depth >= 64 {
            self.limit_hit = true;
            self.index = self.chars.len();
            return empty();
        }
        self.depth += 1;
        let result = self.object_body();
        self.depth -= 1;
        result
    }
    fn object_body(&mut self) -> Value {
        let mut obj = Map::new();
        let start = self.index;
        let parent = self.current();
        while self.at(0).is_some_and(|c| c != '}') {
            let before = self.index;
            self.ws();
            if self.at(0) == Some(':') {
                self.index += 1;
            }
            let mut rollback = self.index;
            let key = self
                .in_context(Context::Key, |p| p.object_key(&mut obj, &mut rollback))
                .as_str()
                .unwrap_or("")
                .to_owned();
            if self.has(Context::Array)
                && parent != Some(Context::Value)
                && obj.contains_key(&key)
                && self.repeated_key_opens_object(rollback)
            {
                // An array cut off by the end of the input leaves the cursor one past it.
                self.chars.insert(rollback.min(self.chars.len()), '{');
                self.index = rollback.saturating_sub(1);
                break;
            }
            self.ws();
            if self.at(0).is_none() || self.at(0) == Some('}') {
                continue;
            }
            self.index += 1;
            let value = self.in_context(Context::Value, |p| {
                p.ws();
                if matches!(p.at(0), Some(',' | '}')) { empty() } else { p.json() }
            });
            obj.insert(key, value);
            if matches!(self.at(0), Some(',' | '\'' | '"')) {
                self.index += 1;
            }
            if self.at(0) == Some(']') && self.has(Context::Array) {
                self.index = self.index.saturating_sub(1);
                break;
            }
            self.ws();
            if before == self.index {
                self.index += 1;
            }
        }
        self.index += 1;
        if obj.is_empty()
            && self.index.saturating_sub(start) > BRACES
            && let Some(value) = self.reread_empty_object(start)
        {
            return value;
        }
        self.close_object(&mut obj);
        Value::Object(obj)
    }
    /// Reads a key. A `[` where a key was expected continues the previous value's array.
    fn object_key(&mut self, obj: &mut Map<String, Value>, rollback: &mut usize) -> Value {
        loop {
            *rollback = self.index;
            if self.at(0) == Some('[')
                && !obj.is_empty()
                && let Some(Value::Array(prev)) = obj.values_mut().last()
            {
                self.index += 1;
                if let Value::Array(next) = self.array(']') {
                    merge_into_previous_array(prev, next);
                }
                self.ws();
                if self.at(0) == Some(',') {
                    self.index += 1;
                }
                self.ws();
                continue;
            }
            let key = self.string();
            if key == empty() {
                self.ws();
            }
            if key != empty() || matches!(self.at(0), Some(':' | '}')) || self.at(0).is_none() {
                return key;
            }
            self.ws();
        }
    }
    /// A key repeated inside an array starts the next object, unless a quoted key follows a
    /// comma and precedes a colon.
    fn repeated_key_opens_object(&self, rollback: usize) -> bool {
        let mut prev = rollback as isize - self.index as isize - 1;
        while self.at(prev).is_some_and(char::is_whitespace) {
            prev -= 1;
        }
        !(self.chars.get(rollback).copied().is_some_and(quote)
            && self.at(prev) == Some(',')
            && self.at(self.scroll(0)) == Some(':'))
    }
    /// An empty object's body read again: an escaped object (`{\"a\": 1}`), or bare values that
    /// are an array.
    fn reread_empty_object(&mut self, start: usize) -> Option<Value> {
        let body = self.slice(start, self.index.saturating_sub(1));
        if body.trim_start().starts_with("\\\"") {
            let normalized = self
                .slice(start.saturating_sub(1), self.index)
                .replace("\\\"", "\"")
                .replace("\\'", "'");
            return Some(repair(&normalized).unwrap_or_else(|_| {
                self.limit_hit = true;
                empty()
            }));
        }
        if body.contains(':') || body.trim().is_empty() || body.trim().starts_with(['#', '/']) {
            return None;
        }
        self.index = start;
        let result = self.in_context(Context::Key, |p| p.array(']'));
        self.contexts.push(Context::Key);
        Some(result)
    }
    /// Past the closing brace: inside a container a stray `}` is consumed; at the top level a
    /// comma and another quoted object continue this one.
    fn close_object(&mut self, obj: &mut Map<String, Value>) {
        if let Some(context) = self.current() {
            if self.at(0) == Some('}') && !matches!(context, Context::Key | Context::Value) {
                self.index += 1;
            }
            return;
        }
        self.ws();
        if self.at(0) != Some(',') {
            return;
        }
        self.index += 1;
        self.ws();
        if self.at(0).is_some_and(quote)
            && let Value::Object(add) = self.object()
        {
            obj.extend(add);
        }
    }
    fn parse(&mut self) -> Value {
        let first = self.json();
        if self.index >= self.chars.len() {
            return first;
        }
        let mut values = vec![first];
        while self.index < self.chars.len() {
            self.contexts.clear();
            let mut back = -1;
            while self.at(back).is_some_and(char::is_whitespace) {
                back -= 1;
            }
            let comma = self.at(self.scroll(0)) == Some(',') || self.at(back) == Some(',');
            let next = self.json();
            if truthy(&next) {
                if values.last().is_some_and(|last| !comma && same(last, &next) || !truthy(last)) {
                    values.pop();
                }
                values.push(next);
            } else {
                self.index += 1;
            }
        }
        match <[Value; 1]>::try_from(values) {
            Ok([only]) => only,
            Err(values) => Value::Array(values),
        }
    }
}
/// The input nests deeper than the repair follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("JSON repair exceeded maximum nesting depth")]
pub struct NestingTooDeep;

/// JSON-compatible recovery. No file handles, language runtimes, schema callbacks or logging sinks.
pub fn repair(raw: &str) -> Result<Value, NestingTooDeep> {
    if let Ok(value) = serde_json::from_str(raw) {
        return Ok(value);
    }
    let mut parser = Parser {
        chars: raw.chars().collect(),
        index: 0,
        contexts: Vec::new(),
        depth: 0,
        limit_hit: false,
    };
    let value = parser.parse();
    if parser.limit_hit { Err(NestingTooDeep) } else { Ok(value) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_repeated_key_after_an_array_cut_off_by_the_end_is_repaired() {
        // The cut-off array leaves the cursor one past the end, where the new object is inserted.
        for text in [r#"[{"": [1] [2"#, "[{/:()["] {
            assert!(repair(text).is_ok(), "{text}");
        }
        assert_eq!(repair(r#"[{"": [1] [2"#).unwrap(), serde_json::json!([{"": [1, 2]}]));
    }
    #[test]
    fn malformed_inputs_terminate_without_panicking() {
        let alphabet: Vec<char> = "{}[]():,\"'`/\\ntf01 abc\n“”".chars().collect();
        let mut seed = 42u64;
        for _ in 0..2000 {
            let input: String = (0..80)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    alphabet[(seed as usize >> 16) % alphabet.len()]
                })
                .collect();
            let _ = repair(&input);
        }
        assert!(repair(&format!("{{'x':{}", "[".repeat(4096))).is_err());
    }
    #[test]
    fn upstream_corpus() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../../fixtures/json_repair/cases.json")).unwrap();
        let mut failures = Vec::new();
        for (i, case) in cases.iter().enumerate() {
            let got = repair(case["input"].as_str().unwrap()).unwrap();
            if got != case["expected"] {
                failures.push(serde_json::json!({"index":i,"input":case["input"],"expected":case["expected"],"got":got}));
            }
        }
        assert!(
            failures.is_empty(),
            "{} / {} upstream cases failed: {}",
            failures.len(),
            cases.len(),
            serde_json::to_string_pretty(&failures).unwrap()
        );
    }
}
