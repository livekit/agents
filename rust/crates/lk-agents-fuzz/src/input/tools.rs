use fastrand::Rng;
use lk_agents_abi::ToolSpec;
use serde_json::json;

use super::ToolArgs;

// Concrete tool inputs share their names, schemas and argument examples. Search selects and
// schedules calls; the fake host validates and executes them through production interfaces.

pub const ORDER_LOOKUP_TOOL: &str = "get_order_status";
pub const TRACK_DELIVERY_TOOL: &str = "track_delivery";
/// Concrete application capabilities, rather than random subsets of unrelated tool names.
pub const TOOL_SETS: &[&[&str]] = &[
    &[],
    &[ORDER_LOOKUP_TOOL],
    &[ORDER_LOOKUP_TOOL, TRACK_DELIVERY_TOOL],
    &[ORDER_LOOKUP_TOOL, "transfer"],
    &["exclusive_lookup"],
    &["notify"],
];

pub(crate) fn spec(name: &str) -> Option<ToolSpec> {
    let (description, schema) = match name {
        ORDER_LOOKUP_TOOL => (
            "Look up an order's status",
            json!({
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "minLength": 1},
                    "include_history": {"type": "boolean", "default": false},
                },
                "required": ["order_id"],
            }),
        ),
        TRACK_DELIVERY_TOOL => (
            "Track a delivery and report progress while waiting for the carrier",
            json!({
                "type": "object",
                "properties": {
                    "tracking_number": {"type": "string", "minLength": 1},
                    "carrier": {"type": "string", "enum": ["postal", "courier"], "default": "postal"},
                },
                "required": ["tracking_number"],
            }),
        ),
        _ => return None,
    };
    Some(ToolSpec {
        name: name.into(),
        provider_tool: None,
        description: description.into(),
        json_schema: schema,
        flags: Default::default(),
    })
}

/// A canonical valid call for simulated realtime providers that do not vary argument values.
pub(crate) fn example_arguments(name: &str) -> Option<&'static str> {
    match name {
        ORDER_LOOKUP_TOOL => Some(r#"{"order_id":"A1042"}"#),
        TRACK_DELIVERY_TOOL => Some(r#"{"tracking_number":"PKG1042"}"#),
        _ => None,
    }
}

/// Valid examples for a selected fixture; malformed calls are a separate search choice.
pub(crate) fn arguments(name: &str, rng: &mut Rng) -> Option<ToolArgs> {
    let value = match name {
        ORDER_LOOKUP_TOOL => {
            let order = ["A1042", "B2071", "C0093"][rng.usize(0..3)];
            if rng.bool() {
                json!({"order_id": order})
            } else {
                json!({"order_id": order, "include_history": rng.bool()})
            }
        }
        TRACK_DELIVERY_TOOL => {
            let tracking = ["PKG1042", "PKG2071", "PKG0093"][rng.usize(0..3)];
            if rng.bool() {
                json!({"tracking_number": tracking})
            } else {
                json!({"tracking_number": tracking, "carrier": "courier"})
            }
        }
        _ => return None,
    };
    Some(ToolArgs(value.to_string()))
}
