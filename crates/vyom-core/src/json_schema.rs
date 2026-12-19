//! Pure-Rust, zero-external-dependency stack-based JSON Schema grammar FSM.
//!
//! Provides incremental byte-level validation and a 256-bit first-byte allow-mask
//! for token-level constrained decoding without external C++ runtimes.

use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Maximum consecutive whitespace bytes allowed outside JSON strings/literals.
/// Prevents constrained generation from stalling in infinite spaces or newlines.
pub const MAX_WS_RUN: u8 = 2;

/// Maximum container nesting depth (`{...}` / `[...]`) to bound memory on 8 GB Macs.
const MAX_NESTING_DEPTH: usize = 64;

/// Maximum number of recursion steps allowed while resolving local `$ref` chains.
const MAX_REF_DEPTH: usize = 64;

type NodeId = usize;

#[derive(Debug, Clone)]
struct PropertyDef {
    /// Raw property name (unescaped) for duplicate-key detection under `additionalProperties: true`.
    name: String,
    /// Canonical JSON-encoded key bytes including surrounding quotes (e.g. `b"\"status\""`).
    json_key_bytes: Vec<u8>,
    /// Schema node governing the property's value.
    node: NodeId,
}

#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Union(Vec<NodeId>),
    /// Sorted, deduplicated canonical JSON byte representations for `enum` / `const`.
    Literals(Vec<Vec<u8>>),
    Array {
        items: Option<NodeId>,
    },
    Object {
        properties: Vec<PropertyDef>,
        required_indices: Vec<usize>,
        additional_properties: bool,
    },
}

#[derive(Debug)]
struct SchemaArena {
    nodes: Vec<SchemaNode>,
    any_node: NodeId,
}

/// Compiler turning a `serde_json::Value` schema into a [`SchemaArena`].
struct SchemaCompiler<'a> {
    root_doc: &'a Value,
    nodes: Vec<SchemaNode>,
    any_node: NodeId,
    /// Already allocated `$ref` target -> NodeId (handles recursive schemas).
    ref_nodes: HashMap<String, NodeId>,
    /// Currently resolving `$ref` pointers to detect direct non-productive cycles.
    resolving_refs: HashSet<String>,
}

impl<'a> SchemaCompiler<'a> {
    fn new(root_doc: &'a Value) -> Self {
        Self {
            root_doc,
            nodes: vec![SchemaNode::Any],
            any_node: 0,
            ref_nodes: HashMap::new(),
            resolving_refs: HashSet::new(),
        }
    }

    fn alloc(&mut self, node: SchemaNode) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    fn resolve_local_ref(&self, ref_str: &str) -> Result<&'a Value, String> {
        let pointer = if let Some(rest) = ref_str.strip_prefix("#/$defs/") {
            ("$defs", rest)
        } else if let Some(rest) = ref_str.strip_prefix("#/definitions/") {
            ("definitions", rest)
        } else {
            return Err(format!(
                "unsupported $ref '{ref_str}': only local '#/$defs/...' and '#/definitions/...' references are supported"
            ));
        };

        let container = self
            .root_doc
            .get(pointer.0)
            .ok_or_else(|| format!("unresolvable $ref '{ref_str}': missing '#/{}'", pointer.0))?;

        let mut cur = container;
        if pointer.1.is_empty() {
            return Err(format!("malformed $ref '{ref_str}': empty definition name"));
        }
        for raw_seg in pointer.1.split('/') {
            let seg = raw_seg.replace("~1", "/").replace("~0", "~");
            cur = cur
                .get(&seg)
                .ok_or_else(|| format!("unresolvable $ref '{ref_str}': missing segment '{seg}'"))?;
        }
        Ok(cur)
    }

    fn compile(
        &mut self,
        schema: &'a Value,
        path: &str,
        ref_depth: usize,
    ) -> Result<NodeId, String> {
        let obj = schema
            .as_object()
            .ok_or_else(|| format!("{path}: schema must be a JSON object"))?;

        // Local `$ref` takes precedence.
        if let Some(ref_val) = obj.get("$ref") {
            let ref_str = ref_val
                .as_str()
                .ok_or_else(|| format!("{path}: '$ref' must be a string"))?;
            if ref_depth >= MAX_REF_DEPTH {
                return Err(format!(
                    "{path}: '$ref' nesting exceeded limit ({MAX_REF_DEPTH}) at '{ref_str}'"
                ));
            }
            if let Some(&existing_id) = self.ref_nodes.get(ref_str) {
                if self.resolving_refs.contains(ref_str) {
                    // Check if the placeholder is still uninitialized (direct non-productive cycle).
                    return Err(format!(
                        "{path}: circular $ref cycle detected at '{ref_str}'"
                    ));
                }
                return Ok(existing_id);
            }
            let target = self.resolve_local_ref(ref_str)?;
            // Allocate placeholder only after confirming we are not in a direct cycle.
            let target_obj = target
                .as_object()
                .ok_or_else(|| format!("{path}: $ref target '{ref_str}' must be a JSON object"))?;
            let is_direct_ref = target_obj.contains_key("$ref");
            let placeholder = self.alloc(SchemaNode::Any);
            self.ref_nodes.insert(ref_str.to_string(), placeholder);
            if is_direct_ref {
                self.resolving_refs.insert(ref_str.to_string());
            }
            let compiled = self.compile(target, ref_str, ref_depth + 1)?;
            if is_direct_ref {
                self.resolving_refs.remove(ref_str);
            }
            self.nodes[placeholder] = self.nodes[compiled].clone();
            return Ok(placeholder);
        }

        self.compile_object(obj, path, ref_depth)
    }

    fn compile_object(
        &mut self,
        obj: &'a serde_json::Map<String, Value>,
        path: &str,
        ref_depth: usize,
    ) -> Result<NodeId, String> {
        if let Some(const_val) = obj.get("const") {
            let encoded = serde_json::to_vec(const_val)
                .map_err(|e| format!("{path}: failed to serialize 'const' value: {e}"))?;
            return Ok(self.alloc(SchemaNode::Literals(vec![encoded])));
        }

        if let Some(enum_val) = obj.get("enum") {
            let arr = enum_val
                .as_array()
                .ok_or_else(|| format!("{path}: 'enum' must be an array"))?;
            if arr.is_empty() {
                return Err(format!("{path}: 'enum' array must not be empty"));
            }
            let mut lits = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                if let Some(type_val) = obj.get("type")
                    && !value_matches_schema_type(item, type_val)
                {
                    return Err(format!(
                        "{path}: enum[{idx}] ({item}) does not match declared 'type' ({type_val})"
                    ));
                }
                let encoded = serde_json::to_vec(item)
                    .map_err(|e| format!("{path}: failed to serialize enum[{idx}]: {e}"))?;
                lits.push(encoded);
            }
            lits.sort();
            lits.dedup();
            return Ok(self.alloc(SchemaNode::Literals(lits)));
        }

        let Some(type_val) = obj.get("type") else {
            // Untyped object schema with object keywords defaults to object.
            if obj.contains_key("properties")
                || obj.contains_key("required")
                || obj.contains_key("additionalProperties")
            {
                return self.compile_object_schema(obj, path, ref_depth);
            }
            if obj.contains_key("items") {
                return self.compile_array_schema(obj, path, ref_depth);
            }
            return Ok(self.any_node);
        };

        match type_val {
            Value::String(s) => self.compile_single_type(s, obj, path, ref_depth),
            Value::Array(types) => {
                if types.is_empty() {
                    return Err(format!("{path}: 'type' array must not be empty"));
                }
                let mut names = Vec::with_capacity(types.len());
                for (i, t) in types.iter().enumerate() {
                    let s = t
                        .as_str()
                        .ok_or_else(|| format!("{path}: type[{i}] must be a string"))?;
                    validate_type_name(s, path)?;
                    if !names.contains(&s) {
                        names.push(s);
                    }
                }
                // `number` is a strict superset of `integer`; collapse to keep union first-bytes disjoint.
                if names.contains(&"number") {
                    names.retain(|&n| n != "integer");
                }
                if names.len() == 1 {
                    return self.compile_single_type(names[0], obj, path, ref_depth);
                }
                let mut branches = Vec::with_capacity(names.len());
                for name in names {
                    branches.push(self.compile_single_type(name, obj, path, ref_depth)?);
                }
                Ok(self.alloc(SchemaNode::Union(branches)))
            }
            _ => Err(format!(
                "{path}: 'type' must be a string or array of strings"
            )),
        }
    }

    fn compile_single_type(
        &mut self,
        type_name: &str,
        obj: &'a serde_json::Map<String, Value>,
        path: &str,
        ref_depth: usize,
    ) -> Result<NodeId, String> {
        validate_type_name(type_name, path)?;
        match type_name {
            "null" => Ok(self.alloc(SchemaNode::Null)),
            "boolean" => Ok(self.alloc(SchemaNode::Boolean)),
            "integer" => Ok(self.alloc(SchemaNode::Integer)),
            "number" => Ok(self.alloc(SchemaNode::Number)),
            "string" => Ok(self.alloc(SchemaNode::String)),
            "array" => self.compile_array_schema(obj, path, ref_depth),
            "object" => self.compile_object_schema(obj, path, ref_depth),
            other => Err(format!("{path}: unsupported JSON Schema type '{other}'")),
        }
    }

    fn compile_array_schema(
        &mut self,
        obj: &'a serde_json::Map<String, Value>,
        path: &str,
        ref_depth: usize,
    ) -> Result<NodeId, String> {
        let items = match obj.get("items") {
            None => None,
            Some(items_val) => {
                Some(self.compile(items_val, &format!("{path}.items"), ref_depth)?)
            }
        };
        Ok(self.alloc(SchemaNode::Array { items }))
    }

    fn compile_object_schema(
        &mut self,
        obj: &'a serde_json::Map<String, Value>,
        path: &str,
        ref_depth: usize,
    ) -> Result<NodeId, String> {
        let additional_properties = match obj.get("additionalProperties") {
            None => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err(format!(
                    "{path}: 'additionalProperties' must be a boolean in supported schema subset"
                ));
            }
        };

        let mut properties = Vec::new();
        let mut prop_index_by_name: HashMap<String, usize> = HashMap::new();
        if let Some(props_val) = obj.get("properties") {
            let props_map = props_val
                .as_object()
                .ok_or_else(|| format!("{path}: 'properties' must be an object"))?;
            let mut keys: Vec<&String> = props_map.keys().collect();
            keys.sort();
            for key in keys {
                let prop_schema = &props_map[key];
                let node =
                    self.compile(prop_schema, &format!("{path}.properties.{key}"), ref_depth)?;
                let json_key_bytes = serde_json::to_vec(key).map_err(|e| {
                    format!("{path}: failed to serialize property key '{key}': {e}")
                })?;
                let idx = properties.len();
                prop_index_by_name.insert(key.clone(), idx);
                properties.push(PropertyDef {
                    name: key.clone(),
                    json_key_bytes,
                    node,
                });
            }
        }

        let mut required_indices = Vec::new();
        let mut required_seen_set = HashSet::new();
        if let Some(req_val) = obj.get("required") {
            let req_arr = req_val
                .as_array()
                .ok_or_else(|| format!("{path}: 'required' must be an array of strings"))?;
            for (i, item) in req_arr.iter().enumerate() {
                let req_name = item
                    .as_str()
                    .ok_or_else(|| format!("{path}: required[{i}] must be a string"))?;
                if !required_seen_set.insert(req_name.to_string()) {
                    continue;
                }
                match prop_index_by_name.get(req_name) {
                    Some(&idx) => required_indices.push(idx),
                    None if !additional_properties => {
                        return Err(format!(
                            "{path}: required property '{req_name}' is not declared in 'properties' while 'additionalProperties' is false"
                        ));
                    }
                    None => {
                        // Required property permitted via additionalProperties: true.
                        // Declare an Any slot so the FSM enforces its presence before `}`.
                        let json_key_bytes = serde_json::to_vec(req_name).map_err(|e| {
                            format!("{path}: failed to serialize required key '{req_name}': {e}")
                        })?;
                        let idx = properties.len();
                        prop_index_by_name.insert(req_name.to_string(), idx);
                        properties.push(PropertyDef {
                            name: req_name.to_string(),
                            json_key_bytes,
                            node: self.any_node,
                        });
                        required_indices.push(idx);
                    }
                }
            }
        }

        Ok(self.alloc(SchemaNode::Object {
            properties,
            required_indices,
            additional_properties,
        }))
    }
}

fn validate_type_name(name: &str, path: &str) -> Result<(), String> {
    match name {
        "object" | "array" | "string" | "integer" | "number" | "boolean" | "null" => Ok(()),
        other => Err(format!("{path}: unsupported JSON Schema type '{other}'")),
    }
}

fn value_matches_schema_type(val: &Value, type_val: &Value) -> bool {
    let matches_one = |t: &str| match t {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "integer" => val.is_i64() || val.is_u64(),
        "number" => val.is_number(),
        "string" => val.is_string(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => false,
    };
    match type_val {
        Value::String(s) => matches_one(s),
        Value::Array(arr) => arr.iter().filter_map(Value::as_str).any(matches_one),
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Utf8State {
    rem: u8,
    min_cont: u8,
    max_cont: u8,
}

impl Utf8State {
    const fn ready() -> Self {
        Self {
            rem: 0,
            min_cont: 0x80,
            max_cont: 0xBF,
        }
    }

    #[inline]
    fn step(&mut self, b: u8) -> Result<(), ()> {
        if self.rem > 0 {
            if b < self.min_cont || b > self.max_cont {
                return Err(());
            }
            self.rem -= 1;
            self.min_cont = 0x80;
            self.max_cont = 0xBF;
            return Ok(());
        }
        match b {
            0x20..=0x7F => Ok(()),
            0xC2..=0xDF => {
                self.rem = 1;
                self.min_cont = 0x80;
                self.max_cont = 0xBF;
                Ok(())
            }
            0xE0 => {
                self.rem = 2;
                self.min_cont = 0xA0;
                self.max_cont = 0xBF;
                Ok(())
            }
            0xE1..=0xEC | 0xEE..=0xEF => {
                self.rem = 2;
                self.min_cont = 0x80;
                self.max_cont = 0xBF;
                Ok(())
            }
            0xED => {
                self.rem = 2;
                self.min_cont = 0x80;
                self.max_cont = 0x9F;
                Ok(())
            }
            0xF0 => {
                self.rem = 3;
                self.min_cont = 0x90;
                self.max_cont = 0xBF;
                Ok(())
            }
            0xF1..=0xF3 => {
                self.rem = 3;
                self.min_cont = 0x80;
                self.max_cont = 0xBF;
                Ok(())
            }
            0xF4 => {
                self.rem = 3;
                self.min_cont = 0x80;
                self.max_cont = 0x8F;
                Ok(())
            }
            _ => Err(()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StringScan {
    escaped: bool,
    unicode_hex_rem: u8,
    utf8: Utf8State,
}

impl StringScan {
    const fn new() -> Self {
        Self {
            escaped: false,
            unicode_hex_rem: 0,
            utf8: Utf8State::ready(),
        }
    }

    /// Returns `Ok(true)` if the closing `"` was consumed, `Ok(false)` if still inside string.
    #[inline]
    fn step(&mut self, b: u8) -> Result<bool, ()> {
        if self.utf8.rem > 0 {
            self.utf8.step(b)?;
            return Ok(false);
        }
        if self.unicode_hex_rem > 0 {
            if !b.is_ascii_hexdigit() {
                return Err(());
            }
            self.unicode_hex_rem -= 1;
            return Ok(false);
        }
        if self.escaped {
            self.escaped = false;
            match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => return Ok(false),
                b'u' => {
                    self.unicode_hex_rem = 4;
                    return Ok(false);
                }
                _ => return Err(()),
            }
        }
        match b {
            b'"' => Ok(true),
            b'\\' => {
                self.escaped = true;
                Ok(false)
            }
            other => {
                self.utf8.step(other)?;
                Ok(false)
            }
        }
    }

    fn allowed_mask(self) -> [u64; 4] {
        let mut mask = [0u64; 4];
        if self.utf8.rem > 0 {
            for b in self.utf8.min_cont..=self.utf8.max_cont {
                set_bit(&mut mask, b);
            }
            return mask;
        }
        if self.unicode_hex_rem > 0 {
            for b in b'0'..=b'9' {
                set_bit(&mut mask, b);
            }
            for b in b'a'..=b'f' {
                set_bit(&mut mask, b);
            }
            for b in b'A'..=b'F' {
                set_bit(&mut mask, b);
            }
            return mask;
        }
        if self.escaped {
            for &b in b"\"\\/bfnrtu" {
                set_bit(&mut mask, b);
            }
            return mask;
        }
        for b in 0x20u8..=0x7F {
            set_bit(&mut mask, b);
        }
        for b in 0xC2u8..=0xF4 {
            set_bit(&mut mask, b);
        }
        mask
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumState {
    #[inline]
    fn is_terminatable(self) -> bool {
        matches!(
            self,
            NumState::Zero | NumState::IntDigits | NumState::FracDigits | NumState::ExpDigits
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjState {
    AfterOpen,
    ExpectKey,
    ExpectColon { value_node: NodeId },
    AfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrState {
    AfterOpen,
    ExpectValue,
    AfterValue,
}

#[derive(Debug, Clone)]
enum ContainerFrame {
    Object {
        node: NodeId,
        seen: Vec<bool>,
        required_seen: usize,
        required_total: usize,
        state: ObjState,
    },
    Array {
        items: Option<NodeId>,
        state: ArrState,
    },
}

#[derive(Debug, Clone)]
enum Phase {
    ExpectValue(NodeId),
    InContainer,
    InString(StringScan),
    InKey {
        node: NodeId,
        key_buf: Vec<u8>,
        scan: StringScan,
    },
    InNumber {
        is_int: bool,
        state: NumState,
    },
    InKeyword {
        target: &'static [u8],
        pos: usize,
    },
    InLiteral {
        node: NodeId,
        matched: Vec<u8>,
    },
    Done,
}

#[inline]
fn set_bit(mask: &mut [u64; 4], byte: u8) {
    mask[(byte >> 6) as usize] |= 1u64 << (byte & 63);
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Deterministic stack-based JSON Schema grammar FSM.
#[derive(Debug, Clone)]
pub struct JsonSchemaConstraint {
    arena: Arc<SchemaArena>,
    stack: Vec<ContainerFrame>,
    phase: Phase,
    ws_run: u8,
}

impl JsonSchemaConstraint {
    /// Compiles a JSON Schema into a constrained-decoding FSM.
    ///
    /// Fails closed with an actionable error message on malformed or unsupported schemas.
    pub fn from_schema(schema: &Value) -> Result<Self, String> {
        let mut compiler = SchemaCompiler::new(schema);
        let root = compiler.compile(schema, "$", 0)?;
        let any_node = compiler.any_node;
        let arena = Arc::new(SchemaArena {
            nodes: compiler.nodes,
            any_node,
        });
        Ok(Self {
            arena,
            stack: Vec::new(),
            phase: Phase::ExpectValue(root),
            ws_run: 0,
        })
    }

    /// Creates a constraint accepting any valid JSON object (for `{"type": "json_object"}`).
    pub fn any_json_object() -> Self {
        let arena = Arc::new(SchemaArena {
            nodes: vec![
                SchemaNode::Any,
                SchemaNode::Object {
                    properties: Vec::new(),
                    required_indices: Vec::new(),
                    additional_properties: true,
                },
            ],
            any_node: 0,
        });
        Self {
            arena,
            stack: Vec::new(),
            phase: Phase::ExpectValue(1),
            ws_run: 0,
        }
    }

    /// Returns `true` iff the root JSON value is completely closed and EOS is valid.
    pub fn is_complete(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        match &self.phase {
            Phase::Done => true,
            Phase::InNumber { state, .. } => state.is_terminatable(),
            Phase::InLiteral { node, matched } => {
                if let SchemaNode::Literals(options) = &self.arena.nodes[*node] {
                    options.iter().any(|opt| opt == matched)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Returns a 256-bit allow-mask of valid next UTF-8 bytes from the current FSM state.
    pub fn first_byte_mask(&self) -> [u64; 4] {
        let mut mask = [0u64; 4];
        match &self.phase {
            Phase::Done => {
                if self.ws_run < MAX_WS_RUN {
                    set_ws_bits(&mut mask);
                }
            }
            Phase::ExpectValue(node_id) => {
                if self.ws_run < MAX_WS_RUN {
                    set_ws_bits(&mut mask);
                }
                let allow_nesting = self.stack.len() < MAX_NESTING_DEPTH;
                self.set_value_start_bits(*node_id, allow_nesting, &mut mask);
            }
            Phase::InContainer => {
                self.set_container_bits(&mut mask);
            }
            Phase::InString(scan) => {
                mask = scan.allowed_mask();
            }
            Phase::InKey {
                node,
                key_buf,
                scan,
            } => {
                if let SchemaNode::Object {
                    properties,
                    additional_properties,
                    ..
                } = &self.arena.nodes[*node]
                {
                    if *additional_properties {
                        mask = scan.allowed_mask();
                    } else if let Some(ContainerFrame::Object { seen, .. }) = self.stack.last() {
                        for (idx, prop) in properties.iter().enumerate() {
                            if !seen[idx]
                                && prop.json_key_bytes.len() > key_buf.len()
                                && prop.json_key_bytes.starts_with(key_buf)
                            {
                                set_bit(&mut mask, prop.json_key_bytes[key_buf.len()]);
                            }
                        }
                    }
                }
            }
            Phase::InNumber { is_int, state } => match state {
                NumState::AfterMinus => {
                    for b in b'0'..=b'9' {
                        set_bit(&mut mask, b);
                    }
                }
                NumState::Zero => {
                    if !is_int {
                        set_bit(&mut mask, b'.');
                        set_bit(&mut mask, b'e');
                        set_bit(&mut mask, b'E');
                    }
                    self.set_terminator_bits(&mut mask);
                }
                NumState::IntDigits => {
                    for b in b'0'..=b'9' {
                        set_bit(&mut mask, b);
                    }
                    if !is_int {
                        set_bit(&mut mask, b'.');
                        set_bit(&mut mask, b'e');
                        set_bit(&mut mask, b'E');
                    }
                    self.set_terminator_bits(&mut mask);
                }
                NumState::AfterDot | NumState::AfterExpSign => {
                    for b in b'0'..=b'9' {
                        set_bit(&mut mask, b);
                    }
                }
                NumState::FracDigits => {
                    for b in b'0'..=b'9' {
                        set_bit(&mut mask, b);
                    }
                    set_bit(&mut mask, b'e');
                    set_bit(&mut mask, b'E');
                    self.set_terminator_bits(&mut mask);
                }
                NumState::AfterExp => {
                    set_bit(&mut mask, b'+');
                    set_bit(&mut mask, b'-');
                    for b in b'0'..=b'9' {
                        set_bit(&mut mask, b);
                    }
                }
                NumState::ExpDigits => {
                    for b in b'0'..=b'9' {
                        set_bit(&mut mask, b);
                    }
                    self.set_terminator_bits(&mut mask);
                }
            },
            Phase::InKeyword { target, pos } => {
                if *pos < target.len() {
                    set_bit(&mut mask, target[*pos]);
                }
            }
            Phase::InLiteral { node, matched } => {
                if let SchemaNode::Literals(options) = &self.arena.nodes[*node] {
                    let mut exact_match = false;
                    for opt in options {
                        if opt == matched {
                            exact_match = true;
                        } else if opt.len() > matched.len() && opt.starts_with(matched) {
                            set_bit(&mut mask, opt[matched.len()]);
                        }
                    }
                    if exact_match {
                        self.set_terminator_bits(&mut mask);
                    }
                }
            }
        }
        mask
    }

    /// Checks whether feeding `token_bytes` byte-by-byte stays on a valid prefix of the schema.
    pub fn allows_token_bytes(&self, token_bytes: &[u8]) -> bool {
        if token_bytes.is_empty() {
            return false;
        }
        let mask = self.first_byte_mask();
        let b0 = token_bytes[0];
        if (mask[(b0 >> 6) as usize] & (1u64 << (b0 & 63))) == 0 {
            return false;
        }
        if token_bytes.len() == 1 {
            return true;
        }
        let mut next = self.clone();
        for &b in token_bytes {
            if next.step_byte(b).is_err() {
                return false;
            }
        }
        true
    }

    /// Advances the FSM state in place. On error, `self` is left unchanged.
    pub fn advance(&mut self, token_bytes: &[u8]) -> Result<(), String> {
        if token_bytes.is_empty() {
            return Err("cannot advance JSON schema FSM with empty token bytes".to_string());
        }
        let mut next = self.clone();
        for (i, &b) in token_bytes.iter().enumerate() {
            next.step_byte(b).map_err(|reason| {
                format!(
                    "JSON schema FSM rejected byte 0x{b:02x} at offset {i} in token {:?}: {reason}",
                    String::from_utf8_lossy(token_bytes)
                )
            })?;
        }
        *self = next;
        Ok(())
    }

    fn set_value_start_bits(&self, node_id: NodeId, allow_nesting: bool, mask: &mut [u64; 4]) {
        match &self.arena.nodes[node_id] {
            SchemaNode::Any => {
                set_bit(mask, b'"');
                set_bit(mask, b't');
                set_bit(mask, b'f');
                set_bit(mask, b'n');
                set_bit(mask, b'-');
                for b in b'0'..=b'9' {
                    set_bit(mask, b);
                }
                if allow_nesting {
                    set_bit(mask, b'{');
                    set_bit(mask, b'[');
                }
            }
            SchemaNode::Null => set_bit(mask, b'n'),
            SchemaNode::Boolean => {
                set_bit(mask, b't');
                set_bit(mask, b'f');
            }
            SchemaNode::Integer | SchemaNode::Number => {
                set_bit(mask, b'-');
                for b in b'0'..=b'9' {
                    set_bit(mask, b);
                }
            }
            SchemaNode::String => set_bit(mask, b'"'),
            SchemaNode::Array { .. } => {
                if allow_nesting {
                    set_bit(mask, b'[');
                }
            }
            SchemaNode::Object { .. } => {
                if allow_nesting {
                    set_bit(mask, b'{');
                }
            }
            SchemaNode::Union(branches) => {
                for &b in branches {
                    self.set_value_start_bits(b, allow_nesting, mask);
                }
            }
            SchemaNode::Literals(options) => {
                for opt in options {
                    if let Some(&first) = opt.first() {
                        set_bit(mask, first);
                    }
                }
            }
        }
    }

    fn set_container_bits(&self, mask: &mut [u64; 4]) {
        let Some(top) = self.stack.last() else {
            if self.ws_run < MAX_WS_RUN {
                set_ws_bits(mask);
            }
            return;
        };
        if self.ws_run < MAX_WS_RUN {
            set_ws_bits(mask);
        }
        match top {
            ContainerFrame::Object {
                node,
                seen,
                required_seen,
                required_total,
                state,
            } => {
                let (properties, additional_properties) = match &self.arena.nodes[*node] {
                    SchemaNode::Object {
                        properties,
                        additional_properties,
                        ..
                    } => (properties.as_slice(), *additional_properties),
                    _ => return,
                };
                let has_more_keys = additional_properties || seen.iter().any(|&s| !s);
                let _ = properties;
                match state {
                    ObjState::AfterOpen => {
                        if has_more_keys {
                            set_bit(mask, b'"');
                        }
                        if *required_seen == *required_total {
                            set_bit(mask, b'}');
                        }
                    }
                    ObjState::ExpectKey => {
                        if has_more_keys {
                            set_bit(mask, b'"');
                        }
                    }
                    ObjState::ExpectColon { .. } => {
                        set_bit(mask, b':');
                    }
                    ObjState::AfterValue => {
                        if has_more_keys {
                            set_bit(mask, b',');
                        }
                        if *required_seen == *required_total {
                            set_bit(mask, b'}');
                        }
                    }
                }
            }
            ContainerFrame::Array { items, state } => match state {
                ArrState::AfterOpen => {
                    let node_id = items.unwrap_or(self.arena.any_node);
                    let allow_nesting = self.stack.len() < MAX_NESTING_DEPTH;
                    self.set_value_start_bits(node_id, allow_nesting, mask);
                    set_bit(mask, b']');
                }
                ArrState::ExpectValue => {
                    let node_id = items.unwrap_or(self.arena.any_node);
                    let allow_nesting = self.stack.len() < MAX_NESTING_DEPTH;
                    self.set_value_start_bits(node_id, allow_nesting, mask);
                }
                ArrState::AfterValue => {
                    set_bit(mask, b',');
                    set_bit(mask, b']');
                }
            },
        }
    }

    fn set_terminator_bits(&self, mask: &mut [u64; 4]) {
        if self.ws_run < MAX_WS_RUN {
            set_ws_bits(mask);
        }
        if let Some(top) = self.stack.last() {
            match top {
                ContainerFrame::Object {
                    node,
                    seen,
                    required_seen,
                    required_total,
                    state: ObjState::AfterValue,
                } => {
                    let additional_properties = match &self.arena.nodes[*node] {
                        SchemaNode::Object {
                            additional_properties,
                            ..
                        } => *additional_properties,
                        _ => false,
                    };
                    let has_more_keys = additional_properties || seen.iter().any(|&s| !s);
                    if has_more_keys {
                        set_bit(mask, b',');
                    }
                    if *required_seen == *required_total {
                        set_bit(mask, b'}');
                    }
                }
                ContainerFrame::Array {
                    state: ArrState::AfterValue,
                    ..
                } => {
                    set_bit(mask, b',');
                    set_bit(mask, b']');
                }
                _ => {}
            }
        }
    }

    fn finish_value(&mut self) {
        self.ws_run = 0;
        if self.stack.is_empty() {
            self.phase = Phase::Done;
        } else {
            self.phase = Phase::InContainer;
        }
    }

    fn consume_ws(&mut self, b: u8) -> Result<(), &'static str> {
        if !is_json_ws(b) {
            return Err("expected whitespace");
        }
        if self.ws_run >= MAX_WS_RUN {
            return Err("whitespace run cap exceeded");
        }
        self.ws_run += 1;
        Ok(())
    }

    fn step_byte(&mut self, b: u8) -> Result<(), &'static str> {
        match self.phase.clone() {
            Phase::Done => {
                if is_json_ws(b) {
                    self.consume_ws(b)
                } else {
                    Err("unexpected trailing byte after completed JSON root value")
                }
            }
            Phase::ExpectValue(node_id) => {
                if is_json_ws(b) {
                    return self.consume_ws(b);
                }
                self.ws_run = 0;
                self.start_value(node_id, b)
            }
            Phase::InContainer => self.step_container(b),
            Phase::InString(mut scan) => match scan.step(b) {
                Ok(true) => {
                    self.finish_value();
                    Ok(())
                }
                Ok(false) => {
                    self.phase = Phase::InString(scan);
                    Ok(())
                }
                Err(()) => Err("invalid byte inside JSON string"),
            },
            Phase::InKey {
                node,
                mut key_buf,
                mut scan,
            } => self.step_key(node, &mut key_buf, &mut scan, b),
            Phase::InNumber { is_int, state } => self.step_number(is_int, state, b),
            Phase::InKeyword { target, pos } => {
                if pos < target.len() && b == target[pos] {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.phase = Phase::InKeyword {
                            target,
                            pos: pos + 1,
                        };
                    }
                    Ok(())
                } else {
                    Err("invalid byte in JSON keyword literal")
                }
            }
            Phase::InLiteral { node, mut matched } => {
                let options = match &self.arena.nodes[node] {
                    SchemaNode::Literals(opts) => opts,
                    _ => return Err("internal error: invalid literal node"),
                };
                let mut exact_before = false;
                let mut has_ext = false;
                let mut exact_after = false;
                let mut has_longer_after = false;

                for opt in options {
                    if opt == &matched {
                        exact_before = true;
                    } else if opt.len() > matched.len()
                        && opt.starts_with(&matched)
                        && opt[matched.len()] == b
                    {
                        has_ext = true;
                        if opt.len() == matched.len() + 1 {
                            exact_after = true;
                        } else {
                            has_longer_after = true;
                        }
                    }
                }

                if has_ext {
                    matched.push(b);
                    if exact_after && !has_longer_after {
                        self.finish_value();
                    } else {
                        self.phase = Phase::InLiteral { node, matched };
                    }
                    Ok(())
                } else if exact_before {
                    self.finish_value();
                    if self.stack.is_empty() {
                        if is_json_ws(b) {
                            self.consume_ws(b)
                        } else {
                            Err("unexpected trailing byte after completed JSON root literal")
                        }
                    } else {
                        self.step_container(b)
                    }
                } else {
                    Err("byte does not match any enum/const literal prefix")
                }
            }
        }
    }

    fn start_value(&mut self, node_id: NodeId, b: u8) -> Result<(), &'static str> {
        match &self.arena.nodes[node_id] {
            SchemaNode::Any => match b {
                b'{' => self.open_object(node_id),
                b'[' => self.open_array(None),
                b'"' => {
                    self.phase = Phase::InString(StringScan::new());
                    Ok(())
                }
                b't' => {
                    self.phase = Phase::InKeyword {
                        target: b"true",
                        pos: 1,
                    };
                    Ok(())
                }
                b'f' => {
                    self.phase = Phase::InKeyword {
                        target: b"false",
                        pos: 1,
                    };
                    Ok(())
                }
                b'n' => {
                    self.phase = Phase::InKeyword {
                        target: b"null",
                        pos: 1,
                    };
                    Ok(())
                }
                b'-' => {
                    self.phase = Phase::InNumber {
                        is_int: false,
                        state: NumState::AfterMinus,
                    };
                    Ok(())
                }
                b'0' => {
                    self.phase = Phase::InNumber {
                        is_int: false,
                        state: NumState::Zero,
                    };
                    Ok(())
                }
                b'1'..=b'9' => {
                    self.phase = Phase::InNumber {
                        is_int: false,
                        state: NumState::IntDigits,
                    };
                    Ok(())
                }
                _ => Err("invalid start byte for JSON value"),
            },
            SchemaNode::Null => {
                if b == b'n' {
                    self.phase = Phase::InKeyword {
                        target: b"null",
                        pos: 1,
                    };
                    Ok(())
                } else {
                    Err("expected 'null'")
                }
            }
            SchemaNode::Boolean => match b {
                b't' => {
                    self.phase = Phase::InKeyword {
                        target: b"true",
                        pos: 1,
                    };
                    Ok(())
                }
                b'f' => {
                    self.phase = Phase::InKeyword {
                        target: b"false",
                        pos: 1,
                    };
                    Ok(())
                }
                _ => Err("expected boolean ('true' or 'false')"),
            },
            SchemaNode::Integer => self.start_number(true, b),
            SchemaNode::Number => self.start_number(false, b),
            SchemaNode::String => {
                if b == b'"' {
                    self.phase = Phase::InString(StringScan::new());
                    Ok(())
                } else {
                    Err("expected '\"' to start JSON string")
                }
            }
            SchemaNode::Array { items } => {
                if b == b'[' {
                    let items = *items;
                    self.open_array(items)
                } else {
                    Err("expected '[' to start JSON array")
                }
            }
            SchemaNode::Object { .. } => {
                if b == b'{' {
                    self.open_object(node_id)
                } else {
                    Err("expected '{' to start JSON object")
                }
            }
            SchemaNode::Union(branches) => {
                let branches = branches.clone();
                for branch_id in branches {
                    let mut mask = [0u64; 4];
                    let allow_nesting = self.stack.len() < MAX_NESTING_DEPTH;
                    self.set_value_start_bits(branch_id, allow_nesting, &mut mask);
                    if (mask[(b >> 6) as usize] & (1u64 << (b & 63))) != 0 {
                        return self.start_value(branch_id, b);
                    }
                }
                Err("byte does not match any type in union")
            }
            SchemaNode::Literals(options) => {
                let mut has_match = false;
                let mut exact = false;
                let mut has_longer = false;
                for opt in options {
                    if opt.first() == Some(&b) {
                        has_match = true;
                        if opt.len() == 1 {
                            exact = true;
                        } else {
                            has_longer = true;
                        }
                    }
                }
                if !has_match {
                    return Err("byte does not match any enum/const literal");
                }
                if exact && !has_longer {
                    self.finish_value();
                } else {
                    self.phase = Phase::InLiteral {
                        node: node_id,
                        matched: vec![b],
                    };
                }
                Ok(())
            }
        }
    }

    fn start_number(&mut self, is_int: bool, b: u8) -> Result<(), &'static str> {
        let state = match b {
            b'-' => NumState::AfterMinus,
            b'0' => NumState::Zero,
            b'1'..=b'9' => NumState::IntDigits,
            _ => return Err("expected JSON number start byte"),
        };
        self.phase = Phase::InNumber { is_int, state };
        Ok(())
    }

    fn open_object(&mut self, node_id: NodeId) -> Result<(), &'static str> {
        if self.stack.len() >= MAX_NESTING_DEPTH {
            return Err("maximum JSON nesting depth exceeded");
        }
        let (num_props, required_total) = match &self.arena.nodes[node_id] {
            SchemaNode::Object {
                properties,
                required_indices,
                ..
            } => (properties.len(), required_indices.len()),
            SchemaNode::Any => (0, 0),
            _ => return Err("internal error: expected object schema node"),
        };
        self.stack.push(ContainerFrame::Object {
            node: node_id,
            seen: vec![false; num_props],
            required_seen: 0,
            required_total,
            state: ObjState::AfterOpen,
        });
        self.phase = Phase::InContainer;
        Ok(())
    }

    fn open_array(&mut self, items: Option<NodeId>) -> Result<(), &'static str> {
        if self.stack.len() >= MAX_NESTING_DEPTH {
            return Err("maximum JSON nesting depth exceeded");
        }
        self.stack.push(ContainerFrame::Array {
            items,
            state: ArrState::AfterOpen,
        });
        self.phase = Phase::InContainer;
        Ok(())
    }

    fn step_container(&mut self, b: u8) -> Result<(), &'static str> {
        if is_json_ws(b) {
            return self.consume_ws(b);
        }
        let Some(top) = self.stack.last_mut() else {
            return Err("unexpected byte outside JSON container");
        };
        match top {
            ContainerFrame::Object {
                node,
                seen,
                required_seen,
                required_total,
                state,
            } => {
                let node_id = *node;
                let additional_properties = match &self.arena.nodes[node_id] {
                    SchemaNode::Object {
                        additional_properties,
                        ..
                    } => *additional_properties,
                    SchemaNode::Any => true,
                    _ => false,
                };
                let has_more_keys = additional_properties || seen.iter().any(|&s| !s);
                let all_req_seen = *required_seen == *required_total;

                match *state {
                    ObjState::AfterOpen => match b {
                        b'"' if has_more_keys => {
                            self.ws_run = 0;
                            self.phase = Phase::InKey {
                                node: node_id,
                                key_buf: vec![b'"'],
                                scan: StringScan::new(),
                            };
                            Ok(())
                        }
                        b'}' if all_req_seen => {
                            self.stack.pop();
                            self.finish_value();
                            Ok(())
                        }
                        _ => {
                            Err("invalid byte after '{' (missing required key or unexpected token)")
                        }
                    },
                    ObjState::ExpectKey => match b {
                        b'"' if has_more_keys => {
                            self.ws_run = 0;
                            self.phase = Phase::InKey {
                                node: node_id,
                                key_buf: vec![b'"'],
                                scan: StringScan::new(),
                            };
                            Ok(())
                        }
                        _ => Err("expected '\"' to start object property key"),
                    },
                    ObjState::ExpectColon { value_node } => {
                        if b == b':' {
                            self.ws_run = 0;
                            *state = ObjState::AfterValue;
                            self.phase = Phase::ExpectValue(value_node);
                            Ok(())
                        } else {
                            Err("expected ':' after object property key")
                        }
                    }
                    ObjState::AfterValue => match b {
                        b',' if has_more_keys => {
                            self.ws_run = 0;
                            *state = ObjState::ExpectKey;
                            Ok(())
                        }
                        b'}' if all_req_seen => {
                            self.stack.pop();
                            self.finish_value();
                            Ok(())
                        }
                        _ => Err("expected ',' or '}' after object property value"),
                    },
                }
            }
            ContainerFrame::Array { items, state } => {
                let item_node = items.unwrap_or(self.arena.any_node);
                match *state {
                    ArrState::AfterOpen => {
                        if b == b']' {
                            self.stack.pop();
                            self.finish_value();
                            Ok(())
                        } else {
                            self.ws_run = 0;
                            *state = ArrState::AfterValue;
                            self.start_value(item_node, b)
                        }
                    }
                    ArrState::ExpectValue => {
                        self.ws_run = 0;
                        *state = ArrState::AfterValue;
                        self.start_value(item_node, b)
                    }
                    ArrState::AfterValue => match b {
                        b',' => {
                            self.ws_run = 0;
                            *state = ArrState::ExpectValue;
                            Ok(())
                        }
                        b']' => {
                            self.stack.pop();
                            self.finish_value();
                            Ok(())
                        }
                        _ => Err("expected ',' or ']' after array element"),
                    },
                }
            }
        }
    }

    fn step_key(
        &mut self,
        node: NodeId,
        key_buf: &mut Vec<u8>,
        scan: &mut StringScan,
        b: u8,
    ) -> Result<(), &'static str> {
        let (properties, required_indices, additional_properties) = match &self.arena.nodes[node] {
            SchemaNode::Object {
                properties,
                required_indices,
                additional_properties,
            } => (
                properties.as_slice(),
                required_indices.as_slice(),
                *additional_properties,
            ),
            SchemaNode::Any => (&[][..], &[][..], true),
            _ => return Err("internal error: expected object schema node"),
        };

        if !additional_properties {
            let Some(ContainerFrame::Object { seen, .. }) = self.stack.last() else {
                return Err("internal error: missing object frame");
            };
            let matches_prefix = properties.iter().enumerate().any(|(idx, prop)| {
                !seen[idx]
                    && prop.json_key_bytes.len() > key_buf.len()
                    && prop.json_key_bytes.starts_with(key_buf)
                    && prop.json_key_bytes[key_buf.len()] == b
            });
            if !matches_prefix {
                return Err("property name is disallowed or duplicated");
            }
            key_buf.push(b);
            let exact_match = properties
                .iter()
                .enumerate()
                .find(|(idx, prop)| !seen[*idx] && prop.json_key_bytes == *key_buf)
                .map(|(idx, prop)| (idx, prop.node));

            if let Some((prop_idx, value_node)) = exact_match {
                let is_req = required_indices.contains(&prop_idx);
                if let Some(ContainerFrame::Object {
                    seen,
                    required_seen,
                    state,
                    ..
                }) = self.stack.last_mut()
                {
                    seen[prop_idx] = true;
                    if is_req {
                        *required_seen += 1;
                    }
                    *state = ObjState::ExpectColon { value_node };
                }
                self.phase = Phase::InContainer;
            } else {
                self.phase = Phase::InKey {
                    node,
                    key_buf: std::mem::take(key_buf),
                    scan: *scan,
                };
            }
            return Ok(());
        }

        // `additionalProperties: true`: accept any valid JSON string key,
        // but still reject duplicates of listed properties.
        match scan.step(b) {
            Ok(true) => {
                key_buf.push(b);
                let matched_idx = if key_buf.contains(&b'\\') {
                    serde_json::from_slice::<String>(key_buf)
                        .ok()
                        .and_then(|decoded| properties.iter().position(|p| p.name == decoded))
                } else {
                    properties.iter().position(|p| p.json_key_bytes == *key_buf)
                };
                let value_node = if let Some(prop_idx) = matched_idx {
                    let is_req = required_indices.contains(&prop_idx);
                    let node_for_prop = properties[prop_idx].node;
                    if let Some(ContainerFrame::Object {
                        seen,
                        required_seen,
                        state,
                        ..
                    }) = self.stack.last_mut()
                    {
                        if seen[prop_idx] {
                            return Err("duplicate listed property key");
                        }
                        seen[prop_idx] = true;
                        if is_req {
                            *required_seen += 1;
                        }
                        *state = ObjState::ExpectColon {
                            value_node: node_for_prop,
                        };
                    }
                    node_for_prop
                } else {
                    let any = self.arena.any_node;
                    if let Some(ContainerFrame::Object { state, .. }) = self.stack.last_mut() {
                        *state = ObjState::ExpectColon { value_node: any };
                    }
                    any
                };
                let _ = value_node;
                self.phase = Phase::InContainer;
                Ok(())
            }
            Ok(false) => {
                key_buf.push(b);
                self.phase = Phase::InKey {
                    node,
                    key_buf: std::mem::take(key_buf),
                    scan: *scan,
                };
                Ok(())
            }
            Err(()) => Err("invalid byte inside object property key"),
        }
    }

    fn step_number(&mut self, is_int: bool, state: NumState, b: u8) -> Result<(), &'static str> {
        let next_state = match state {
            NumState::AfterMinus => match b {
                b'0' => Some(NumState::Zero),
                b'1'..=b'9' => Some(NumState::IntDigits),
                _ => return Err("expected digit after '-'"),
            },
            NumState::Zero => match b {
                b'.' if !is_int => Some(NumState::AfterDot),
                b'e' | b'E' if !is_int => Some(NumState::AfterExp),
                _ => None,
            },
            NumState::IntDigits => match b {
                b'0'..=b'9' => Some(NumState::IntDigits),
                b'.' if !is_int => Some(NumState::AfterDot),
                b'e' | b'E' if !is_int => Some(NumState::AfterExp),
                _ => None,
            },
            NumState::AfterDot => match b {
                b'0'..=b'9' => Some(NumState::FracDigits),
                _ => return Err("expected digit after '.'"),
            },
            NumState::FracDigits => match b {
                b'0'..=b'9' => Some(NumState::FracDigits),
                b'e' | b'E' => Some(NumState::AfterExp),
                _ => None,
            },
            NumState::AfterExp => match b {
                b'+' | b'-' => Some(NumState::AfterExpSign),
                b'0'..=b'9' => Some(NumState::ExpDigits),
                _ => return Err("expected sign or digit after exponent marker"),
            },
            NumState::AfterExpSign => match b {
                b'0'..=b'9' => Some(NumState::ExpDigits),
                _ => return Err("expected digit after exponent sign"),
            },
            NumState::ExpDigits => match b {
                b'0'..=b'9' => Some(NumState::ExpDigits),
                _ => None,
            },
        };

        if let Some(ns) = next_state {
            self.phase = Phase::InNumber { is_int, state: ns };
            return Ok(());
        }

        // Terminator byte: finish the number and process delimiter.
        self.finish_value();
        if self.stack.is_empty() {
            if is_json_ws(b) {
                self.consume_ws(b)
            } else {
                Err("unexpected trailing byte after completed JSON root number")
            }
        } else {
            self.step_container(b)
        }
    }
}

#[inline]
fn set_ws_bits(mask: &mut [u64; 4]) {
    set_bit(mask, b' ');
    set_bit(mask, b'\t');
    set_bit(mask, b'\n');
    set_bit(mask, b'\r');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assert_mask_matches_allows(fsm: &JsonSchemaConstraint, label: &str) {
        let mask = fsm.first_byte_mask();
        for b in 0u8..=255 {
            let in_mask = (mask[(b >> 6) as usize] & (1u64 << (b & 63))) != 0;
            let allowed = fsm.allows_token_bytes(&[b]);
            assert_eq!(
                in_mask, allowed,
                "first_byte_mask vs allows_token_bytes mismatch at {label} byte 0x{b:02x}"
            );
        }
    }

    fn feed_and_check_mask(fsm: &mut JsonSchemaConstraint, s: &str) {
        assert_mask_matches_allows(fsm, "start");
        for (i, &b) in s.as_bytes().iter().enumerate() {
            assert!(
                fsm.allows_token_bytes(&[b]),
                "expected byte '{}' (0x{b:02x}) to be allowed at offset {i} in {s:?}",
                b as char
            );
            fsm.advance(&[b]).unwrap();
            assert_mask_matches_allows(fsm, &format!("after {i} ({:?})", &s[..=i]));
        }
    }

    #[test]
    fn test_strict_object_nested_array_enum_bool_and_additional_false() {
        let schema = json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["ok", "err"] },
                "count": { "type": "integer" },
                "tags": { "type": "array", "items": { "type": "string" } },
                "scores": { "type": "array", "items": { "type": "integer" } },
                "meta": {
                    "type": "object",
                    "properties": { "valid": { "type": "boolean" } },
                    "required": ["valid"],
                    "additionalProperties": false
                }
            },
            "required": ["status", "count", "tags", "scores", "meta"],
            "additionalProperties": false
        });

        let mut fsm = JsonSchemaConstraint::from_schema(&schema).unwrap();
        assert!(!fsm.is_complete());
        let sample = r#"{"status": "ok", "count": -42, "tags": ["a", "b"], "scores": [1, 20], "meta": {"valid": true}}"#;
        feed_and_check_mask(&mut fsm, sample);
        assert!(fsm.is_complete());
        assert!(!fsm.allows_token_bytes(b"x"));
        assert!(fsm.allows_token_bytes(b"\n"));

        // Missing required field must not allow `}`.
        let mut fsm2 = JsonSchemaConstraint::from_schema(&schema).unwrap();
        fsm2.advance(br#"{"status":"ok""#).unwrap();
        assert!(!fsm2.allows_token_bytes(b"}"));
        assert!(fsm2.allows_token_bytes(b","));

        // Duplicate key rejected.
        let mut fsm3 = JsonSchemaConstraint::from_schema(&schema).unwrap();
        fsm3.advance(br#"{"status":"ok","#).unwrap();
        assert!(!fsm3.allows_token_bytes(br#""status""#));
        assert!(!fsm3.allows_token_bytes(br#""extra""#));
        assert!(fsm3.allows_token_bytes(br#""count""#));

        // Enum rejects invalid string prefix.
        let mut fsm4 = JsonSchemaConstraint::from_schema(&schema).unwrap();
        fsm4.advance(br#"{"status":""#).unwrap();
        assert!(fsm4.allows_token_bytes(b"o"));
        assert!(fsm4.allows_token_bytes(b"e"));
        assert!(!fsm4.allows_token_bytes(b"z"));

        // Integer rejects decimal point and exponent.
        let mut fsm5 = JsonSchemaConstraint::from_schema(&schema).unwrap();
        fsm5.advance(br#"{"count":12"#).unwrap();
        assert!(!fsm5.allows_token_bytes(b"."));
        assert!(!fsm5.allows_token_bytes(b"e"));
        assert!(fsm5.allows_token_bytes(b","));

        // Array of integers rejects strings.
        let mut fsm6 = JsonSchemaConstraint::from_schema(&schema).unwrap();
        fsm6.advance(br#"{"scores":["#).unwrap();
        assert!(!fsm6.allows_token_bytes(b"\""));
        assert!(fsm6.allows_token_bytes(b"0"));
        assert!(fsm6.allows_token_bytes(b"]"));

        // Trailing comma blocked once all properties emitted with additionalProperties: false.
        let mut fsm7 = JsonSchemaConstraint::from_schema(&schema).unwrap();
        fsm7.advance(br#"{"status":"err","count":0,"tags":[],"scores":[],"meta":{"valid":false}"#)
            .unwrap();
        assert!(!fsm7.allows_token_bytes(b","));
        assert!(fsm7.allows_token_bytes(b"}"));
    }

    #[test]
    fn test_const_null_number_and_union() {
        let const_schema = json!({ "const": "fixed" });
        let mut fsm = JsonSchemaConstraint::from_schema(&const_schema).unwrap();
        feed_and_check_mask(&mut fsm, "\"fixed\"");
        assert!(fsm.is_complete());

        let overlap_enum = json!({ "enum": [1, 10, 1.5] });
        let mut efsm = JsonSchemaConstraint::from_schema(&overlap_enum).unwrap();
        efsm.advance(b"1").unwrap();
        assert!(efsm.is_complete());
        assert!(efsm.allows_token_bytes(b"0"));
        assert!(efsm.allows_token_bytes(b"."));
        assert_mask_matches_allows(&efsm, "enum-overlap-1");
        efsm.advance(b"0").unwrap();
        assert!(efsm.is_complete());
        assert!(!efsm.allows_token_bytes(b"0"));

        let null_schema = json!({ "type": "null" });
        let mut nfsm = JsonSchemaConstraint::from_schema(&null_schema).unwrap();
        feed_and_check_mask(&mut nfsm, "null");
        assert!(nfsm.is_complete());

        let union_schema = json!({ "type": ["string", "null"] });
        let mut ufsm1 = JsonSchemaConstraint::from_schema(&union_schema).unwrap();
        feed_and_check_mask(&mut ufsm1, "null");
        assert!(ufsm1.is_complete());
        let mut ufsm2 = JsonSchemaConstraint::from_schema(&union_schema).unwrap();
        feed_and_check_mask(&mut ufsm2, "\"hi\\n\\u0041\"");
        assert!(ufsm2.is_complete());

        let num_schema = json!({ "type": "number" });
        let mut num_fsm = JsonSchemaConstraint::from_schema(&num_schema).unwrap();
        feed_and_check_mask(&mut num_fsm, "-0.25e+3");
        assert!(num_fsm.is_complete());
        assert!(!num_fsm.allows_token_bytes(b"."));
        assert!(!num_fsm.allows_token_bytes(b"x"));
        let mut bad_zero = JsonSchemaConstraint::from_schema(&num_schema).unwrap();
        bad_zero.advance(b"0").unwrap();
        assert!(!bad_zero.allows_token_bytes(b"1"));
    }

    #[test]
    fn test_defs_ref_and_recursive_ref() {
        let schema = json!({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "val": { "type": "integer" },
                        "next": { "$ref": "#/$defs/MaybeNode" }
                    },
                    "required": ["val", "next"],
                    "additionalProperties": false
                },
                "MaybeNode": {
                    "type": "object",
                    "properties": {
                        "empty": { "type": "boolean" }
                    },
                    "required": ["empty"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Node"
        });
        let mut fsm = JsonSchemaConstraint::from_schema(&schema).unwrap();
        feed_and_check_mask(&mut fsm, r#"{"val":7,"next":{"empty":true}}"#);
        assert!(fsm.is_complete());

        let legacy_defs = json!({
            "definitions": {
                "Tag": { "type": "string", "enum": ["alpha", "beta"] }
            },
            "type": "array",
            "items": { "$ref": "#/definitions/Tag" }
        });
        let mut lfsm = JsonSchemaConstraint::from_schema(&legacy_defs).unwrap();
        feed_and_check_mask(&mut lfsm, r#"["alpha","beta"]"#);
        assert!(lfsm.is_complete());
    }

    #[test]
    fn test_additional_properties_true_rejects_listed_duplicate() {
        let schema = json!({
            "type": "object",
            "properties": {
                "id": { "type": "integer" }
            },
            "required": ["id"],
            "additionalProperties": true
        });
        let mut fsm = JsonSchemaConstraint::from_schema(&schema).unwrap();
        feed_and_check_mask(&mut fsm, r#"{"id":1,"extra":"ok","#);
        assert!(!fsm.allows_token_bytes(br#""id""#));
        assert!(!fsm.allows_token_bytes(br#""\u0069d""#));
        assert!(fsm.allows_token_bytes(br#""other""#));
        fsm.advance(br#""other":null}"#).unwrap();
        assert!(fsm.is_complete());
    }

    #[test]
    fn test_whitespace_cap_and_any_json_object() {
        let mut fsm = JsonSchemaConstraint::any_json_object();
        assert!(!fsm.allows_token_bytes(b"["));
        assert!(!fsm.allows_token_bytes(b"\"a\""));
        fsm.advance(b"{").unwrap();
        assert!(fsm.allows_token_bytes(b" "));
        fsm.advance(b" ").unwrap();
        assert!(fsm.allows_token_bytes(b" "));
        fsm.advance(b" ").unwrap();
        assert!(!fsm.allows_token_bytes(b" "));
        assert!(!fsm.allows_token_bytes(b"\n"));
        assert_mask_matches_allows(&fsm, "ws-capped");
        fsm.advance(b"}").unwrap();
        assert!(fsm.is_complete());
    }

    #[test]
    fn test_advance_is_atomic_on_error() {
        let schema = json!({ "type": "boolean" });
        let mut fsm = JsonSchemaConstraint::from_schema(&schema).unwrap();
        assert!(fsm.advance(b"trX").is_err());
        assert!(fsm.allows_token_bytes(b"true"));
        fsm.advance(b"true").unwrap();
        assert!(fsm.is_complete());
    }

    #[test]
    fn test_malformed_schemas_fail_closed() {
        let bad_cases = vec![
            json!("not-an-object"),
            json!({ "type": "invalid_type" }),
            json!({ "type": [] }),
            json!({ "type": [123] }),
            json!({ "enum": [] }),
            json!({ "type": "string", "enum": [1, 2] }),
            json!({ "$ref": "https://example.com/schema.json" }),
            json!({ "$ref": "#/$defs/Missing" }),
            json!({
                "$defs": {
                    "A": { "$ref": "#/$defs/B" },
                    "B": { "$ref": "#/$defs/A" }
                },
                "$ref": "#/$defs/A"
            }),
            json!({
                "type": "object",
                "properties": { "a": { "type": "string" } },
                "required": ["missing"],
                "additionalProperties": false
            }),
            json!({
                "type": "object",
                "additionalProperties": { "type": "string" }
            }),
        ];

        for (idx, bad) in bad_cases.iter().enumerate() {
            let res = JsonSchemaConstraint::from_schema(bad);
            assert!(res.is_err(), "case {idx} should fail closed: {bad}");
        }
    }
}
