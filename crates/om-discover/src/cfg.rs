//! Strict reading of a checkpoint configuration.
//!
//! Provenance: rebuilt from the `Cfg` helpers of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6). The
//! lookup order is the source's: the text configuration first, then the root.
//!
//! The source's helpers answered "absent" for a value of the wrong type, and
//! absent then took a default (audit findings D1 to D7). Here a key is
//! absent only when it is missing or JSON null. A value of the wrong type is
//! refused with the field and the value.

use om_ir::OmError;
use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::map::Entry;
use serde_json::{Map, Value};
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::fmt::Display;

pub(crate) type Obj = Map<String, Value>;

/// Longest value text quoted in a message, in bytes.
const SHOWN: usize = 96;

/// A JSON value as message text, cut when long.
pub(crate) fn show(v: &Value) -> String {
    let text = v.to_string();
    if text.len() <= SHOWN {
        return text;
    }
    let mut end = SHOWN;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}... [{} bytes]", &text[..end], text.len())
}

/// `discover.<field>: <what is wrong> (<detail>)`.
pub(crate) fn refuse(field: &str, what: &str, detail: impl Display) -> OmError {
    OmError::Refused(format!("discover.{field}: {what} ({detail})"))
}

fn wrong_type(field: &str, wanted: &str, v: &Value) -> OmError {
    refuse(
        field,
        &format!("must be {wanted}"),
        format!("got={}", show(v)),
    )
}

pub(crate) fn as_u32(field: &str, v: &Value) -> Result<u32, OmError> {
    v.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| wrong_type(field, "a non-negative integer that fits 32 bits", v))
}

pub(crate) fn as_f64(field: &str, v: &Value) -> Result<f64, OmError> {
    v.as_f64().ok_or_else(|| wrong_type(field, "a number", v))
}

/// A positive single-precision number made by rule F32-1
/// (`om_engine_ir::model::F32Bits`): the `f64` nearest the file's decimal, then the
/// nearest `f32`. A value the rule refuses is refused here with the field
/// and the number found.
pub(crate) fn f32_bits(field: &str, x: f64) -> Result<om_engine_ir::model::F32Bits, OmError> {
    om_engine_ir::model::F32Bits::positive(x)
        .map_err(|why| refuse(field, why.reason(), format!("{field}={x}")))
}

pub(crate) fn as_bool(field: &str, v: &Value) -> Result<bool, OmError> {
    v.as_bool()
        .ok_or_else(|| wrong_type(field, "true or false", v))
}

pub(crate) fn as_str<'a>(field: &str, v: &'a Value) -> Result<&'a str, OmError> {
    v.as_str().ok_or_else(|| wrong_type(field, "a string", v))
}

pub(crate) fn as_array<'a>(field: &str, v: &'a Value) -> Result<&'a [Value], OmError> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| wrong_type(field, "an array", v))
}

pub(crate) fn as_object<'a>(field: &str, v: &'a Value) -> Result<&'a Obj, OmError> {
    v.as_object()
        .ok_or_else(|| wrong_type(field, "an object", v))
}

/// A key of an object: `None` when it is missing or null.
pub(crate) fn present<'a>(obj: &'a Obj, key: &str) -> Option<&'a Value> {
    match obj.get(key) {
        None | Some(Value::Null) => None,
        found => found,
    }
}

/// The configuration: the nested text configuration is read first, then the
/// root, which is how the reference loader merges them.
pub(crate) struct Cfg<'a> {
    pub root: &'a Obj,
    pub text: &'a Obj,
    /// Every key [`Cfg::get`] was asked for: what `keys::closed` counts as read.
    pub asked: RefCell<BTreeSet<String>>,
}

impl<'a> Cfg<'a> {
    pub fn of(root: &'a Value) -> Result<Cfg<'a>, OmError> {
        let root = root.as_object().ok_or_else(|| {
            refuse(
                "config",
                "must be a JSON object",
                format!("got={}", show(root)),
            )
        })?;
        let text = match present(root, "text_config") {
            None => root,
            Some(v) => as_object("text_config", v)?,
        };
        Ok(Cfg {
            root,
            text,
            asked: RefCell::default(),
        })
    }

    pub fn get(&self, key: &str) -> Option<&'a Value> {
        self.asked.borrow_mut().insert(key.to_string());
        present(self.text, key).or_else(|| present(self.root, key))
    }

    pub fn u32_opt(&self, key: &str) -> Result<Option<u32>, OmError> {
        self.get(key).map(|v| as_u32(key, v)).transpose()
    }

    pub fn u32_req(&self, key: &str) -> Result<u32, OmError> {
        self.u32_opt(key)?.ok_or_else(|| not_stated(key))
    }

    pub fn f64_opt(&self, key: &str) -> Result<Option<f64>, OmError> {
        self.get(key).map(|v| as_f64(key, v)).transpose()
    }

    pub fn bool_opt(&self, key: &str) -> Result<Option<bool>, OmError> {
        self.get(key).map(|v| as_bool(key, v)).transpose()
    }

    pub fn str_opt(&self, key: &str) -> Result<Option<&'a str>, OmError> {
        self.get(key).map(|v| as_str(key, v)).transpose()
    }
}

pub(crate) fn not_stated(key: &str) -> OmError {
    refuse(
        key,
        "required, and the configuration does not state it",
        "looked_in=text_config,root",
    )
}

/// Most values one JSON file may hold. The size of a file does not bound what
/// it costs: 7 bytes of `{"":0},` take some 450 of memory. The tokenizer of the
/// checkpoints served holds 991,111 values, for 248,000 pieces.
const MAX_VALUES: u32 = 4_000_000;

/// Parse the JSON text of the file `field` names. A key that occurs twice in
/// one object, at any depth, is refused: `serde_json` would keep the last. So is
/// a text of more than [`MAX_VALUES`] values.
pub(crate) fn parse(field: &str, json: &str) -> Result<Value, OmError> {
    let mut d = serde_json::Deserializer::from_str(json);
    Unrepeated(&Cell::new(MAX_VALUES))
        .deserialize(&mut d)
        .and_then(|v| d.end().map(|()| v))
        .map_err(|e| refuse(field, "not valid JSON", format!("error=\"{e}\"")))
}

/// Reads a [`Value`] as `serde_json` does, and refuses a repeated key.
#[derive(Clone, Copy)]
struct Unrepeated<'a>(&'a Cell<u32>);

impl<'de> DeserializeSeed<'de> for Unrepeated<'_> {
    type Value = Value;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        let left =
            self.0.get().checked_sub(1).ok_or_else(|| {
                D::Error::custom(format!("it holds more than {MAX_VALUES} values"))
            })?;
        self.0.set(left);
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Unrepeated<'_> {
    type Value = Value;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = seq.next_element_seed(self)? {
            out.push(v);
        }
        Ok(Value::Array(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            match out.entry(key) {
                Entry::Vacant(slot) => slot.insert(map.next_value_seed(self)?),
                Entry::Occupied(seen) => {
                    return Err(A::Error::custom(format!(
                        "the key {:?} occurs twice",
                        seen.key()
                    )))
                }
            };
        }
        Ok(Value::Object(out))
    }
}
