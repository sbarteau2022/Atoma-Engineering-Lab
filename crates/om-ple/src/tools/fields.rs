//! Bind fields supplied by a protocol edge to native call operands.
//! The edge owns parsing and any domain-specific aggregate decoders.
//! Missing optional fields are distinct from fields of the wrong type.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, pull request
//! 310, 2026-12-28). No source file is carried.

use std::collections::BTreeMap;

pub enum Field<'a, T> {
    Text(&'a str),
    Integer(i64),
    Flag(bool),
    List(&'a [T]),
    Object(&'a T),
}

pub struct Fields<'a, T>(BTreeMap<&'a str, Field<'a, T>>);

impl<'a, T> Fields<'a, T> {
    pub fn bind(fields: impl IntoIterator<Item = (&'a str, Field<'a, T>)>) -> Result<Self, String> {
        let mut bound = BTreeMap::new();
        for (key, value) in fields {
            if bound.insert(key, value).is_some() {
                return Err(format!("duplicate operand {key}"));
            }
        }
        Ok(Self(bound))
    }

    pub fn optional_text(&self, key: &str) -> Result<Option<&'a str>, String> {
        match self.0.get(key) {
            Some(Field::Text(v)) => Ok(Some(v)),
            None => Ok(None),
            _ => Err(format!("{key} must be text")),
        }
    }

    pub fn text(&self, key: &str) -> Result<&'a str, String> {
        self.optional_text(key)?
            .ok_or_else(|| format!("missing {key}"))
    }

    pub fn integer(&self, key: &str) -> Result<Option<i64>, String> {
        match self.0.get(key) {
            Some(Field::Integer(v)) => Ok(Some(*v)),
            None => Ok(None),
            _ => Err(format!("{key} must be an integer")),
        }
    }

    pub fn flag(&self, key: &str) -> Result<bool, String> {
        match self.0.get(key) {
            Some(Field::Flag(v)) => Ok(*v),
            _ => Err(format!("{key} must be a boolean")),
        }
    }

    pub fn list(&self, key: &str) -> Result<&'a [T], String> {
        match self.0.get(key) {
            Some(Field::List(v)) => Ok(v),
            None => Ok(&[]),
            _ => Err(format!("{key} must be a list")),
        }
    }

    pub fn object(&self, key: &str) -> Result<&'a T, String> {
        match self.0.get(key) {
            Some(Field::Object(v)) => Ok(v),
            _ => Err(format!("{key} must be an object")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_rejects_ambiguity_and_never_coerces_text() {
        assert!(Fields::<()>::bind([("n", Field::Integer(1)), ("n", Field::Integer(2))]).is_err());
        let fields =
            Fields::<()>::bind([("n", Field::Text("1")), ("ok", Field::Flag(false))]).unwrap();
        assert!(fields.integer("n").is_err());
        assert_eq!(fields.integer("absent"), Ok(None));
        assert_eq!(fields.flag("ok"), Ok(false));
        assert!(fields.text("absent").is_err());
    }
}
