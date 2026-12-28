//! The writer of the logs: members in the order the code gives them, whole
//! numbers only, one form for a value that could not be had.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25).

use om_ir::digest::Digest32;

/// A value of a log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Json {
    Num(i128),
    Text(String),
    Bool(bool),
    List(Vec<Json>),
    Obj(Vec<(&'static str, Json)>),
    /// What was not measured, and why. Written `{"absent":"why"}`: never a
    /// zero and never an estimate.
    Absent(String),
}

/// What was measured, or why it was not.
pub type Had<T> = Result<T, String>;

impl From<u64> for Json {
    fn from(n: u64) -> Json {
        Json::Num(i128::from(n))
    }
}
impl From<u32> for Json {
    fn from(n: u32) -> Json {
        Json::Num(i128::from(n))
    }
}
impl From<usize> for Json {
    fn from(n: usize) -> Json {
        Json::Num(n as i128)
    }
}
impl From<i64> for Json {
    fn from(n: i64) -> Json {
        Json::Num(i128::from(n))
    }
}
impl From<&str> for Json {
    fn from(s: &str) -> Json {
        Json::Text(s.into())
    }
}
impl From<String> for Json {
    fn from(s: String) -> Json {
        Json::Text(s)
    }
}
impl From<Digest32> for Json {
    fn from(d: Digest32) -> Json {
        Json::Text(d.to_string())
    }
}
impl From<bool> for Json {
    fn from(b: bool) -> Json {
        Json::Bool(b)
    }
}
impl<T: Into<Json>> From<Had<T>> for Json {
    fn from(h: Had<T>) -> Json {
        match h {
            Ok(v) => v.into(),
            Err(why) => Json::Absent(why),
        }
    }
}

impl Json {
    /// The value's bytes: two spaces a level, a line for each member, and an
    /// object or list of plain values on one line (the outermost object always
    /// has a line for each member).
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write(&mut out, 0);
        out.push(b'\n');
        out
    }

    fn plain(&self) -> bool {
        !matches!(self, Json::List(_) | Json::Obj(_))
    }

    fn write(&self, out: &mut Vec<u8>, depth: usize) {
        match self {
            Json::Num(n) => out.extend_from_slice(n.to_string().as_bytes()),
            Json::Text(s) => om_json::write_string(out, s),
            Json::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
            Json::Absent(why) => {
                out.extend_from_slice(b"{\"absent\": ");
                om_json::write_string(out, why);
                out.push(b'}');
            }
            Json::List(items) => {
                let flat = items.iter().all(Json::plain);
                items_of(out, depth, flat, (b'[', b']'), items, |out, v, depth| {
                    v.write(out, depth);
                });
            }
            Json::Obj(members) => {
                let flat = depth > 0 && members.iter().all(|(_, v)| v.plain());
                items_of(out, depth, flat, (b'{', b'}'), members, |out, m, depth| {
                    om_json::write_string(out, m.0);
                    out.extend_from_slice(b": ");
                    m.1.write(out, depth);
                });
            }
        }
    }
}

fn items_of<T>(
    out: &mut Vec<u8>,
    depth: usize,
    flat: bool,
    (open, close): (u8, u8),
    items: &[T],
    each: impl Fn(&mut Vec<u8>, &T, usize),
) {
    let line = |out: &mut Vec<u8>, depth: usize| {
        out.push(b'\n');
        out.resize(out.len() + 2 * depth, b' ');
    };
    out.push(open);
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        match flat {
            true if i > 0 => out.push(b' '),
            true => {}
            false => line(out, depth + 1),
        }
        each(out, item, depth + 1);
    }
    if !flat && !items.is_empty() {
        line(out, depth);
    }
    out.push(close);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is written reads back through the harness's one strict reader,
    /// and an absent value keeps its reason.
    #[test]
    fn what_is_written_is_strict_json_and_says_what_is_absent() {
        let v = Json::Obj(vec![
            ("a", Json::List(vec![1u32.into(), 2u32.into()])),
            ("b", Had::<u64>::Err("the \"why\"".into()).into()),
            ("c", Json::Obj(vec![("d", Json::List(Vec::new()))])),
        ]);
        let bytes = v.bytes();
        let node = om_json::parse(&bytes).unwrap();
        let b = &node.get("b").unwrap().value;
        assert_eq!(b.get("absent").unwrap().value.as_str(), Some("the \"why\""));
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "{\n  \"a\": [1, 2],\n  \"b\": {\"absent\": \"the \\\"why\\\"\"},\n  \"c\": {\n    \"d\": []\n  }\n}\n"
        );
    }
}
