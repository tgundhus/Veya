//! Reject duplicated fields, including nested question IDs and schema keys.
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::fmt;

pub fn parse(data: &[u8]) -> serde_json::Result<Value> {
    serde_json::from_slice::<Unique>(data).map(|v| v.0)
}

struct Unique(Value);
struct Decode;
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(decoder: D) -> Result<Self, D::Error> {
        decoder.deserialize_any(Decode).map(Self)
    }
}

impl<'de> Visitor<'de> for Decode {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON without duplicate keys")
    }
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, n: bool) -> Result<Value, E> {
        Ok(n.into())
    }
    fn visit_i64<E>(self, n: i64) -> Result<Value, E> {
        Ok(n.into())
    }
    fn visit_u64<E>(self, n: u64) -> Result<Value, E> {
        Ok(n.into())
    }
    fn visit_f64<E>(self, n: f64) -> Result<Value, E> {
        Ok(n.into())
    }
    fn visit_str<E>(self, s: &str) -> Result<Value, E> {
        Ok(s.into())
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Value, S::Error> {
        let mut out = vec![];
        while let Some(row) = seq.next_element::<Unique>()? {
            out.push(row.0);
        }
        Ok(Value::Array(out))
    }
    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                return Err(de::Error::custom("duplicate key"));
            }
            out.insert(key, map.next_value::<Unique>()?.0);
        }
        Ok(Value::Object(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_repeated_fields_at_any_depth() {
        assert!(parse(br#"{"x":1,"x":2}"#).is_err());
        assert!(parse(br#"{"questions":[{"id":"A","\u0069d":"B"}]}"#).is_err());
        assert!(parse(br#"{"questions":[{"id":"A"},{"id":"B"}]}"#).is_ok());
    }
}
