//! Built-in reducers for [`crate::channels::BinaryOperatorAggregate`].

use serde_json::{Map, Value};

use crate::channels::Reducer;
use crate::error::GraphError;

fn as_list(v: Value) -> Vec<Value> {
    match v {
        Value::Array(a) => a,
        Value::Null => Vec::new(),
        other => vec![other],
    }
}

/// List concatenation: arrays are extended, scalars are appended (`operator.add` on lists).
pub fn append(a: Value, b: Value) -> Result<Value, GraphError> {
    let mut l = as_list(a);
    l.extend(as_list(b));
    Ok(Value::Array(l))
}

/// Alias of [`append`].
pub fn extend(a: Value, b: Value) -> Result<Value, GraphError> {
    append(a, b)
}

/// Number addition (integers stay integers).
pub fn add_numbers(a: Value, b: Value) -> Result<Value, GraphError> {
    match (&a, &b) {
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(i), Some(j)) = (x.as_i64(), y.as_i64()) {
                if let Some(s) = i.checked_add(j) {
                    return Ok(Value::from(s));
                }
            }
            Ok(Value::from(x.as_f64().unwrap_or(0.0) + y.as_f64().unwrap_or(0.0)))
        }
        (Value::Null, Value::Number(_)) => Ok(b),
        (Value::Number(_), Value::Null) => Ok(a),
        _ => Err(GraphError::InvalidUpdate(format!("cannot add {a} and {b}"))),
    }
}

/// Shallow object merge: keys of `b` override keys of `a`.
pub fn merge_objects(a: Value, b: Value) -> Result<Value, GraphError> {
    let mut m: Map<String, Value> = match a {
        Value::Object(m) => m,
        Value::Null => Map::new(),
        other => return Err(GraphError::InvalidUpdate(format!("cannot merge into non-object {other}"))),
    };
    match b {
        Value::Object(n) => {
            for (k, v) in n {
                m.insert(k, v);
            }
        }
        Value::Null => {}
        other => return Err(GraphError::InvalidUpdate(format!("cannot merge non-object {other}"))),
    }
    Ok(Value::Object(m))
}

fn cmp_num(a: &Value, b: &Value) -> Result<std::cmp::Ordering, GraphError> {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => Ok(x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)),
        _ => Err(GraphError::InvalidUpdate(format!("cannot compare {a} and {b}"))),
    }
}

/// Maximum of two numbers.
pub fn max_value(a: Value, b: Value) -> Result<Value, GraphError> {
    Ok(if cmp_num(&a, &b)? == std::cmp::Ordering::Less { b } else { a })
}

/// Minimum of two numbers.
pub fn min_value(a: Value, b: Value) -> Result<Value, GraphError> {
    Ok(if cmp_num(&a, &b)? == std::cmp::Ordering::Greater { b } else { a })
}

/// Take the newest value.
pub fn replace(_a: Value, b: Value) -> Result<Value, GraphError> {
    Ok(b)
}

/// Wrap a reducer function pointer as a [`Reducer`].
pub fn reducer(f: fn(Value, Value) -> Result<Value, GraphError>) -> Reducer {
    std::sync::Arc::new(f)
}
