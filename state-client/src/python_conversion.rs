//! What Python sees of a reply and of an error.
use pyo3::{
    create_exception,
    exceptions::{PyConnectionError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyList},
};
use redis::{ErrorKind, RedisError, Value};

create_exception!(tinkercloud_state_client, StateUnavailable, PyConnectionError);
create_exception!(tinkercloud_state_client, StateRefused, PyRuntimeError);

pub fn error_to_python(error: RedisError) -> PyErr {
    let message = error.to_string();
    match (error.kind(), error.code()) {
        // both end by themselves: LOADING when a restarted server has read its data, BUSY when a long script is over
        (_, Some("LOADING" | "BUSY")) => StateUnavailable::new_err(message),
        // Parse: what answers does not speak the protocol
        (ErrorKind::Io | ErrorKind::Parse, _) => StateUnavailable::new_err(message),
        // a reply the server sent carries its code (OOM, WRONGTYPE, ...)
        (ErrorKind::AuthenticationFailed, _) | (_, Some(_)) => StateRefused::new_err(message),
        // the caller's: a URL that does not parse, an empty command
        (ErrorKind::InvalidClientConfig | ErrorKind::Client, _) => PyValueError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

pub fn reply_to_python(py: Python<'_>, reply: Value) -> PyResult<Py<PyAny>> {
    Ok(match reply {
        Value::Nil => py.None(),
        Value::Int(number) => number.into_pyobject(py)?.into_any().unbind(),
        Value::BulkString(bytes) => PyBytes::new(py, &bytes).into_any().unbind(),
        Value::SimpleString(text) => text.into_pyobject(py)?.into_any().unbind(),
        Value::Okay => "OK".into_pyobject(py)?.into_any().unbind(),
        Value::Array(replies) => {
            let items = replies.into_iter().map(|item| reply_to_python(py, item)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any().unbind()
        }
        other => return Err(PyTypeError::new_err(format!("unhandled reply {other:?}"))),
    })
}
