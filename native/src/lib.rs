//! The Python module `tinkercloud_state_client`; its interface is described in `tinkercloud_state_client.pyi`.
use std::{
    future::Future,
    sync::{Arc, Mutex},
    time::Duration,
};

use pyo3::{
    create_exception,
    exceptions::{PyConnectionError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
    types::{PyBytes, PyList, PyTuple},
};
use pyo3_async_runtimes::tokio::{future_into_py, get_runtime};
use redis::{
    aio::{ConnectionManager, ConnectionManagerConfig},
    Client, Cmd, ErrorKind, RedisError, RedisResult, Value,
};

create_exception!(tinkercloud_state_client, StateUnavailable, PyConnectionError);
create_exception!(tinkercloud_state_client, StateRefused, PyRuntimeError);

const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(10);

fn to_py_err(e: RedisError) -> PyErr {
    let text = e.to_string();
    match (e.kind(), e.code()) {
        // LOADING ends by itself, once a restarted server has read its data
        (ErrorKind::Io, _) | (_, Some("LOADING")) => StateUnavailable::new_err(text),
        // a reply the server sent carries its code (OOM, WRONGTYPE, ...)
        (ErrorKind::AuthenticationFailed, _) | (_, Some(_)) => StateRefused::new_err(text),
        // the caller's: a URL that does not parse, an empty command
        _ => PyValueError::new_err(text),
    }
}

fn to_py(py: Python<'_>, v: Value) -> PyResult<Py<PyAny>> {
    Ok(match v {
        Value::Nil => py.None(),
        Value::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
        Value::BulkString(b) => PyBytes::new(py, &b).into_any().unbind(),
        Value::SimpleString(s) => s.into_pyobject(py)?.into_any().unbind(),
        Value::Okay => "OK".into_pyobject(py)?.into_any().unbind(),
        Value::Array(a) => {
            let items = a.into_iter().map(|x| to_py(py, x)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any().unbind()
        }
        other => return Err(PyTypeError::new_err(format!("unhandled reply {other:?}"))),
    })
}

/// The connection every call of a `State` shares. The server answers one connection's commands in order, so one it
/// does not answer holds up all that follow, and `ConnectionManager` replaces a broken connection only: `call`
/// replaces it after a timeout.
#[derive(Clone)]
struct Shared {
    client: Client,
    /// The number of the connection, so that of many calls that time out on one, the first alone replaces it.
    current: Arc<Mutex<(u64, ConnectionManager)>>,
}

impl Shared {
    fn open(url: &str) -> RedisResult<Self> {
        let client = Client::open(url)?;
        let first = Self::connection(&client)?;
        Ok(Shared { client, current: Arc::new(Mutex::new((0, first))) })
    }

    /// A connection that is made when it is first used.
    fn connection(client: &Client) -> RedisResult<ConnectionManager> {
        let config = ConnectionManagerConfig::new()
            .set_number_of_retries(1)
            .set_connection_timeout(Some(CONNECT_TIMEOUT))
            .set_response_timeout(Some(RESPONSE_TIMEOUT));
        ConnectionManager::new_lazy_with_config(client.clone(), config)
    }

    async fn call<F>(&self, send: impl FnOnce(ConnectionManager) -> F) -> RedisResult<Value>
    where
        F: Future<Output = RedisResult<Value>>,
    {
        let (number, conn) = self.current.lock().unwrap().clone();
        let reply = send(conn).await;
        if reply.as_ref().is_err_and(RedisError::is_timeout) {
            let mut current = self.current.lock().unwrap();
            if current.0 == number {
                *current = (number + 1, Self::connection(&self.client)?);
            }
        }
        reply
    }
}

#[pyclass(frozen)]
struct State {
    shared: Shared,
}

#[pymethods]
impl State {
    #[new]
    fn new(py: Python<'_>, url: &str) -> PyResult<Self> {
        let ping = async {
            let shared = Shared::open(url)?;
            shared.call(|mut conn| async move { redis::cmd("PING").query_async(&mut conn).await }).await?;
            Ok(State { shared })
        };
        py.detach(|| get_runtime().block_on(ping)).map_err(to_py_err)
    }

    #[pyo3(signature = (*args))]
    fn run<'py>(&self, py: Python<'py>, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
        let mut cmd = Cmd::new();
        for arg in args.iter() {
            cmd.arg(&arg.extract::<PyBackedBytes>()?[..]);
        }
        let shared = self.shared.clone();
        future_into_py(py, async move {
            let send = |mut conn| async move { cmd.query_async(&mut conn).await };
            let reply = shared.call(send).await.map_err(to_py_err)?;
            Python::attach(|py| to_py(py, reply))
        })
    }

    fn script<'py>(
        &self,
        py: Python<'py>,
        source: &str,
        keys: Vec<PyBackedBytes>,
        args: Vec<PyBackedBytes>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let script = redis::Script::new(source);
        let shared = self.shared.clone();
        future_into_py(py, async move {
            let mut call = script.prepare_invoke();
            keys.iter().for_each(|k| {
                call.key(&k[..]);
            });
            args.iter().for_each(|a| {
                call.arg(&a[..]);
            });
            let send = |mut conn| async move { call.invoke_async(&mut conn).await };
            let reply = shared.call(send).await.map_err(to_py_err)?;
            Python::attach(|py| to_py(py, reply))
        })
    }
}

#[pymodule]
fn tinkercloud_state_client(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<State>()?;
    m.add("StateUnavailable", m.py().get_type::<StateUnavailable>())?;
    m.add("StateRefused", m.py().get_type::<StateRefused>())
}
