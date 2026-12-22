//! The Python module `tinkercloud_state_client`; its interface is described in `tinkercloud_state_client.pyi`.
mod python_conversion;
mod shared_connection;

use pyo3::{
    prelude::*,
    pybacked::PyBackedBytes,
    types::PyTuple,
};
use pyo3_async_runtimes::tokio::{future_into_py, get_runtime};
use redis::{Cmd, Script};

use python_conversion::{error_to_python, reply_to_python, StateRefused, StateUnavailable};
use shared_connection::SharedConnection;

#[pyclass(frozen)]
struct StateClient {
    connection: SharedConnection,
}

#[pymethods]
impl StateClient {
    #[new]
    fn new(py: Python<'_>, url: &str) -> PyResult<Self> {
        let connect_and_ping = async {
            let connection = SharedConnection::new(url)?;
            connection.execute_command(redis::cmd("PING")).await?;
            Ok(StateClient { connection })
        };
        py.detach(|| get_runtime().block_on(connect_and_ping)).map_err(error_to_python)
    }

    #[pyo3(signature = (*args))]
    fn execute_command<'py>(&self, py: Python<'py>, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
        let mut command = Cmd::new();
        for arg in args.iter() {
            command.arg(&arg.extract::<PyBackedBytes>()?[..]);
        }
        let connection = self.connection.clone();
        future_into_py(py, async move {
            let reply = connection.execute_command(command).await.map_err(error_to_python)?;
            Python::attach(|py| reply_to_python(py, reply))
        })
    }

    fn execute_script<'py>(
        &self,
        py: Python<'py>,
        source: &str,
        keys: Vec<PyBackedBytes>,
        args: Vec<PyBackedBytes>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let script = Script::new(source);
        let connection = self.connection.clone();
        future_into_py(py, async move {
            let reply = connection.execute_script(script, keys, args).await.map_err(error_to_python)?;
            Python::attach(|py| reply_to_python(py, reply))
        })
    }
}

#[pymodule]
fn tinkercloud_state_client(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add_class::<StateClient>()?;
    module.add("StateUnavailable", py.get_type::<StateUnavailable>())?;
    module.add("StateRefused", py.get_type::<StateRefused>())
}
