//! The one connection to the state server that every task of the process shares.
use std::{
    future::Future,
    sync::{Arc, Mutex},
    time::Duration,
};

use pyo3_async_runtimes::tokio::get_runtime;
use redis::{
    aio::{ConnectionManager, ConnectionManagerConfig},
    Client, Cmd, ErrorKind, ProtocolVersion, RedisError, RedisResult, Script, Value,
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(10);

/// `ConnectionManager` reconnects after an I/O error only. It keeps a connection whose login failed, and one whose
/// command timed out, where every later command waits behind that one: `SharedConnection` replaces the manager after
/// any failure that is not the server's answer to the command.
#[derive(Clone)]
pub struct SharedConnection {
    client: Client,
    current: Arc<Mutex<NumberedManager>>,
}

/// The number tells the managers apart, so that of many requests that fail on one, the first alone replaces it.
#[derive(Clone)]
struct NumberedManager {
    number: u64,
    manager: ConnectionManager,
}

impl SharedConnection {
    /// Fails for a URL that does not parse, or names a database or another protocol than RESP2; it connects at the first request.
    pub fn new(url: &str) -> RedisResult<Self> {
        let client = Client::open(url)?;
        let settings = client.get_connection_info().redis_settings();
        // redis-rs reports a refused SELECT, and a login refused in RESP3, as the answer to the command that follows
        if settings.db() != 0 || !matches!(settings.protocol(), ProtocolVersion::RESP2) {
            let reason = "the URL names a database or a protocol; the state client uses database 0 and RESP2";
            return Err((ErrorKind::InvalidClientConfig, reason).into());
        }
        let manager = new_manager(&client)?;
        Ok(SharedConnection { client, current: Arc::new(Mutex::new(NumberedManager { number: 0, manager })) })
    }

    pub async fn execute_command(&self, command: Cmd) -> RedisResult<Value> {
        self.request(|mut manager| async move { command.query_async(&mut manager).await }).await
    }

    pub async fn execute_script<B>(&self, script: Script, keys: Vec<B>, args: Vec<B>) -> RedisResult<Value>
    where
        B: AsRef<[u8]> + Send + Sync + 'static,
    {
        self.request(|mut manager| async move {
            let mut invocation = script.prepare_invoke();
            for key in &keys {
                invocation.key(key.as_ref());
            }
            for arg in &args {
                invocation.arg(arg.as_ref());
            }
            invocation.invoke_async(&mut manager).await
        })
        .await
    }

    async fn request<F>(&self, send: impl FnOnce(ConnectionManager) -> F) -> RedisResult<Value>
    where
        F: Future<Output = RedisResult<Value>> + Send + 'static,
    {
        let NumberedManager { number, manager } = self.current.lock().unwrap().clone();
        let pending_reply = send(manager);
        let connection = self.clone();
        // a task of its own: a caller that gives up before the timeout must not leave the connection to the others
        let request = get_runtime().spawn(async move {
            let reply = pending_reply.await;
            if reply.as_ref().is_err_and(|error| !is_server_answer(error)) {
                connection.replace_manager(number)?;
            }
            reply
        });
        request.await.expect("a request neither panics nor is aborted")
    }

    /// Does nothing when another request has replaced that manager already.
    fn replace_manager(&self, failed_number: u64) -> RedisResult<()> {
        let mut current = self.current.lock().unwrap();
        if current.number == failed_number {
            *current = NumberedManager { number: failed_number + 1, manager: new_manager(&self.client)? };
        }
        Ok(())
    }
}

/// It connects when it is first used.
fn new_manager(client: &Client) -> RedisResult<ConnectionManager> {
    let config = ConnectionManagerConfig::new()
        .set_number_of_retries(1)
        .set_connection_timeout(Some(CONNECT_TIMEOUT))
        .set_response_timeout(Some(RESPONSE_TIMEOUT));
    ConnectionManager::new_lazy_with_config(client.clone(), config)
}

/// Whether the server answered the command itself; a refused login came before it.
fn is_server_answer(error: &RedisError) -> bool {
    error.code().is_some() && error.kind() != ErrorKind::AuthenticationFailed
}
