"""Engine → gateway registration: register once the socket serves, heartbeat, unregister on exit."""
import asyncio
import logging
import os
from typing import List, Optional, Set

import httpx

from ..config import AuthConfig, EngineConfig

logger = logging.getLogger(__name__)

GATEWAY_RETRY_S = 60.0   # a restart of the gateway or of the state server


class RegisterClient:
    """Keeps this engine's row current in the gateway's registry. Never raises into the engine."""

    def __init__(self, engine: EngineConfig, auth: AuthConfig, backend: str) -> None:
        self._name = engine.name
        self._row = {"name": engine.name, "backend": backend, "gpus": engine.gpus, "socket": engine.socket,
                     "pid": os.getpid()}
        self._interval = engine.heartbeat_interval_s
        # the gateway's control listener takes the same API key as the SDK face (None: auth off)
        _, key = auth.parsed_keys()
        self._client = httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=engine.control_socket),
                                         base_url="http://gateway", timeout=5.0,
                                         headers={auth.api_key_header: key} if key else None)
        self._task: Optional[asyncio.Task] = None
        self._owed: Set[asyncio.Task] = set()   # reports of failed creates the gateway did not take yet
        self.registered = asyncio.Event()
        self.refused = asyncio.Event()   # the gateway answered 4xx: a conflict or a bad row, not retried

    def start(self, base_model_sampling: bool, supported_models: List[dict]) -> None:
        """Begin registering; `base_model_sampling`: the backend serves bare base_model samplers;
        `supported_models`: what get_server_capabilities lists for this engine."""
        self._row["base_model_sampling"] = base_model_sampling
        self._row["supported_models"] = supported_models
        self._task = asyncio.create_task(self._run(), name=f"register-{self._name}")

    async def _run(self) -> None:
        delay = 0.2
        while True:
            try:
                r = await self._client.post("/engines/register", json=self._row)
                if 400 <= r.status_code < 500:   # refused for good: another engine holds the gateway, or our row is wrong
                    logger.error("The gateway refused engine %s: %s %s; not retrying", self._name, r.status_code, r.text)
                    self.refused.set()
                    return
                r.raise_for_status()
                self.registered.set()
                logger.info("Registered with the gateway as %s", self._name)
                delay = 0.2
                await self._heartbeat()      # returns when the gateway no longer knows us
            except httpx.HTTPError as exc:   # gateway not up yet, restarting, or failing
                self.registered.clear()
                logger.warning("Gateway registration of %s failed (%s); retrying in %.1fs", self._name, exc, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            r = await self._client.post(f"/engines/{self._name}/heartbeat")
            if r.status_code == 404:      # the gateway restarted and lost its registry
                self.registered.clear()
                logger.warning("The gateway lost engine %s; registering again", self._name)
                return
            r.raise_for_status()

    async def sampler_created(self, sampler_id: str, model_id: str, pinned_version: Optional[int],
                              model_path: Optional[str], base_model: str) -> None:
        """Record an ephemeral sampler (save_weights_for_sampler) with the gateway before its id
        reaches the SDK. A gateway that refuses it raises: a sampler the gateway cannot route is
        no sampler. The weights are saved, and the SDK would not send a failed save again."""
        r = await self._answered("POST", f"/engines/{self._name}/samplers", {
            "sampler_id": sampler_id, "model_id": model_id, "pinned_version": pinned_version,
            "model_path": model_path, "base_model": base_model})
        r.raise_for_status()

    async def model_failed(self, model_id: str) -> None:
        """A create the gateway recorded at submit is not coming: its row goes now, not at the next delete.
        Asked once here, for the client waits for the create's error; a gateway that cannot record it now is asked again in the
        background for GATEWAY_RETRY_S."""
        path = f"/engines/{self._name}/models/{model_id}"
        try:
            r = await self._client.delete(path)
            if r.status_code == 404:   # no row names the model on this engine: nothing to drop
                return
            if r.status_code < 500:
                r.raise_for_status()
                return
            answer = str(r.status_code)
        except httpx.TransportError as exc:
            answer = repr(exc)
        logger.warning("The gateway did not drop the failed model %s (%s); asking again", model_id, answer)
        task = asyncio.create_task(self._drop_later(path))
        self._owed.add(task)
        task.add_done_callback(self._owed.discard)

    async def _drop_later(self, path: str) -> None:
        await asyncio.sleep(1.0)
        try:
            r = await self._answered("DELETE", path)
            if r.status_code != 404:   # no row names the model on this engine
                r.raise_for_status()
        except httpx.HTTPError:
            logger.exception("The gateway did not take DELETE %s; the row stays until a resend, a delete or its session's end", path)

    async def _answered(self, method: str, path: str, body: Optional[dict] = None) -> httpx.Response:
        """The gateway's answer below 500. One that cannot answer or record now is asked again for GATEWAY_RETRY_S; then its
        last error is raised."""
        give_up = asyncio.get_running_loop().time() + GATEWAY_RETRY_S
        while True:
            try:
                r = await self._client.request(method, path, json=body)
                if r.status_code < 500:
                    return r
                r.raise_for_status()
            except httpx.HTTPError as exc:
                if asyncio.get_running_loop().time() > give_up:
                    raise
                logger.warning("The gateway did not take %s %s (%s); asking again", method, path, exc)
            await asyncio.sleep(1.0)

    async def close(self) -> None:
        """Unregister. Idempotent; a gateway that is already gone is logged, not raised."""
        for task in list(self._owed):
            task.cancel()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
            if not self.refused.is_set():
                try:
                    await self._client.delete(f"/engines/{self._name}", params={"socket": self._row["socket"]},
                                              timeout=1.0)
                except httpx.HTTPError as exc:
                    logger.warning("Unregistering %s failed: %s", self._name, exc)
            self.registered.clear()
        await self._client.aclose()
