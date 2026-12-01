"""
Injection: the out-of-process prompt-contributor protocol.

Services are independent local processes. A service registers
itself with the core over HTTP ({service_id, endpoint, mode}),
then heartbeats. Two modes exist:

    inject    the turn arrives fresh before every prompt assembly;
              the service answers with prompt text
    archive   each turn arrives complete when it ends; the reply
              is an acknowledgement, recorded nowhere in the turn

Both deliveries carry one turn as a flat JSON body.
Both modes appear in the per-agent service delta.
Failures of injection are recorded in the Turn, which is a
complete runtime log.

The hub routes turns to endpoints and labels what came back.

A service that registered as managed is stopped the same way it is
kept alive: through its own heartbeat. Once the hub begins closing,
the reply to a managed service carries shutdown, and the service
stops itself. Registration never means possession -- the core cannot
signal a process it did not spawn -- so the agreement is in the
service's hands, and the hub only ever answers a post the service
started.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loguru import logger

from nan.config import Settings
from nan.turn import DeltaEvent, Injection, Turn
from nan.utils.loopback import entry_allowed, is_loopback_url

from .client import InjectionClient
from .types import ServiceEntry, ServiceMode

# How long stop() waits for managed services to unregister: a service
# learns of the shutdown on its next heartbeat (every 5s in the kit),
# plus a moment to finish its own graceful exit.
MANAGED_DRAIN_SECONDS = 6.0


class InjectionHub:
    """
    Registry (register / heartbeat / TTL eviction) + per-agent
    service-delta tracking + the two delivery channels. The HTTP
    server runs on its own port; inject() is called at every turn
    boundary, archive() once the turn ends.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._services: dict[str, ServiceEntry] = {}

        # agent_id -> live service ids seen at its last turn boundary
        self._last_reported: dict[str, set[str]] = {}

        self._client = InjectionClient(settings)
        self._server: uvicorn.Server | None = None
        self._server_task: asyncio.Task[None] | None = None

        # Set by begin_shutdown(); afterwards every managed heartbeat
        # is answered with shutdown.
        self._closing = False

    # ------------------------------------------------------------------
    # Endpoint / policy
    # ------------------------------------------------------------------

    @property
    def host(self) -> str:
        return self._settings.injection.host

    @property
    def port(self) -> int:
        return self._settings.injection.port

    @property
    def request_timeout(self) -> float:
        return self._settings.injection.timeout

    @property
    def heartbeat_ttl(self) -> float:
        return self._settings.injection.heartbeat_ttl

    # ------------------------------------------------------------------
    # Registry server
    # ------------------------------------------------------------------

    def _build_app(self) -> FastAPI:
        app = FastAPI()

        # The registry is loopback-only in both directions: the guard
        # rejects a foreign Host or Origin, and registration refuses
        # non-loopback endpoints.
        @app.middleware("http")
        async def entry_guard_http(request, call_next):
            if not entry_allowed(request.headers, self.port):
                return JSONResponse({"error": "forbidden"}, status_code=403)

            return await call_next(request)

        @app.post("/register")
        async def register(body: dict[str, Any]) -> dict[str, str]:
            service_id = str(body.get("service_id") or "").strip()

            endpoint = str(body.get("endpoint") or "").strip()

            mode_raw = str(body.get("mode") or "inject").strip()

            if not service_id or not endpoint:
                return {"status": "rejected", "reason": "service_id and endpoint required"}

            if mode_raw not in ("inject", "archive"):
                return {"status": "rejected", "reason": "mode must be inject or archive"}

            if not is_loopback_url(endpoint):
                logger.warning(
                    "Injection service rejected (endpoint not loopback): {} -> {}",
                    service_id,
                    endpoint,
                )

                return {"status": "rejected", "reason": "endpoint must be loopback"}

            mode: ServiceMode = "archive" if mode_raw == "archive" else "inject"

            timeout, error = _declared_timeout(body.get("timeout"), mode)

            if error is not None:
                return {"status": "rejected", "reason": error}

            self._services[service_id] = ServiceEntry(
                service_id=service_id,
                endpoint=endpoint,
                mode=mode,
                last_seen=time.time(),
                timeout=timeout,
                managed=body.get("managed") is True,
            )

            logger.info("{} service registered: {} -> {}", mode, service_id, endpoint)

            return {"status": "registered"}

        @app.post("/heartbeat")
        async def heartbeat(body: dict[str, Any]) -> dict[str, Any]:
            service_id = str(body.get("service_id") or "")

            entry = self._services.get(service_id)

            if entry is None:
                return {"status": "unknown"}

            entry.last_seen = time.time()

            if self._closing and entry.managed:
                return {"status": "ok", "shutdown": True}

            return {"status": "ok"}

        @app.post("/unregister")
        async def unregister(body: dict[str, Any]) -> dict[str, str]:
            service_id = str(body.get("service_id") or "")

            self._services.pop(service_id, None)

            logger.info("Injection service unregistered: {}", service_id)

            return {"status": "ok"}

        @app.get("/services")
        async def services() -> dict[str, Any]:
            return {
                "services": [
                    {
                        "service_id": e.service_id,
                        "endpoint": e.endpoint,
                        "mode": e.mode,
                        "last_seen": e.last_seen,
                        "timeout": e.timeout,
                    }
                    for e in self._services.values()
                ]
            }

        return app

    async def start(self) -> None:
        config = uvicorn.Config(
            self._build_app(),
            host=self.host,
            port=self.port,
            log_level="warning",
        )

        self._server = uvicorn.Server(config)

        self._server_task = asyncio.create_task(self._server.serve(), name="injection-hub")

        await self._wait_until_serving()

        logger.info("Injection registry on http://{}:{}/register", self.host, self.port)

    async def _wait_until_serving(self) -> None:
        """
        Return only after the socket is bound; a bind failure
        propagates out of startup.
        """
        assert self._server is not None
        assert self._server_task is not None

        for _ in range(300):
            if self._server.started:
                return

            if self._server_task.done():
                self._server_task.result()

                raise RuntimeError("injection registry exited before serving")

            await asyncio.sleep(0.01)

        raise RuntimeError("injection registry did not start within 3s")

    def begin_shutdown(self) -> None:
        """
        Announce closing before anything is torn down: from now on a
        managed service's heartbeat is answered with shutdown, so it
        stops itself and unregisters. Idempotent, because the core may
        reach it from more than one shutdown path.
        """
        if self._closing:
            return

        self._closing = True

        logger.info("Injection hub closing; managed services are told to stop")

    async def _drain_managed(self) -> None:
        """
        Wait for managed services to unregister once they have been
        told to stop. Services the core spawned are also signalled
        with their process group, so this only has to cover the ones
        the core never owned -- and one that overstays is left alone
        rather than held against the shutdown.
        """
        deadline = time.monotonic() + MANAGED_DRAIN_SECONDS

        while time.monotonic() < deadline:
            if not any(e.managed for e in self._services.values()):
                return

            await asyncio.sleep(0.1)

        remaining = [e.service_id for e in self._services.values() if e.managed]

        logger.warning("Managed services still registered at exit: {}", ", ".join(remaining))

    async def stop(self) -> None:
        self.begin_shutdown()

        await self._drain_managed()

        if self._server is not None:
            self._server.should_exit = True

        if self._server_task is not None:
            server_task, self._server_task = self._server_task, None

            try:
                await server_task

            except asyncio.CancelledError:
                raise

            except Exception:
                logger.exception("Injection registry termination failed")

        await self._client.close()

    # ------------------------------------------------------------------
    # Collection
    # ------------------------------------------------------------------

    def forget_agent(self, agent_id: str) -> None:
        """Drop per-agent tracking; called when the agent exits."""
        self._last_reported.pop(agent_id, None)

    def _evict_stale_services(self) -> None:
        """Drop entries whose heartbeat stopped beating."""
        now = time.time()

        for service_id, entry in list(self._services.items()):
            if now - entry.last_seen > self.heartbeat_ttl:
                logger.info("Injection service expired: {}", service_id)

                del self._services[service_id]

    def _live_services(self) -> list[ServiceEntry]:
        """The registered services whose heartbeat is still fresh."""
        self._evict_stale_services()

        return list(self._services.values())

    async def inject(self, turn: Turn) -> tuple[tuple[Injection, ...], list[DeltaEvent]]:
        """
        Deliver the fresh turn to every live inject service at once.
        Returns (contributions, service_events): the delta covers
        services of either mode and is taken from the same snapshot,
        so a service reported online is a service that received this
        turn. Tracked per agent, empty when nothing changed.
        """
        live = self._live_services()

        events = self._service_delta(turn.agent_id, {e.service_id for e in live})

        contributions = await self._client.inject(turn, [e for e in live if e.mode == "inject"])

        return contributions, events

    async def archive(self, turn: Turn) -> None:
        """
        Deliver the completed turn to every live archive service.
        Nothing comes back: these services record, they do not
        contribute to a prompt.
        """
        await self._client.archive(turn, [e for e in self._live_services() if e.mode == "archive"])

    def _service_delta(self, agent_id: str, live_ids: set[str]) -> list[DeltaEvent]:
        """
        Diff this agent's previously-seen live set against now; the
        diff is per agent, each reporting the full transition from
        its own point of view.
        """
        prev = self._last_reported.get(agent_id)

        self._last_reported[agent_id] = live_ids

        if prev is None and not live_ids:
            return []  # no services registered yet

        known = prev or set()

        online = live_ids - known
        offline = known - live_ids

        events = [DeltaEvent("service", f"+{s} online") for s in sorted(online)]
        events += [DeltaEvent("service", f"-{s} offline") for s in sorted(offline)]

        return events


_TIMEOUT_MIN = 0.1
_TIMEOUT_MAX = 600.0


def _declared_timeout(raw: Any, mode: ServiceMode) -> tuple[float | None, str | None]:
    """
    The read budget a service declared, or the reason it cannot
    have one. Omitted means the global ``injection.timeout``.
    """
    if raw is None:
        return None, None

    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None, "timeout must be a number between 0.1 and 600"

    budget = float(raw)

    if not _TIMEOUT_MIN <= budget <= _TIMEOUT_MAX:
        return None, "timeout must be a number between 0.1 and 600"

    if mode == "archive":
        return None, "timeout applies to inject services"

    return budget, None
