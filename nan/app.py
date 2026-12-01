"""
Composition root: core process = agents + injection registry +
gateway + execution sandbox.

This module builds the one `Settings` instance and hands it to every
component; it also wires input and pause and owns the process
lifecycle.

One instance drives one process; `run` may be called once. Shutdown
persists: `root.suspend()` saves the snapshot and the next boot
restores from it.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import uuid
from enum import Enum
from pathlib import Path

from loguru import logger

from nan.agent import Agent
from nan.boot import restore
from nan.config import Settings
from nan.events import sink
from nan.execution import Sandbox, home_environment, trim_job_logs
from nan.gateway import Gateway
from nan.injection import InjectionHub
from nan.llm import LLMProvider
from nan.persistence import SnapshotStore
from nan.turn import InboxMessage
from nan.utils.autostart import Autostart
from nan.utils.net import PortUnavailableError, ensure_port_available

_SHUTDOWN_TIMEOUT = 10.0
_WINDOW_SHUTDOWN_TIMEOUT = 5.0
_SIGNALS = (signal.SIGINT, signal.SIGTERM)


class CoreState(Enum):
    """The process lifetime: INIT -> RUNNING -> STOPPING -> STOPPED."""

    INIT = "init"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


class DesktopUnavailableError(RuntimeError):
    """A startup refusal whose message is meant for the user."""


def _resolve_electron(electron_dir: Path) -> Path | None:
    """
    The real Electron executable, not the npm CLI shim.

    `node_modules/.bin/electron` starts with `#!/usr/bin/env node`, so
    it needs node on PATH; the packaged binary does not. `path.txt`
    names the platform's binary inside `dist/`.
    """
    package = electron_dir / "node_modules" / "electron"
    pointer = package / "path.txt"

    if not pointer.is_file():
        return None

    binary = package / "dist" / pointer.read_text(encoding="utf-8").strip()

    return binary if binary.is_file() else None


class Core:
    """Owns the lifecycle and the wired components."""

    def __init__(self) -> None:
        self._state = CoreState.INIT
        self._boot_id = uuid.uuid4().hex[:12]
        self._stop: asyncio.Event | None = None

        self._settings: Settings | None = None
        self._llm: LLMProvider | None = None
        self._hub: InjectionHub | None = None
        self._sandbox: Sandbox | None = None
        self._snapshots: SnapshotStore | None = None
        self._root: Agent | None = None
        self._gateway: Gateway | None = None
        self._autostart: Autostart | None = None

        self._gateway_task: asyncio.Task[None] | None = None
        self._window_binary: Path | None = None
        self._window: asyncio.subprocess.Process | None = None
        self._window_task: asyncio.Task[None] | None = None
        self._signal_handlers: list[int] = []

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    async def run(self) -> None:
        if self._state is not CoreState.INIT:
            raise RuntimeError("Core can only be run once")

        try:
            await self._initialize()
            await self._serve()

        finally:
            await self._shutdown()

    async def _initialize(self) -> None:
        self._stop = asyncio.Event()

        self._settings = Settings()

        # Ports are fixed by config: refuse to boot when one is taken,
        # before any agent or autostart service is started.
        ensure_port_available(
            self._settings.gateway.host,
            self._settings.gateway.port,
            "gateway",
        )
        ensure_port_available(
            self._settings.injection.host,
            self._settings.injection.port,
            "injection registry",
        )

        # The desktop is the only entry: refuse a boot that cannot open
        # its window, with the command that fixes it.
        self._window_binary = _resolve_electron(self._settings.paths.electron)

        if self._window_binary is None:
            raise DesktopUnavailableError(
                "desktop dependencies are missing: run `npm install` in electron/"
            )

        if not (self._settings.paths.frontend / "index.html").is_file():
            raise DesktopUnavailableError(
                "the desktop UI is not built: run `npm run build` in electron/"
            )

        self._llm = LLMProvider(self._settings)
        self._hub = InjectionHub(self._settings)

        self._settings.paths.workspace.mkdir(parents=True, exist_ok=True)

        # A previous boot's job logs are unreachable now; keep them
        # bounded before this boot adds its own.
        freed = await asyncio.to_thread(trim_job_logs, self._settings.paths.workspace)

        if freed:
            logger.info("job logs trimmed: {} bytes freed", freed)

        self._sandbox = Sandbox(self._settings)

        # Reset before restore: its events must belong to this boot.
        sink.reset(boot_id=self._boot_id)

        self._snapshots = SnapshotStore(self._settings.paths.snapshots)

        self._root = await restore(
            settings=self._settings,
            llm=self._llm,
            injections=self._hub,
            sandbox=self._sandbox,
            snapshots=self._snapshots,
        )

        if self._root is None:
            self._root = Agent(
                settings=self._settings,
                llm=self._llm,
                injections=self._hub,
                sandbox=self._sandbox,
                snapshots=self._snapshots,
            )

        self._gateway = Gateway(
            settings=self._settings,
            on_input=self._on_input,
            on_pause=self._on_pause,
            state_provider=self._state_provider,
        )

    async def _serve(self) -> None:
        assert self._settings is not None
        assert self._hub is not None and self._root is not None
        assert self._gateway is not None and self._sandbox is not None

        await self._hub.start()

        if self._settings.autostart.enabled:
            self._start_autostart()

        # Restored agents were started by restore; a fresh root starts here.
        if self._root.task is None:
            self._root.start()

        self._gateway_task = asyncio.create_task(self._gateway.serve(), name="gateway")
        self._window_task = asyncio.create_task(self._open_window(), name="window")

        self._install_signals()
        self._state = CoreState.RUNNING

        logger.info(
            "nan running: gateway http://{}:{}, injection registry :{}, workspace {}, sandbox {}",
            self._settings.gateway.host,
            self._settings.gateway.port,
            self._settings.injection.port,
            self._settings.paths.workspace,
            "on" if self._sandbox.available else "degraded",
        )

        await self._wait_for_stop()

    # ------------------------------------------------------------------
    # shutdown
    # ------------------------------------------------------------------

    async def _shutdown(self) -> None:
        if self._state is CoreState.STOPPED:
            return

        self._state = CoreState.STOPPING

        # Suspend is synchronous: it survives cancellation of this
        # coroutine, so the snapshot is written before the first await.
        # Everything after it is best-effort cleanup.
        self._suspend_root()

        await self._stop_window()
        await self._await_root_task()
        # Before the services are stopped: managed ones learn of the
        # shutdown on their next heartbeat, so the wait for it overlaps
        # with the autostart teardown below.
        self._begin_hub_shutdown()
        await self._stop_autostart()
        await self._close_gateway()
        await self._stop_hub()
        await self._close_llm()
        self._remove_signals()

        self._state = CoreState.STOPPED

        logger.info("nan stopped")

    def _suspend_root(self) -> None:
        if self._root is None:
            return

        try:
            self._root.suspend()

        except Exception:
            logger.exception("Root suspend failed")

    async def _await_root_task(self) -> None:
        task = self._root.task if self._root is not None else None

        if task is None:
            return

        _, pending = await asyncio.wait({task}, timeout=_SHUTDOWN_TIMEOUT)

        if task in pending:
            logger.warning("Root task did not finish within {}s; cancelling", _SHUTDOWN_TIMEOUT)

            task.cancel()

            _, still_pending = await asyncio.wait({task}, timeout=_SHUTDOWN_TIMEOUT)

            if task in still_pending:
                logger.error("Root task ignored cancellation")

        if task.done() and not task.cancelled():
            error = task.exception()

            if error is not None:
                logger.error("Root task failed during shutdown: {}", error)

    async def _stop_autostart(self) -> None:
        if self._autostart is None:
            return

        # The boot scripts' services are children of this core: stop
        # them while the gateway and the hub are still up, so they can
        # unregister and close their stores, and so the next boot finds
        # the ports free.
        try:
            await self._autostart.stop()

        except Exception:
            logger.exception("Autostart stop failed")

    async def _close_gateway(self) -> None:
        if self._gateway is not None:
            try:
                await self._gateway.close()

            except Exception:
                logger.exception("Gateway close failed")

        task = self._gateway_task

        if task is not None:
            if not task.done():
                task.cancel()

            try:
                await task

            except asyncio.CancelledError:
                pass

            except Exception:
                logger.exception("Gateway task failed during shutdown")

    def _begin_hub_shutdown(self) -> None:
        if self._hub is None:
            return

        try:
            self._hub.begin_shutdown()

        except Exception:
            logger.exception("Hub shutdown notice failed")

    async def _stop_hub(self) -> None:
        if self._hub is None:
            return

        try:
            await self._hub.stop()

        except Exception:
            logger.exception("Hub stop failed")

    async def _close_llm(self) -> None:
        if self._llm is None:
            return

        try:
            await self._llm.close()

        except Exception:
            logger.exception("LLM close failed")

    # ------------------------------------------------------------------
    # desktop window
    # ------------------------------------------------------------------

    async def _open_window(self) -> None:
        """Open the Electron window once the gateway is bound; stop on close."""
        gateway = self._gateway
        gateway_task = self._gateway_task
        assert gateway is not None and gateway_task is not None

        ready = asyncio.create_task(gateway.wait_until_ready(), name="gateway-ready")

        try:
            done, _ = await asyncio.wait(
                {ready, gateway_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

        finally:
            if not ready.done():
                ready.cancel()

                with contextlib.suppress(asyncio.CancelledError):
                    await ready

        # The gateway exited (bind failure) or shutdown started first.
        if ready not in done:
            return

        assert self._window_binary is not None and self._settings is not None

        url = f"http://{gateway.host}:{gateway.port}/?boot={self._boot_id}"

        try:
            self._window = await asyncio.create_subprocess_exec(
                str(self._window_binary),
                str(self._settings.paths.electron),
                env={**os.environ, "NAN_URL": url},
            )

        except OSError as error:
            logger.error("Failed to start the desktop window: {}", error)
            self._request_stop()

            return

        logger.info("Desktop window opened: {}", url)

        code = await self._window.wait()

        logger.info("Desktop window closed (exit code {})", code)
        self._request_stop()

    async def _stop_window(self) -> None:
        window = self._window

        if window is not None and window.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                window.terminate()

            try:
                await asyncio.wait_for(window.wait(), timeout=_WINDOW_SHUTDOWN_TIMEOUT)

            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    window.kill()

                await window.wait()

        task = self._window_task

        if task is not None and not task.done():
            task.cancel()

            with contextlib.suppress(asyncio.CancelledError):
                await task

    # ------------------------------------------------------------------
    # signals
    # ------------------------------------------------------------------

    def _install_signals(self) -> None:
        loop = asyncio.get_running_loop()

        for sig in _SIGNALS:
            try:
                loop.add_signal_handler(sig, self._request_stop)

            except (NotImplementedError, ValueError):
                logger.warning("Signal {} unsupported; relying on KeyboardInterrupt", sig)

            else:
                self._signal_handlers.append(sig)

    def _remove_signals(self) -> None:
        loop = asyncio.get_running_loop()

        for sig in self._signal_handlers:
            with contextlib.suppress(Exception):
                loop.remove_signal_handler(sig)

        self._signal_handlers.clear()

    def _request_stop(self) -> None:
        if self._stop is None or self._stop.is_set():
            return

        if self._state in (CoreState.STOPPING, CoreState.STOPPED):
            return

        logger.info("Stop signal received")

        self._stop.set()

    # ------------------------------------------------------------------
    # serving
    # ------------------------------------------------------------------

    async def _wait_for_stop(self) -> None:
        stop = self._stop
        assert stop is not None and self._gateway_task is not None

        stop_task = asyncio.create_task(stop.wait(), name="stop")

        try:
            done, _ = await asyncio.wait(
                {stop_task, self._gateway_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

        finally:
            if not stop_task.done():
                stop_task.cancel()

                with contextlib.suppress(BaseException):
                    await stop_task

        if self._gateway_task in done:
            self._report_gateway_exit()

            # Gateway is gone; keep serving until a stop signal.
            await stop.wait()

    def _report_gateway_exit(self) -> None:
        task = self._gateway_task
        assert task is not None

        if task.cancelled():
            return

        error = task.exception()

        if error is not None:
            logger.error("Gateway stopped; core continues: {}", error)

        elif self._stop is not None and not self._stop.is_set():
            logger.warning("Gateway exited normally; core continues")

    # ------------------------------------------------------------------
    # gateway callbacks
    # ------------------------------------------------------------------

    def _on_input(self, text: str, mid: str | None = None) -> None:
        if self._state is not CoreState.RUNNING or self._root is None:
            logger.warning("Input dropped: core state is {}", self._state.value)

            return

        # `mid` is the transport-level correlation id; it rides on the
        # event only. The inbox message gets its own id from
        # `InboxMessage.from_user`.
        self._root.deliver(InboxMessage.from_user(text))

        content: dict[str, str] = {"text": text}

        if mid:
            content["mid"] = mid

        sink.emit("user_input", content=content)

    def _on_pause(self, paused: bool) -> None:
        if self._root is None or self._state is not CoreState.RUNNING:
            return

        if paused:
            self._root.pause()

        else:
            self._root.resume()

    def _state_provider(self) -> dict[str, object]:
        return {
            "boot": self._boot_id,
            "model": self._llm.model if self._llm is not None else None,
            "paused": self._root.paused if self._root is not None else False,
        }

    # ------------------------------------------------------------------
    # autostart
    # ------------------------------------------------------------------

    def _start_autostart(self) -> None:
        sandbox = self._sandbox
        assert sandbox is not None and self._settings is not None

        self._autostart = Autostart(
            (
                ("user", self._settings.paths.autostart, False),
                ("agent", self._settings.paths.agent_autostart, True),
            ),
            env={
                **os.environ,
                "NAN_CORE_HOME": str(self._settings.paths.package),
                "NAN_WORKSPACE": str(self._settings.paths.workspace),
                "NAN_INJECTION_PORT": str(self._settings.injection.port),
                "NAN_CORE_PID": str(os.getpid()),
            },
            sandbox_env=home_environment(self._settings.paths.workspace),
            wrap=sandbox.wrap,
        )

        self._autostart.start()


def main() -> None:
    with contextlib.suppress(KeyboardInterrupt):
        try:
            asyncio.run(Core().run())

        except (PortUnavailableError, DesktopUnavailableError) as error:
            # Startup refusals (occupied ports, missing desktop build)
            # are configuration errors, not bugs: one line, exit
            # non-zero.
            logger.error("{}", error)

            raise SystemExit(1) from error


if __name__ == "__main__":
    main()
