"""
Network service: the agent feeling its long-range nerves.

An injection service (see docs/reference/injection-service.md): registers
with the hub, samples the link on a cadence, and answers every
turn request with a full snapshot for a new epoch or only the
changed fields for the rest of it.

Disciplines:

    facts only  rates, connections, reachability, public
                identity; no conclusions ("untrusted network"
                belongs to the agent)
    degrade     every probe/shim returns None on failure; the
                service never dies from a missing network
    serve fast  sampling runs in the background; /turn only
                quantizes and renders the ready snapshot

Run:  uv run main.py   (from this directory, after `uv sync`)
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import platform
import re
import socket
import subprocess
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil
import uvicorn
from fastapi import FastAPI
from loguru import logger
from nan_service_kit import HubLink, ServiceConfig, health_route, read_config, setup_logging

HERE = Path(__file__).resolve().parent

DEFAULT_CONFIG_PATH = HERE / "config.yaml"


def _run(cmd: str, timeout: float = 4.0) -> str:
    """One platform probe; any failure -> empty string."""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        return result.stdout or ""

    except Exception:
        return ""


def is_public_ip(ip: str) -> bool:
    """
    is_global alone wrongly reports IPv4 multicast as public
    (CPython quirk); exclude multicast/reserved explicitly.
    """
    try:
        addr = ipaddress.ip_address(ip.strip())

        return addr.is_global and not addr.is_multicast and not addr.is_reserved

    except Exception:
        return False


# ======================================================================
# Shims
# ======================================================================


def default_gateway() -> tuple[str, str] | None:
    """(gateway_ip, interface); interface may be ''."""
    system = platform.system()

    if system == "Darwin":
        out = _run("route -n get default")

        gw = re.search(r"gateway:\s*(\d+\.\d+\.\d+\.\d+)", out)

        iface = re.search(r"interface:\s*(\S+)", out)

        if gw:
            return gw.group(1), iface.group(1) if iface else ""

        return None

    if system == "Linux":
        out = _run("ip route show default")

        match = re.search(r"default via (\S+)(?: dev (\S+))?", out)

        if match:
            return match.group(1), match.group(2) or ""

        return None

    if system == "Windows":
        out = _run("route print 0.0.0.0")

        match = re.search(r"0\.0\.0\.0\s+0\.0\.0\.0\s+(\d+\.\d+\.\d+\.\d+)", out)

        if match:
            return match.group(1), ""

        return None

    return None


def _captive_clean(response: httpx.Response) -> bool:
    """A clean captive check is HTTP 204, or HTTP 200 whose body
    is Apple's Success page. HEAD on the root often returns 200
    with an empty body, so the check is a GET."""
    if response.status_code == 204:
        return True

    if response.status_code != 200:
        return False

    return "Success" in response.text


def probe_online(urls: list[str], timeout: float) -> tuple[float, int | None] | None:
    """
    (latency ms, probe code) of the first responsive endpoint;
    None when offline. probe_code is None when the first URL
    passes the captive check (204, or Apple's Success page), or
    when a later URL only confirms connectivity. Any other status
    from the first URL is the anomaly code. Judging it is the
    agent's job.
    """
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        for index, url in enumerate(urls):
            started = time.perf_counter()

            try:
                response = client.get(url)

            except Exception:
                continue

            latency = (time.perf_counter() - started) * 1000.0

            if index != 0 or _captive_clean(response):
                return latency, None

            return latency, response.status_code

    return None


def dns_resolves(host: str) -> bool | None:
    """True/False on a clean answer; None only on resolver errors
    that are not name failures."""
    try:
        socket.getaddrinfo(host, None)

        return True

    except socket.gaierror:
        return False

    except Exception:
        return None


def ping_gateway(ip: str) -> bool:
    """One ICMP echo; True only on a reply carrying a time."""
    system = platform.system()

    if system == "Darwin":
        out = _run(f"ping -c 1 -t 2 {ip}")

    elif system == "Linux":
        out = _run(f"ping -c 1 -W 2 {ip}")

    else:
        out = _run(f"ping -n 1 -w 2000 {ip}")

    return "time=" in out.lower()


def arp_table() -> dict[str, str] | None:
    """ip -> mac for the LAN neighbor cache; None on failure."""
    out = _run("arp -a")

    if not out:
        return None

    entries: dict[str, str] = {}

    for line in out.splitlines():
        match = re.match(r"\S+ \((\d+\.\d+\.\d+\.\d+)\) at (\S+)", line)

        if match:
            entries[match.group(1)] = match.group(2)

    return entries


def public_ip(urls: list[str], timeout: float) -> str | None:
    with httpx.Client(timeout=timeout) as client:
        for url in urls:
            try:
                text = client.get(url).text.strip()

            except Exception:
                continue

            if is_public_ip(text):
                return text

    return None


def wifi_ssid() -> str | None:
    """The network owns the link, so SSID lives here."""
    system = platform.system()

    if system == "Darwin":
        for device in ("en0", "en1"):
            out = _run(f"ipconfig getsummary {device}")

            match = re.search(r"^\s*SSID\s*:\s*(.+)$", out, re.M)

            if match:
                return match.group(1).strip()

        return None

    if system == "Linux":
        return _run("iwgetid -r").strip() or None

    if system == "Windows":
        out = _run("netsh wlan show interfaces")

        match = re.search(r"^\s*SSID\s*:\s*(.+)$", out, re.M)

        return match.group(1).strip() if match else None

    return None


def _net_io(pernic: bool = True):
    return psutil.net_io_counters(pernic=pernic, nowrap=True)


def _net_connections() -> list[tuple[Any, int | None, str]]:
    """
    Returns [(conn, pid, owner_name)]. System-wide first; on
    macOS AccessDenied, per-process fallback for only the
    service's own user's connections -- an honest fact boundary.
    """
    try:
        conns = psutil.net_connections(kind="inet")

        out = []

        for conn in conns:
            name = "unknown"

            if conn.pid:
                with contextlib.suppress(Exception):
                    name = psutil.Process(conn.pid).name()

            out.append((conn, conn.pid, name))

        return out

    except Exception:
        out = []

        for proc in psutil.process_iter(["name"]):
            name = proc.info.get("name") or "unknown"

            try:
                for conn in proc.net_connections(kind="inet"):
                    out.append((conn, proc.pid, name))

            except Exception:
                continue

        return out


# ======================================================================
# Probe
# ======================================================================


class NetworkProbe:
    """
    One sample per call; deterministic; events detected by
    diffing. Clock and all network shims injectable.
    """

    def __init__(
        self,
        *,
        probe_urls: list[str] | None = None,
        ip_urls: list[str] | None = None,
        probe_timeout: float = 3.0,
        now: Callable[[], float] = time.time,
        mono: Callable[[], float] = time.monotonic,
        gw_fn: Callable[[], tuple[str, str] | None] = default_gateway,
        probe_fn: Callable[[list[str], float], tuple[float, int | None] | None] = probe_online,
        ip_fn: Callable[[list[str], float], str | None] = public_ip,
        ssid_fn: Callable[[], str | None] = wifi_ssid,
        dns_fn: Callable[[str], bool | None] = dns_resolves,
        gw_ping_fn: Callable[[str], bool] = ping_gateway,
        arp_fn: Callable[[], dict[str, str] | None] = arp_table,
        io_fn: Callable[..., Any] = _net_io,
        conns_fn: Callable[[], list] = _net_connections,
        online_every: float = 15.0,
        ip_every: float = 600.0,
        conns_every: float = 15.0,
        arp_every: float = 60.0,
        offline_after: int = 2,
        arp_watch: bool = False,
        dns_host: str = "www.apple.com",
        spike_ratio: float = 8.0,
        spike_floor_bps: float = 1_000_000.0,
        outbound_max: int = 512,
        outbound_ttl: float = 3600.0,
        events_max: int = 8,
    ) -> None:
        self.probe_urls = probe_urls or [
            "http://captive.apple.com/hotspot-detect.html",
            "https://www.baidu.com",
            "https://api.ipify.org",
        ]

        self.ip_urls = ip_urls or [
            "https://api.ipify.org",
            "https://ip.3322.net",
            "https://ifconfig.me/ip",
        ]

        self.probe_timeout = probe_timeout

        self.now = now

        self.mono = mono

        self.gw_fn = gw_fn

        self.probe_fn = probe_fn

        self.ip_fn = ip_fn

        self.ssid_fn = ssid_fn

        self.dns_fn = dns_fn

        self.gw_ping_fn = gw_ping_fn

        self.arp_fn = arp_fn

        self.io_fn = io_fn

        self.conns_fn = conns_fn

        self.online_every = online_every

        self.ip_every = ip_every

        self.conns_every = conns_every

        self.arp_every = arp_every

        self.offline_after = offline_after

        self.arp_watch = arp_watch

        self.dns_host = dns_host

        self.spike_ratio = spike_ratio

        self.spike_floor_bps = spike_floor_bps

        self.outbound_max = outbound_max

        self.outbound_ttl = outbound_ttl

        self.events: deque[tuple[float, str]] = deque(maxlen=events_max)

        # Transient signals only: these ride the injection. `events`
        # keeps the full probe log for tests and debugging; link,
        # reach, probe, dns and public-ip changes are fields now, so
        # they stay out of `notes` and are not announced twice.
        self.notes: deque[tuple[float, str]] = deque(maxlen=events_max)

        self._t_online = -1e9

        self._t_ip = -1e9

        self._t_conns = -1e9

        self._fail_count = 0

        self._offline_since: float | None = None

        self._offline_detail: str | None = None

        self._latency: float | None = None

        self._probe_code: int | None = None

        self._dns_ok: bool | None = None

        self._lan_key: tuple | None = None

        self._seen_arp: set[str] | None = None

        self._t_arp = -1e9

        self._public: str | None = None

        self._prev_io: dict[str, tuple[int, int]] | None = None

        self._rates: dict[str, tuple[float, float]] = {}

        self._seen_outbound: dict[tuple, float] = {}

        self._seen_listen: set[tuple] = set()

        self._proc_names: dict[int, str] = {}

        self._baseline: tuple[float, float] | None = None

        self._conn_stats: tuple[int | None, int | None, int | None] = (None, None, None)

        self._last_sample_mono: float | None = None

    # ------------------------------------------------------------------

    def _emit(self, text: str, *, note: bool = False) -> None:
        item = (self.now(), text)

        self.events.append(item)

        if note:
            self.notes.append(item)

    def _proc_name(self, pid: int | None, name: str | None = None) -> str:
        if pid is not None and pid in self._proc_names:
            return self._proc_names[pid]

        if not name:
            try:
                name = psutil.Process(pid).name()

            except Exception:
                name = "unknown"

        if pid is not None:
            self._proc_names[pid] = name

        return name

    def _gw_detail(self) -> str | None:
        """
        Offline detail: can we still reach the gateway? Distinguishes
        a local break from an upstream outage.
        """
        gw = self.gw_fn()

        if not gw:
            return None

        return "gw ok, upstream down" if self.gw_ping_fn(gw[0]) else "gw unreachable"

    def _check_online(self) -> None:
        if self.mono() - self._t_online < self.online_every:
            return

        self._t_online = self.mono()

        result = self.probe_fn(self.probe_urls, self.probe_timeout)

        if result is None:
            self._fail_count += 1

            if self._fail_count >= self.offline_after and self._offline_since is None:
                self._offline_since = self.now()

                self._offline_detail = self._gw_detail()

                detail = f" ({self._offline_detail})" if self._offline_detail else ""

                self._emit(f"offline{detail}")

            self._latency = None

            return

        latency, probe_code = result

        self._latency = latency

        if self._probe_code is not None and probe_code != self._probe_code:
            self._emit(
                f"probe anomaly (http {probe_code})" if probe_code else "probe clean"
            )

        self._probe_code = probe_code

        if self._offline_since is not None:
            span = self.now() - self._offline_since

            self._offline_since = None

            self._offline_detail = None

            self._fail_count = 0

            self._emit(f"offline {_fmt_span(span)} -> online")

        elif self._fail_count:
            self._fail_count = 0

        self._check_dns()

    def _check_dns(self) -> None:
        ok = self.dns_fn(self.dns_host)

        if ok is not None and self._dns_ok is not None and ok != self._dns_ok:
            self._emit("dns ok" if ok else "dns fail")

        if ok is not None:
            self._dns_ok = ok

    def _check_arp(self) -> None:
        if not self.arp_watch or self.mono() - self._t_arp < self.arp_every:
            return

        self._t_arp = self.mono()

        devices = self.arp_fn()

        if devices is None:
            return

        if self._seen_arp:
            fresh = sorted(set(devices) - self._seen_arp)[:2]

            for ip in fresh:
                self._emit(f"new lan device: {ip} ({devices[ip]})", note=True)

        self._seen_arp = set(devices)

    def _check_public_ip(self) -> None:
        if self.mono() - self._t_ip < self.ip_every:
            return

        if self._offline_since is not None:
            return

        self._t_ip = self.mono()

        ip = self.ip_fn(self.ip_urls, self.probe_timeout)

        if ip and ip != self._public:
            if self._public is not None:
                self._emit(f"public ip -> {ip}")

            self._public = ip

    def _check_traffic(self, dt: float) -> None:
        try:
            counters = self.io_fn()

        except Exception:
            return

        if not counters or dt <= 0:
            # Keep the stored shape identical to the normal path
            # (name -> (recv, sent)); raw counters would leak
            # non-subscriptable values into the next diff.
            self._prev_io = {
                name: (io.bytes_recv, io.bytes_sent) for name, io in counters.items()
            }

            return

        rates: dict[str, tuple[float, float]] = {}

        for name, io in counters.items():
            prev = self._prev_io.get(name) if self._prev_io else None

            if prev is None:
                continue

            dr = (io.bytes_recv - prev[0]) / dt

            ds = (io.bytes_sent - prev[1]) / dt

            if dr < 0 or ds < 0:
                continue

            rates[name] = (dr, ds)

        self._prev_io = {name: (io.bytes_recv, io.bytes_sent) for name, io in counters.items()}

        self._rates = rates

        # Spike detection on the summed rate (deterministic).
        total_down = sum(r for r, _ in rates.values())

        if self._baseline is None:
            if total_down > 0:
                self._baseline = (total_down, sum(s for _, s in rates.values()))

            return

        total_up = sum(s for _, s in rates.values())

        if total_down > self._baseline[0] * self.spike_ratio and total_down > self.spike_floor_bps:
            self._emit(f"traffic spike ↓{_fmt_bps(total_down)}", note=True)

            self._baseline = (total_down, total_up)

        elif total_down < self._baseline[0] / 2:
            self._baseline = (total_down, total_up)

    def _check_connections(self) -> None:
        if self.mono() - self._t_conns < self.conns_every:
            return

        self._t_conns = self.mono()

        try:
            conns = self.conns_fn()

        except Exception:
            return

        est = 0

        public = 0

        listen_keys: set[tuple] = set()

        now_mono = self.mono()

        for conn, pid, name in conns:
            if pid is not None:
                self._proc_names[pid] = name

            status = getattr(conn, "status", "")

            if status == psutil.CONN_LISTEN:
                lport = conn.laddr.port if conn.laddr else 0

                listen_keys.add((lport, pid))

                continue

            if status != psutil.CONN_ESTABLISHED:
                continue

            est += 1

            raddr = conn.raddr

            if raddr is None or not is_public_ip(raddr.ip):
                continue

            public += 1

            key = (
                self._proc_name(pid, name),
                raddr.ip,
                raddr.port,
            )

            if key not in self._seen_outbound:
                self._seen_outbound[key] = now_mono

                if len(self._seen_outbound) > self.outbound_max:
                    cutoff = now_mono - self.outbound_ttl

                    self._seen_outbound = {
                        k: v for k, v in self._seen_outbound.items() if v > cutoff
                    }

                self._emit(f"new outbound: {key[0]} -> {key[1]}:{key[2]}", note=True)

        new_listen = listen_keys - self._seen_listen

        if self._seen_listen and new_listen:
            for lport, pid in sorted(new_listen)[:2]:
                self._emit(f"listen added: {lport} ({self._proc_name(pid)})", note=True)

        self._seen_listen = listen_keys

        self._conn_stats = (est, public, len(listen_keys))

    # ------------------------------------------------------------------

    def sample(self) -> dict[str, Any]:
        """Advance one cadence step; returns the full fact sheet."""
        now_wall = self.now()

        mono = self.mono()

        dt = mono - self._last_sample_mono if self._last_sample_mono is not None else 0.0

        self._last_sample_mono = mono

        self._check_online()

        self._check_public_ip()

        self._check_traffic(dt)

        self._check_connections()

        self._check_arp()

        ssid = self.ssid_fn()

        gw = self.gw_fn()

        primary_if, local_ip = self._primary_interface()

        lan_key = (primary_if, local_ip, ssid)

        if (
            self._lan_key is not None
            and lan_key != self._lan_key
            and primary_if
            and local_ip
        ):
            label = ssid or primary_if

            self._emit(f"network switched: {label} ({local_ip})")

        if primary_if and local_ip:
            self._lan_key = lan_key

        tunnel = None

        if (
            gw
            and gw[1]
            and re.search(r"(tun|tap|ppp|wg|ipsec|tailscale)", gw[1], re.I)
        ):
            # Default route riding a tunnel interface IS the
            # VPN fact; macOS system utuns never carry it.
            tunnel = gw[1]

        est, public, listen = self._conn_stats

        total_down = sum(r for r, _ in self._rates.values())

        total_up = sum(s for _, s in self._rates.values())

        return {
            "now": now_wall,
            "primary_if": primary_if,
            "local_ip": local_ip,
            "ssid": ssid,
            "gw": gw[0] if gw else None,
            "gw_iface": gw[1] if gw else None,
            "tunnel": tunnel,
            "online": self._offline_since is None,
            "latency": self._latency,
            "probe_code": self._probe_code,
            "dns_ok": self._dns_ok,
            "offline_since": self._offline_since,
            "offline_detail": self._offline_detail,
            "public_ip": self._public,
            "dl": total_down if self._rates else None,
            "ul": total_up if self._rates else None,
            "est": est,
            "public_conns": public,
            "listen": listen,
            "events": list(self.events),
            "notes": list(self.notes),
        }

    def _primary_interface(self) -> tuple[str | None, str | None]:
        """(interface, ipv4) of the default-looking up interface."""
        try:
            stats = psutil.net_if_stats()

            addrs = psutil.net_if_addrs()

            candidates = []

            for name, addr_list in addrs.items():
                if name.startswith(("lo", "utun", "tun", "tap")):
                    continue

                if not stats.get(name) or not stats[name].isup:
                    continue

                for addr in addr_list:
                    if addr.family.name == "AF_INET" and not addr.address.startswith("169.254"):
                        candidates.append((name, addr.address))

                        break

            if candidates:
                candidates.sort(
                    key=lambda pair: (
                        not pair[0].startswith(("en", "eth", "wl")),
                        pair[0],
                    )
                )

                return candidates[0]

        except Exception:
            pass

        return None, None


# ============================================================================
# Rendering: the text that rides the prompt
# ============================================================================


def _fmt_span(seconds: float | None) -> str:
    if seconds is None:
        return ""

    if seconds < 90:
        return f"{int(seconds)}s"

    minutes = seconds / 60

    if minutes < 90:
        return f"{int(minutes)}m"

    return f"{minutes / 60:.1f}h"


def _fmt_bps(bps: float) -> str:
    if bps >= 1024 * 1024:
        return f"{bps / 1024 / 1024:.1f}MB/s"

    if bps >= 1024:
        return f"{bps / 1024:.0f}KB/s"

    return f"{bps:.0f}B/s"


def _offline_span(facts: dict[str, Any]) -> str:
    since = facts.get("offline_since")

    if not since:
        return ""

    now = facts.get("now") or time.time()

    return _fmt_span(max(0.0, now - since))


def _latency_band(latency: float | None) -> int | None:
    if latency is None:
        return None

    if latency < 20:
        return 0

    if latency < 100:
        return 1

    if latency < 500:
        return 2

    return 3


def _offline_band(facts: dict[str, Any]) -> int | None:
    if facts.get("online"):
        return None

    since = facts.get("offline_since")

    if not since:
        return 0

    now = facts.get("now") or time.time()

    span = max(0.0, now - since)

    if span < 60:
        return 0

    if span < 300:
        return 1

    if span < 1800:
        return 2

    if span < 7200:
        return 3

    return 4


def network_values(facts: dict[str, Any]) -> dict[str, Any]:
    """Quantized state used for comparison; values, not text."""
    return {
        "link": (
            facts.get("primary_if"),
            facts.get("ssid"),
            facts.get("local_ip"),
            facts.get("gw"),
        ),
        "reach": (
            bool(facts.get("online")),
            _latency_band(facts.get("latency")),
            _offline_band(facts),
        ),
        "probe": facts.get("probe_code"),
        "dns": facts.get("dns_ok"),
        "public": facts.get("public_ip"),
        "tunnel": facts.get("tunnel"),
    }


FIELD_ORDER = ("link", "reach", "probe", "dns", "public", "tunnel")


def _reach_line(facts: dict[str, Any]) -> str:
    if facts.get("online"):
        latency = facts.get("latency")

        return f"- reach: online {latency:.0f}ms" if latency is not None else "- reach: online"

    span = _offline_span(facts)

    detail = facts.get("offline_detail")

    line = f"- reach: offline{(' ' + span) if span else ''}"

    if detail:
        line += f" ({detail})"

    return line


def network_field_line(key: str, facts: dict[str, Any]) -> str | None:
    """One self-describing, absolute line for a changed field."""
    if key == "link":
        parts = [part for part in (facts.get("ssid"), facts.get("local_ip")) if part]

        head = facts.get("primary_if") or "link"

        gw = facts.get("gw")

        if not parts and not gw and not facts.get("primary_if"):
            return None

        line = f"- link: {head}"

        if parts:
            line += " " + " ".join(parts)

        if gw:
            line += f" -> gw {gw}"

        return line

    if key == "reach":
        return _reach_line(facts)

    if key == "probe":
        code = facts.get("probe_code")

        return f"- probe: http {code} (captive check failed)" if code else "- probe: clean"

    if key == "dns":
        ok = facts.get("dns_ok")

        if ok is None:
            return "- dns: unknown"

        return "- dns: ok" if ok else "- dns: fail"

    if key == "public":
        ip = facts.get("public_ip")

        return f"- public: {ip}" if ip else "- public: none"

    if key == "tunnel":
        tunnel = facts.get("tunnel")

        return f"- tunnel: {tunnel}" if tunnel else "- tunnel: none"

    return None


def render_delta(
    previous: dict[str, Any],
    current: dict[str, Any],
    facts: dict[str, Any],
    *,
    events: list[tuple[float, str]],
) -> str:
    """Changed fields only; every line is absolute, never a ratio."""
    lines: list[str] = []

    for key in FIELD_ORDER:
        if previous.get(key) == current.get(key):
            continue

        line = network_field_line(key, facts)

        if line:
            lines.append(line)

    if events:
        lines.append("- events: " + " | ".join(text for _, text in events))

    return "\n".join(lines)


def render_facts(
    facts: dict[str, Any],
    *,
    events_limit: int,
    note: bool = True,
) -> str:
    """The epoch's full fact block injected into the prompt.

    No header: the core labels the block by service_id when it
    packages injections into the observation.
    """
    lines = []

    lines.append(network_field_line("link", facts) or "- link: unknown")

    lines.append(_reach_line(facts))

    probe_code = facts.get("probe_code")

    if probe_code:
        lines.append(f"- probe: http {probe_code} (captive check failed)")

    if facts.get("dns_ok") is False:
        lines.append("- dns: fail")

    public = facts.get("public_ip")

    tunnel = facts.get("tunnel")

    if public or tunnel:
        parts = []

        if public:
            parts.append(f"public: {public}")

        if tunnel:
            parts.append(f"tunnel: {tunnel}")

        lines.append("- " + " | ".join(parts))

    dl = facts.get("dl")

    ul = facts.get("ul")

    if dl is None and ul is None:
        lines.append("- traffic: sampling")

    else:
        lines.append(f"- traffic: ↓{_fmt_bps(dl or 0)} ↑{_fmt_bps(ul or 0)}")

    est = facts.get("est")

    if est is None:
        lines.append("- conn: sampling")

    else:
        lines.append(
            f"- conn: {est} est ({facts.get('public_conns') or 0} public)"
            f" | listen {facts.get('listen') or 0}",
        )

    events = facts.get("notes")

    if events is None:
        events = facts.get("events") or []

    if events:
        rendered = " | ".join(text for _, text in events[-events_limit:])

        lines.append(f"- events: {rendered}")

    if note:
        lines.append("- note: snapshot for this epoch; only changed lines follow")

    return "\n".join(lines)


# ============================================================================
# Service shell: config, register, heartbeat, turn endpoint
# ============================================================================


class Config(ServiceConfig):
    """The network keys: what to probe, and how often."""

    probe_urls: list[str] = [
        "http://captive.apple.com/hotspot-detect.html",
        "https://www.baidu.com",
    ]

    dns_host: str = "www.apple.com"

    arp_watch: bool = False

    ip_urls: list[str] = ["https://api.ipify.org", "https://ip.3322.net"]

    probe_timeout: float = 3.0

    online_every: float = 15.0

    ip_every: float = 600.0

    conns_every: float = 15.0

    arp_every: float = 60.0

    offline_after: int = 2

    spike_ratio: float = 8.0

    spike_floor_bps: float = 1_000_000.0

    outbound_max: int = 512

    outbound_ttl: float = 3600.0

    events_max: int = 8

    events_render_limit: int = 3

    state_ttl: float = 3600.0


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    return read_config(Config, path)


@dataclass
class _AgentState:
    """What one agent has already been told; isolated per context."""

    epoch: int

    known: dict[str, Any]

    event_cursor: float

    turn_started_at: float

    last_text: str

    last_seen: float


class NetworkService:
    """
    Owns the probe, the latest sample, the per-agent injection state,
    and the link that keeps this process registered with the hub.
    """

    def __init__(self, config: Config, *, link: HubLink | None = None) -> None:
        self.config = config

        self.link = link or HubLink(config)

        self.probe = NetworkProbe(
            probe_urls=config.probe_urls,
            ip_urls=config.ip_urls,
            probe_timeout=config.probe_timeout,
            online_every=config.online_every,
            ip_every=config.ip_every,
            conns_every=config.conns_every,
            arp_every=config.arp_every,
            offline_after=config.offline_after,
            arp_watch=config.arp_watch,
            dns_host=config.dns_host,
            spike_ratio=config.spike_ratio,
            spike_floor_bps=config.spike_floor_bps,
            outbound_max=config.outbound_max,
            outbound_ttl=config.outbound_ttl,
            events_max=config.events_max,
        )

        self._facts: dict[str, Any] | None = None

        self._states: dict[str, _AgentState] = {}

        self._executor = ThreadPoolExecutor(max_workers=1)

    # -- sampling ------------------------------------------------------

    def _sample_once(self) -> None:
        self._facts = self.probe.sample()

    async def _sample_loop(self) -> None:
        loop = asyncio.get_running_loop()

        while True:
            try:
                await loop.run_in_executor(self._executor, self._sample_once)

            except asyncio.CancelledError:
                raise

            except Exception:
                logger.exception("network sample failed")

            await asyncio.sleep(5.0)

    # -- turn answering --------------------------------------------------

    def _prune(self, now: float) -> None:
        ttl = self.config.state_ttl

        for agent_id in [
            agent_id
            for agent_id, state in self._states.items()
            if now - state.last_seen > ttl
        ]:
            del self._states[agent_id]

    def contribution(self, turn: dict[str, Any] | None = None) -> str:
        facts = self._facts

        if facts is None:
            return ""

        turn = turn or {}

        agent_id = str(turn.get("agent_id") or "root")

        started = float(turn.get("started_at") or 0.0)

        epoch = int(turn.get("epoch") or 0)

        origin = str(turn.get("origin") or "normal")

        depth = int(turn.get("depth") or 0)

        now = time.time()

        self._prune(now)

        state = self._states.get(agent_id)

        # The hub re-injects a parked turn with the same started_at;
        # replay the exact text and do not advance the baseline again.
        if state is not None and state.turn_started_at == started:
            state.last_seen = now

            return state.last_text

        values = network_values(facts)

        notes = facts.get("notes") or []

        full = (
            state is None
            or state.epoch != epoch
            or origin in ("first", "context_cleared")
        )

        if full:
            rendered_facts = facts

            if origin == "first" and depth > 0 and started:
                rendered_facts = {
                    **facts,
                    "notes": [
                        (ts, text)
                        for ts, text in notes
                        if ts >= started
                    ],
                }

            text = render_facts(
                rendered_facts,
                events_limit=self.config.events_render_limit,
            )

            cursor = max((ts for ts, _ in notes), default=0.0)

        else:
            fresh = [
                (ts, text)
                for ts, text in notes
                if ts > state.event_cursor
            ]

            text = render_delta(
                state.known,
                values,
                facts,
                events=fresh,
            )

            cursor = max((ts for ts, _ in fresh), default=state.event_cursor)

        self._states[agent_id] = _AgentState(
            epoch=epoch,
            known=values,
            event_cursor=cursor,
            turn_started_at=started,
            last_text=text,
            last_seen=now,
        )

        return text


def build_app(service: NetworkService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with service.link:
            sampler = asyncio.create_task(service._sample_loop(), name="network-sample")

            logger.info(
                "network service up on {}:{} (hub {})",
                service.config.host,
                service.config.port,
                service.config.hub_url,
            )

            try:
                yield

            finally:
                sampler.cancel()

                with contextlib.suppress(asyncio.CancelledError):
                    await sampler

    app = FastAPI(lifespan=lifespan)

    health_route(app, service.config)

    @app.post("/turn")
    async def turn(body: dict[str, Any]) -> dict[str, str]:
        text = service.contribution(body)

        return {"text": text} if text else {"text": ""}

    return app


def main() -> None:
    config = load_config()

    setup_logging(config)

    service = NetworkService(config)

    uvicorn.run(
        build_app(service),
        host=config.host,
        port=config.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
