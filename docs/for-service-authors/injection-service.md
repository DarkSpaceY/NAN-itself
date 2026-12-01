# Writing an injection service

An injection service is an independent local process that
contributes text to every prompt assembly. It registers over HTTP
on loopback and receives turns at its own endpoint.

## Lifecycle

```mermaid
sequenceDiagram
    participant S as Your service
    participant H as Injection hub
    participant A as Agent turn

    S->>H: POST /register {service_id, endpoint, mode, timeout?, managed?}
    H-->>S: {"status": "registered"}

    loop every few seconds (well under heartbeat_ttl)
        S->>H: POST /heartbeat {service_id}
        H-->>S: {"status": "ok"}<br/>or {"status": "ok", "shutdown": true} while the core is closing
    end

    A->>H: inject(turn)
    par every live inject service, concurrently
        H->>S: POST endpoint <fresh turn>
        S-->>H: {"text": "..."}
    end
    H-->>A: one result per service<br/>(ok, timing, text length)

    opt turn ended, archive mode only
        H->>S: POST endpoint <complete turn>
        S-->>H: 2xx
    end

    opt clean shutdown
        S->>H: POST /unregister {service_id}
    end
```

1. **Register** -- on startup, POST to the hub:

       POST http://127.0.0.1:8901/register
       {"service_id": "weather", "endpoint": "http://127.0.0.1:9001/turn",
        "mode": "inject"}

   `service_id` is your identity in the observation stream;
   `endpoint` is the URL the hub will call. It must be loopback
   (`127.0.0.0/8`, `::1`, `localhost`): any other host is rejected
   at registration, so turn payloads stay on the machine.

   `mode` decides which delivery you receive and defaults to
   `inject`:

   - `inject` -- the fresh turn before every prompt assembly; your
     reply is prompt text, recorded as an `Injection`.
   - `archive` -- the complete turn once it ends; your reply is an
     acknowledgement and the hub does not record it. This is the mode
     for services whose work is recording, such as a conversation log.
     A process may hold both modes as two `service_id`s.

   An `inject` service may also declare `timeout` -- its read budget
   for one delivery, in seconds: a number between `0.1` and `600`,
   defaulting to `injection.timeout` (2 s). The connect budget stays at
   the global default. Declare it when a contribution is sometimes
   slow, for example a summary that has to be generated: answer
   instantly with empty `text` on ordinary turns and use the full
   budget only on the turn whose `origin` is `context_cleared`. The
   turn waits for the slowest live inject service, so the declared
   value is a ceiling on that turn's delay, not a grace you get for
   free. `archive` services may not declare a timeout.

   `managed: true` -- which the kit sends by default -- is your
   consent to be stopped by the core. A service started by the core's
   autostart is also signalled with its process group; a service that
   registered after boot has no such parent, so the heartbeat reply
   below is how it learns the core is closing. Omit the field (or set
   it to `false`) to stay up across a core restart.

2. **Heartbeat** -- POST periodically (keep the interval well
   under `injection.heartbeat_ttl`, default 15 s):

       POST /heartbeat
       {"service_id": "weather"}

   A service silent longer than the TTL stops receiving turns: the
   entry is evicted at the hub's next delivery pass (`inject` or
   `archive`). A later heartbeat answers `{"status": "unknown"}`,
   and you register again -- the kit does this for you.

   While the core is shutting down, a managed service's heartbeat is
   answered `{"status": "ok", "shutdown": true}`. Treat it as the
   signal to exit gracefully: stop taking work, close what you own,
   and `POST /unregister` on the way out. The hub waits a few seconds
   for managed services to disappear before it stops listening. The
   kit's `HubLink` does this by raising `SIGTERM` for its own process,
   which an ASGI server turns into an ordinary graceful stop.

3. **Serve turns** -- an `inject` service receives the fresh turn
   before every prompt assembly, concurrently across all live
   services. Its reply has exactly one shape: a JSON object
   `{"text": "..."}` (empty text = no contribution). Anything else
   -- plain text, a different object, a non-2xx status -- is
   recorded as a failed delivery (`ok=false`), so the agent still
   runs without your text.

   An `archive` service receives the complete turn once it ends;
   any 2xx is enough, and the body is ignored.

4. **Unregister** (optional) -- `POST /unregister` with your
   `service_id` for a clean shutdown; otherwise the hub just
   stops routing turns to you after the TTL.

Introspection: `GET /services` returns
`{"services": [{"service_id", "endpoint", "mode", "last_seen", "timeout"}]}`
for all registered entries; it is not filtered by the TTL. `timeout`
is the declared read budget, or `null` for the global default.

## Optional: your own panel

A service may offer a UI without contributing prompt text at all.
Declare it with the gateway and re-post the same call every 10-15 s:
that POST carries the declaration and the proof of life in one
request.

    POST http://127.0.0.1:8765/surfaces
    {"service_id": "weather", "url": "http://127.0.0.1:9001/ui", "title": "weather"}

    DELETE http://127.0.0.1:8765/surfaces/weather   # optional, on shutdown

- `url` must be loopback, served by the service itself.
- `icon` is optional: a local path (`/...`), resolved against the
  gateway, or a full loopback URL (e.g.
  `http://127.0.0.1:9001/icon.svg`). To serve your own asset, use the
  full URL.
- An entry expires after `gateway.surface_ttl` (30 s) without a
  POST: the desktop removes the window. Re-posting also covers
  boot order and core restarts.
- The body is the full spec on every call: posting the same spec
  refreshes the deadline, posting a changed one replaces the
  panel. A restarted service reports its new `url` the same way.
- The panel is sandboxed without same-origin privileges, so it is
  an opaque origin and its fetches / SSE carry `Origin: null`:
  answer them with `Access-Control-Allow-Origin: null` and keep
  state on the backend.
- The panel talks to its own backend directly (see
  `docs/for-contributors/frontend-protocol.md`). The one thing the
  desktop sends it is the theme, as
  `{type: "nan:theme", theme: "light" | "dark"}` on load and on
  every switch. Panels with a dark palette listen for it; the rest
  ignore it. A panel has no theme switch of its own: the desktop
  decides light or dark, and a page opened outside it falls back to
  `prefers-color-scheme`.

## The turn JSON

A delivery body is one turn, flat:

    { ...turn fields... }

- `inject` services receive it in its **fresh shape**: exactly the
  fields known before the model call.
- `archive` services receive it **complete**, when the turn ends:
  the fresh fields plus `phase`, `thinking`, `reply`, `calls`,
  `results`, `llm`, `death`, `rendered` and `ended_at`.
- When an agent stops, the archive receives the completed turns:
  the last completed turn is the last thing it sees, and a turn
  cut short by death does not reach it.
- Both modes appear in the `delta` section, so the model learns
  that an archive service is online.

### Fresh turn

    {
      "agent_id":   "root",        # who is assembling a prompt
      "parent_id":  null,          # null for the root agent
      "depth":      0,
      "epoch":      0,             # context epoch this turn belongs to
      "origin":     "first",       # first | normal |
                                   # context_cleared
      "persona":    null,          # new persona text when it changed
                                   # before this turn, else null
      "inbox":      [              # messages drained since last turn
        {"kind": "user", "source": "user", "text": "...",
         "event": "send", "received_at": 1760000000.0}
      ],
      "injections": [],            # empty on arrival; see below
      "delta":      [              # state changes since last turn
        {"section": "service", "line": "+weather online"},
        {"section": "subagent", "line": "+a1 spawned"}
      ],
      "started_at": 1760000000.0
    }

### Completing turn (full shape)

    {
      "agent_id": "root", "parent_id": null, "depth": 0,
      "epoch": 0, "phase": "committed",
      "origin": "normal", "persona": null,
      "inbox": [...], "delta": [...],
      "injections": [              # this turn's own contributions,
        {"service_id": "weather",  # recorded after delivery
         "text": "...", "ok": true,
         "started_at": 1760000000.5, "ended_at": 1760000000.6}
      ],
      "reply":   "checking the forecast now",
      "thinking": [],
      "calls":   [{"id": "t1", "name": "shell",
                   "arguments": {"command": "..."}}],
      "results": [{"call_id": "t1", "name": "shell",
                   "output": "exit code: 0\n...",
                   "started_at": 1760000000.6, "ended_at": 1760000000.8}],
      "llm":     {"model": "...", "started_at": 1760000000.1,
                  "ended_at": 1760000000.9,
                  "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                  "finish_reason": "stop", "retries": 0},
      "rendered": [{"role": "system", "content": "..."}],
      "death":    null,           # {"reason", "report"} when this
                                  # turn ended the agent, else null
      "started_at": 1760000000.0, "ended_at": 1760000000.9
    }

`calls` is positional with `results`; `rendered` is the frozen
message run this turn contributed to the prompt, in the same
`Message` shape the provider receives.

### Fields

`origin` says why the turn began: `first` (the agent's first turn),
`normal`, or `context_cleared` (the first turn after the rendered
history was cleared wholesale -- rendered sequences do not cross
this boundary). Whether the turn ended is carried by `ended_at` and
the delivery channel.

A completed turn carries `death` when that turn ended the agent:
`reason` is the exit reason, `report` the finish report when the
model ended it itself (null for external deaths). A turn cut short
before it commits is discarded: the archive learned nothing of it,
and a kill leaves no death record behind.

`persona` is the epoch marker for the system prompt: the new
persona text on the one turn where the file content changed
before assembly, null on every other turn. A service that keys
state per persona epoch can see exactly where it started.

The `injections` array is empty in the fresh shape: this turn's own
contributions are collected after delivery. The completed turn
carries them, `{service_id, text, ok, started_at, ended_at}`
(`ok=false`: the error text). Your reply comes back in the archive
copy of the same turn. If you need your own past answers while
assembling, keep them yourself: you are stateless to the core, and
persistence is your business, typically a file under your own
directory.

```mermaid
flowchart LR
    subgraph CORE["core"]
        T["Turn n<br/>inbox / injections / delta"]
    end
    T -->|"fresh turn, every turn"| S["your service"]
    S -->|"prompt text"| T
    T -->|"complete turn, once it ends"| S
    S -->|"on turn request"| F["your own state file"]
    F -->|"reload before answering"| S
    style CORE fill:transparent,stroke:#2563eb,stroke-width:2px
```

## Failure semantics

```mermaid
flowchart TD
    R["turn delivers to inject services"] --> OK{"service replies<br/>within timeout?"}
    OK -->|"yes, non-empty"| C["Injection(ok=true)<br/>text rides the prompt"]
    OK -->|"yes, empty"| N["dropped from the record"]
    OK -->|"no / error / timeout"| E["Injection(ok=false)<br/>error text on the record"]
    E --> NEXT["turn proceeds<br/>no retry, no block"]
    C --> NEXT
    N --> NEXT
```

- The hub allows one attempt per delivery, bounded by the
  service's declared read budget (`inject` only) or
  `injection.timeout` (default 2 s).
- A failure or timeout becomes an `Injection` with `ok: false`
  and the error text, recorded in the turn -- the agent sees it.
- An empty reply contributes nothing.
- Services sit outside the critical path of the turn: a dead
  service costs one timeout, then leaves the live set.

## Ground rules

- Loopback only; the core binds `127.0.0.1` and does not
  authenticate services (trusted-machine model).
- Return promptly. If you need longer than the timeout to compute
  a contribution, compute it eagerly (e.g. on heartbeat) and
  serve the ready text on turn requests.
- Everything you contribute is prompt text for the model: keep it
  compact, factual and stable across turns -- it rides the
  context of every turn it appears in.

## The service kit

`lib/nan-service-kit` (`nan_service_kit`) holds the shell every
service shares: reading config, registering and heartbeating,
logging, and the doubles its tests use. A service depends on it as
a path dependency:

    nan-service-kit = { path = "../../../lib/nan-service-kit", editable = true }

What it owns, so you do not write it again:

- **Config** -- subclass `ServiceConfig` with your own keys, then
  `read_config(YourConfig, Path(__file__).parent / "config.yaml")`.
  Defaults are filled by the kit: `service_id` from the directory
  name, `hub_url` from `NAN_INJECTION_PORT` (the core exports its port
  to autostart; a service launched by hand sets it or `hub_url` in the
  file), `gateway_url` 8765, `mode` `inject`, `managed` on, and `timeout`
  (the optional inject read budget; absent means the global default). The
  file wins wherever it says something. `config.home` and `config.logs_dir` are bound to
  the directory the config was read from: logs go under `logs/`, and
  state is whatever you name under `home`.
- **Lifecycle** -- `async with HubLink(config):` registers, heartbeats
  every 5 s, re-registers when the hub answers `{"status": "unknown"}`
  (it forgot you after a restart), re-posts your panel when
  `config.surface` is set, stops the process when the reply carries
  `"shutdown": true`, and unregisters on exit. Every post is
  best effort: an absent hub costs only a warning line.
- **Logging** -- `setup_logging(config)` sends loguru to
  `logs/<service_id>.log` (10 MB, 3 kept). The boot scripts capture
  only what is printed before that, in `logs/<name>.boot.log`, so
  each file has one writer.
- **Tests** -- `StubHub` stands in for the hub and gateway with a
  recorder; `assert_registered`, `assert_turn_text`,
  `assert_turn_ack` state the contract once:

      assert_registered(stub, config)      # what you register, in one shape
      assert_turn_text(client, "hello")   # {"text": <str>} and nothing else

  `system`, `network` and `mcp` each keep a `tests/test_contract.py`
  built exactly this way; copy it.

