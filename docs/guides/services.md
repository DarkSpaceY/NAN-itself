# Configure services

Six services ship in `workspace/services/`. They are plain local
processes: each serves a small HTTP API on a fixed port, several register
with the injection hub and contribute text to every turn, and the agent
reaches the rest through a CLI on its `PATH`.

Most of them start from the configuration committed in the checkout.
`attach` copies its template on first start but needs an API key before
it can answer, `segv` needs local models, and `mcp`'s search child should
be pointed at your proxy. This page covers the first run, how to start a
service by itself, and where to look when one does not come up.

## The six services

| Service | Port | Config | Before it can serve |
|---|---|---|---|
| `system` | 9001 | committed | nothing |
| `network` | 9002 | committed | nothing |
| `plan` | 9003 | committed | nothing |
| `segv` | 9004 | committed | Ollama with two models |
| `mcp` | 9005 | committed | first-start downloads (`npx`/`uvx`, browser) |
| `attach` | 9006 | template only | an API key |

`system`, `network` and `plan` register with the hub as injectors and are
asked for text on every turn. `segv` archives every turn and injects the
block that opens a context epoch. `mcp` injects a pointer to its CLI when
the context has been cleared. `attach` is pull-only: it never registers
and nothing is added to a turn.

## Before the first start

### attach: fill in the API key

`workspace/services/attach/config.yaml` is git-ignored because it holds an
API key. On first start the service copies `config.yaml.example` to
`config.yaml` and logs a warning, so the process comes up on template
values; edit the copy and restart it:

    cd workspace/services/attach

    capabilities:
      text:
        model: "deepseek-flash"
        base_url: "https://api.deepseek.com"
        api_key: ""             # template value; fill it in

A capability counts as configured when `model` and `base_url` are both
set; with either blank, a request for it returns
`capability_unavailable` instead of falling back to the other endpoint,
and an empty `api_key` is not treated as "off" -- the request simply
fails upstream. The `image` capability is optional and stays off while
its model is blank.

### segv: local models

`segv` needs Ollama on `127.0.0.1:11434` with two small models:

    ollama pull qwen3.5:4b-mlx      # the shipped config uses the MLX build
    ollama pull embeddinggemma:300m

The reranker (`BAAI/bge-reranker-base`) runs in-process and its weights
are fetched from Hugging Face on first use. The `-mlx` suffix on
`qwen3.5:4b-mlx` marks an Apple-Silicon build; on Linux and Intel Macs
pull the official non-MLX tag instead and point `fact.slm.model` at it:

    ollama pull qwen3.5:4b

`embeddinggemma:300m` is platform-neutral, so `fact.embed` needs no
change. Without these models `segv` cannot serve memory; the rest of the
runtime still works.

### mcp: downloads and the search settings

The MCP gateway spawns its child servers with `npx`/`uvx`, so the first
start downloads packages, and Playwright downloads a browser into the
service cache. That is expected to take a while.

The `search` child reads `servers/search/searxng-settings.yaml`, which is
git-ignored; without it the server falls back to the committed
`.example` file. In the example the outbound proxy block is commented
out: uncomment it (or write your own settings) where the engines are only
reachable through a proxy, then copy it into place:

    cd workspace/services/mcp/servers/search
    cp searxng-settings.example.yaml searxng-settings.yaml

## Start, stop, and run one service

Both boot scripts run once at startup, after the injection hub is
serving: `builtin/autostart.sh` outside the sandbox and
`workspace/autostart.sh` inside it. The latter starts the six services
through a `launch` helper, which runs
`uv run --project <dir> python <dir>/main.py` in the background and
appends its startup output to `<dir>/logs/<name>.boot.log`. The core
keeps the script's process group and stops everything it started when the
core exits, so a normal shutdown releases the ports.

To run one service by itself, name the hub port it should register with
(`attach` is the exception: it never registers, so it needs neither):

    cd workspace/services/plan
    NAN_INJECTION_PORT=8901 uv run python main.py

To stop it, interrupt that process; to stop all of them, close NAN.

## Check that a service came up

Every service exposes `GET /health`:

    curl -s http://127.0.0.1:9001/health
    {"status":"ok","service_id":"system"}

    lsof -nP -iTCP:9004 -sTCP:LISTEN    # someone holds the port

For the MCP gateway, the catalog is the check:

    mcp list                             # connected, pending, unavailable

A service that failed to start does not block the core: NAN boots, the
window opens, and the missing piece is simply absent. That is why the
logs below matter.

## Logs and common failures

Launched by the autostart script, each service writes two files under
`workspace/services/<name>/logs/`:

| File | Contents |
|---|---|
| `<name>.boot.log` | everything printed before the service's own logger takes over: `uv` failures, import errors, a `uvicorn` bind error |
| `<service_id>.log` | the service's own rotating log (the id matches the directory name for all six) |

`workspace/logs/autostart.log` records what the launcher did —
`launched <name> (pid N)` or `missing service dir`.

Common shapes:

- **Port already in use.** Another copy is still running, usually a
  previous NAN that did not exit. The boot log shows
  `[Errno 48] address already in use`; find the holder with
  `lsof -nP -iTCP:<port> -sTCP:LISTEN`.
- **Missing `config.yaml`.** `attach` recovers by copying its example,
  which leaves the API key empty; the boot log shows the warning and the
  file appears next to it. A service whose example is missing too stops
  with a `FileNotFoundError` traceback.
- **A Python MCP child dies immediately.** `mcp list` reports it under
  `unavailable` with `Connection closed`, and the real cause is a
  traceback in `mcp.log` / `mcp.boot.log`. One known cause is a socks
  proxy in the environment (`all_proxy=socks5://…`) while the child's
  dependencies lack a SOCKS implementation: give the child the dependency
  (`httpx[socks]`, which the shipped `search` server now declares) or drop
  the proxy for it.

## Adding a service

A service is one uv project: `workspace/services/<name>/main.py`,
`pyproject.toml`, `config.yaml`, `tests/`, and a `logs/` directory it
creates at runtime. To start it with the core, add one line to
`workspace/autostart.sh`:

    launch "$NAN_WORKSPACE/services/<name>"

The service contract — registration, heartbeats, the turn JSON, failure
semantics — is in [injection services](../reference/injection-service.md).
