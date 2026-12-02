# Get started

This is the shared path: the same steps whether you only run NAN or you
also work on the code. Diagrams use [Mermaid](https://mermaid.js.org/);
GitHub renders them inline, VS Code needs the Markdown Preview Mermaid
Support extension.

## Prerequisites

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- An LLM endpoint: any OpenAI-compatible API or the Anthropic API
  (a local llama.cpp/vLLM server works -- see `llm.base_url` in
  the configuration reference)
- macOS or Linux. On Windows, run NAN inside
  [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install): it
  executes the agent's commands in an OS-level sandbox (sandbox-exec on
  macOS, bubblewrap on Linux), and the rest of the runtime (bash boot
  scripts, POSIX paths, the shell-first tooling) builds on that same
  Unix foundation, which WSL2 supplies.
- Node.js 18+ (npm): the desktop window is an Electron shell, and
  the renderer is built with Vite.

## Install

One-liner for macOS or Linux: installs uv if missing, clones to
`~/nan` (override with `NAN_HOME`), syncs dependencies, installs the
desktop shell, builds the renderer, and creates `config/nan.yaml` from
the template. Run inside a checkout, it prepares that tree instead of
cloning:

    curl -fsSL https://raw.githubusercontent.com/DarkSpaceY/NAN-itself/main/scripts/install.sh | sh

Or install manually. Sync the python dependencies:

    uv sync

Install the desktop shell and build the renderer:

    cd electron && npm install && npm run build

## Configure

All configuration lives in one file: `config/nan.yaml`. It is
git-ignored because it holds your key. `scripts/install.sh` creates it
from the template; on a manual install, copy it yourself:

    cp config/nan.yaml.example config/nan.yaml

The minimum you must fill in is the active model:

    llm:
      provider: openai          # "openai" | "anthropic"
      base_url: ""              # empty = provider default endpoint
      api_key: ""
      model: ""

The persona file (`nan/persona.md` by default) is required at
startup. Edit it to define who the agent is; it is re-read every
turn, and the sandbox keeps the package read-only for the agent.

## Configure services

Six services ship with the checkout under `workspace/services/`; they
supply prompt contributions, external tools and durable memory. Most run
from the committed configuration; `attach` needs an API key and `segv`
wants local models. [Configure services](guides/services.md) covers the
first run of each one, the ports they take, and where their logs land.

## Run

    uv run nan                  # or: uv run python -m nan.app

What starts:

- the agent loop (the root agent starts it; each agent runs
  event-driven by default, or self-rotating with
  `agent.autonomous_interval > 0`)
- the gateway on `http://127.0.0.1:8765`, serving
  `electron/renderer/dist` and the WebSocket the window uses
- the desktop window (Electron) once the gateway is bound; closing
  the window stops the core
- the injection registry on `127.0.0.1:8901`
- the autostart scripts, if enabled and present: `builtin/autostart.sh`
  (user-owned, unsandboxed) and `workspace/autostart.sh` (agent-writable,
  sandboxed); the core stops what they start when it exits

Both ports are fixed: if either is taken, NAN exits instead of choosing
another.

```mermaid
flowchart LR
    subgraph PROC["core process"]
        ROOT["root agent<br/>(turn loop)"]
        GW["gateway<br/>:8765"]
        HUB["injection registry<br/>:8901"]
        AUTO["autostart scripts"]
    end
    WINDOW["desktop window<br/>(Electron)"] <-->|"HTTP + WebSocket"| GW
    GW -->|"user input"| ROOT
    ROOT -->|"events (sink)"| GW
    SVC["services"] -->|"register / heartbeat"| HUB
    HUB -->|"turn contributions"| ROOT
    ROOT -->|"shell"| SBX["sandboxed commands"]
    AUTO -.->|"launched once at boot"| SVC
    style PROC fill:transparent,stroke:#2563eb,stroke-width:2px
```

Talk to the agent in the window. Input goes to the root agent's
inbox; its replies and subagent output stream into the UI.

## First tools

The agent reaches the outside world through `shell`. Tools and
skills are plain files under `builtin/` (read-only) and
`workspace/` (agent-writable); the agent invokes them with ordinary
shell commands inside the execution sandbox. An executable script in
`workspace/bin/` is callable by bare name on the next shell call.

## Where to go next

- **Use NAN**: [Configure services](guides/services.md) for the six
  shipped services, [configuration reference](reference/config.md) for
  every key in `config/nan.yaml`.
- **Extend it**: [injection services](reference/injection-service.md)
  for the service contract, [protocol](reference/protocol.md) for the
  HTTP and WebSocket contracts.
- **Work on the code**: [architecture](explanation/architecture.md),
  [principles](explanation/principles.md),
  [developing](development/develop.md), and
  [CONTRIBUTING](../CONTRIBUTING.md).
