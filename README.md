<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/nan-title-dark.png">
    <img src="docs/assets/nan-title.png" alt="NAN-itself">
  </picture>
</p>

<div align="center">

# NAN-itself

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![CI](https://github.com/DarkSpaceY/NAN-itself/actions/workflows/ci.yml/badge.svg)](https://github.com/DarkSpaceY/NAN-itself/actions/workflows/ci.yml)
[![Repo size](https://img.shields.io/github/repo-size/DarkSpaceY/NAN-itself)](https://github.com/DarkSpaceY/NAN-itself)

**NAN is a local-first, self-extending agent.**

</div>

It runs on your machine and can connect to a local model or a frontier API.
During operation, it can acquire new capabilities on demand: install a CLI into its sandbox, write a skill file, connect a service.
Capabilities are files, and NAN uses capabilities through the shell.

> **NAN-itself is in early development.** Interfaces may change without notice.

<p align="center">
  <img src="docs/assets/desktop.png" alt="The desktop UI: a request to the root agent, shell calls that list and read the verb modules, and a spawn that hands half the reading to a subagent" width="860">
</p>

## Looking for collaborators

NAN is early and developed in the open. The project is looking for people
to build it with, especially:

- **Core runtime** — turn loop, agent lifecycle, sandbox and recovery (`nan/`).
- **Desktop** — the Electron shell and the React renderer (`electron/`).
- **Services** — injection services, SEGV and MCP integration
  (`workspace/services/`, `lib/nan-service-kit/`).
- **Docs and cross-platform testing** — Linux/WSL2 setup reports, and docs
  that no longer match the code, are both real tasks.

[CONTRIBUTING.md](CONTRIBUTING.md) covers setup, the development loop and
the known rough edges. If you want to help, open an issue introducing
yourself and what you would like to work on; early contributors get to
shape the design.

## Quick start

> **Windows users**: install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install)
> and run NAN inside it. NAN targets macOS and Linux: it executes
> the agent's shell commands inside an OS-level sandbox (sandbox-exec
> on macOS, bubblewrap on Linux), and the rest of the runtime (bash
> boot scripts, POSIX paths, the shell-first tooling) builds on that
> same Unix foundation. WSL2 supplies that isolation on Windows;
> inside it everything works as on Linux.

    uv sync

Copy the config template -- the resulting `config/nan.yaml` is
git-ignored because it holds your key -- then fill in the active model
(any OpenAI-compatible or Anthropic endpoint works):

    cp config/nan.yaml.example config/nan.yaml

    llm:
      provider: openai
      api_key: ""
      model: ""

Build the desktop UI (from the repo root):

    cd electron && npm install && npm run build && cd ..

Run:

    uv run nan

The NAN window opens once the gateway is up. The gateway keeps
listening on `http://127.0.0.1:8765` for services; the window loads
the renderer served from the same process. Talk to the root agent; it
can spawn subagents, run shell commands in its sandboxed workspace,
and hold conversations across turns. Closing the window stops the core.

## How it works

<p align="center">
  <img src="docs/assets/architecture.png" alt="NAN-itself architecture: one agent core, spawned subagents, injection services, gateway and sandboxed shell" width="840">
</p>

- **One agent = one asyncio task.** A turn starts on inbox
  input, on the configured interval, or again after a turn that
  called verbs; messages queue at turn boundaries.
- **Parent and children.** A spawned child is held by its parent:
  `send` messages down, `kill` it. A child belongs to its spawner,
  so when an agent dies everything under it dies with it.
- **Injection services.** Prompt contributions come from
  independent local processes over a small HTTP protocol.
- **Shell-first.** Tools and skills are plain files; the agent
  reaches them with shell commands inside the sandbox.
- **The turn is the record.** Every turn keeps what it drained,
  collected, observed and replied; rendered history freezes and
  is add-only, keeping the prompt prefix cache-friendly.

## Documentation

| Document | Contents |
|---|---|
| [Get started](docs/for-users/get-started.md) | Install, configure, run |
| [Configuration](docs/for-users/configuration.md) | Every key in `config/nan.yaml` |
| [Security model](SECURITY.md) | Trust model, entry guard, sandbox |
| [Injection services](docs/for-service-authors/injection-service.md) | Write a prompt-contributor service |
| [Architecture](docs/for-contributors/architecture.md) | How the core is built |
| [Principles](docs/for-contributors/principles.md) | The design rules |
| [Frontend protocol](docs/for-contributors/frontend-protocol.md) | The event stream contract |
| [Backend protocol](docs/for-contributors/protocol.md) | HTTP/WS contracts for services and snapshots |
| [Developing](docs/for-contributors/develop.md) | Test, lint, type-check |
| [Contributing](CONTRIBUTING.md) | Set up, pick a task, open a PR |

## Repository layout

    nan/          the core runtime package
    lib/          nan-service-kit, the shared library services run on
    builtin/      user-owned resources: skills, services/, autostart.sh
    workspace/    agent-writable territory: services/, autostart.sh
    config/       nan.yaml, the configuration file
    electron/     the desktop shell; renderer built to electron/renderer/dist
    scripts/      install.sh
    tests/        the core pytest suite, one directory per feature
    docs/         this documentation
    snapshots/    per-agent recovery state, written at runtime
    dist/         build output (`uv build`)

## Roadmap

The project grows through three stages, and it sits between the
first two.

- **Self-extending — the agent extends its own runtime
  boundary.** It gains capability by writing into `workspace/`: a
  script, a skill, a service. The addition joins the running system
  without a code change or a restart, and `nan/` and `builtin/`
  stay read-only while the runtime surface grows.
- **Continuously autonomous — the agent runs continuously, keeps
  state, memory and runtime capability over time, and explores
  strategies for itself.** The loop takes turns on an interval,
  continues after a turn that called verbs, runs spawned children
  in parallel, and pauses / resumes on request. Persistence is in
  place: per-agent snapshots are restored at boot, SEGV keeps a
  durable archive of completed turns, and the services under
  `workspace/services/` are relaunched by `workspace/autostart.sh`.
  What the stage still needs is long-horizon exploration the agent
  directs itself.
- **Self-evolving — the agent iterates on its own runtime through
  comparative experiments and numeric observation.** It runs trials,
  reads the numbers, compares outcomes, and revises the runtime from
  what they show.

## License

Apache-2.0. See [LICENSE](LICENSE).
