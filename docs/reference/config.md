# Configuration

Configuration lives in `config/nan.yaml`, read at startup into one
`Settings` instance that the composition root hands to every
component; restart the core after editing it. The gateway and injection
ports are fixed: when either is taken at boot, NAN exits instead of
choosing another. The file is git-ignored
(it holds your key);
`config/nan.yaml.example` is the committed template, and a fresh
checkout starts by copying it. NAN itself reads this file; the
provider SDKs may fall back to their own env vars when
`api_key`/`base_url` are empty.

The six services under `workspace/services/` keep their own `config.yaml`
next to their code. [Configure services](../guides/services.md) covers
those files, what each service needs before it can serve, and how to see
whether it came up.

## llm

| Key | Default | Meaning |
|-----|---------|---------|
| `provider` | `"openai"` | Protocol: `"openai"` or `"anthropic"` (anything else fails at load) |
| `base_url` | `""` | Endpoint URL; empty = provider default |
| `api_key` | `""` | Empty = SDK default behavior |
| `model` | `""` | Model name sent to the endpoint |
| `max_tokens` | `8192` | Anthropic output cap; an active `thinking_budget` is clamped below it |
| `thinking` | `true` | Capture model reasoning and replay it verbatim in history (strict prefix cache) |
| `thinking_budget` | `4096` | Anthropic extended-thinking budget; `0` = do not send the native thinking request |
| `timeout` | `120.0` | Per-request timeout (seconds) |
| `max_retries` | `2` | SDK-level retry count |
| `proxy` | `""` | `""`: direct connection, ignoring environment proxies. `"env"`: inherit proxies from the environment. Any other value: that proxy URL |

Example -- a local 27B model behind llama.cpp:

    llm:
      provider: openai            # OpenAI-compatible protocol
      base_url: http://127.0.0.1:8080/v1
      model: qwen-27b
      api_key: none

## agent

| Key | Default | Meaning |
|-----|---------|---------|
| `autonomous_interval` | `0.0` | `>0`: each agent starts a spontaneous turn every N seconds, while inbox input or a verb result still opens one immediately (the cadence then restarts); `<=0`: event-driven -- a turn starts on inbox input, and a turn that called verbs runs again so the model can read the results |
| `prompt_token_limit` | `204800` | Prompt-size cap in tokens (200K), as reported by the provider for the previous call (system prompt, verb definitions, history and observation). Above it, the whole history is cleared and a new context epoch starts. Keep it below the model's window: the next prompt also carries that turn's reply and verb results |
| `shell_timeout` | `30.0` | `shell` inline wait; on expiry the command keeps running as a background job. The model cannot change it |
| `shell_output_limit` | `20000` | `shell` verb output truncation size (head + tail kept, middle elided) |
| `job_log_limit` | `8388608` | Per-job log cap in bytes; past it the log stops growing (a truncation marker is appended) while the pty keeps draining |
| `backoff` | `[1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0]` | Model-call retry ladder (seconds); a retryable failure re-runs the same model call after each delay, and running out parks the turn (root) or ends the agent (child) |
| `max_depth` | `3` | Spawn depth limit; `-1` = unlimited |
| `max_children` | `5` | Per-agent children limit; `-1` = unlimited |

## sandbox

| Key | Default | Meaning |
|-----|---------|---------|
| `required` | `true` | `true`: refuse to start when no sandbox tool exists; `false`: run unwrapped with a warning |
| `deny` | `[]`; the template ships a set | Command-level refusal list: `{pattern, reason}` entries checked before the OS sandbox wraps the command |

The rules come from `deny` in this file, and the example template starts
with a set covering the common destructive shapes. Leave the key out and
no rule is checked. Patterns are Python regexes searched in the raw command
text, case-sensitively. A hit is returned to the model as the `shell`
result together with the rule's `reason`, and the command does not run.
Treat the list as a guard against obvious destructive shapes: quoting,
variable indirection, `eval` and base64 can walk around it, and the OS
sandbox remains the limit on what a command can touch.

## injection

The registry that external prompt-contributor services talk to.

| Key | Default | Meaning |
|-----|---------|---------|
| `host` | `127.0.0.1` | Registry listen address |
| `port` | `8901` | Registry port |
| `timeout` | `2.0` | Default per-service delivery timeout; an `inject` service may declare a longer read budget (`0.1`-`600`) at registration |
| `heartbeat_ttl` | `15.0` | A service silent longer than this is evicted from the live set |

## gateway

| Key | Default | Meaning |
|-----|---------|---------|
| `host` | `127.0.0.1` | Listen address |
| `port` | `8765` | HTTP + WebSocket port |
| `surface_ttl` | `30.0` | Seconds without a panel re-declaration before the window is dropped |
| `dedup_cache_size` | `256` | Inbound mid dedup cache entries (when full, the oldest half is evicted) |

## autostart

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | Run both boot scripts once: `builtin/autostart.sh` (user-owned, outside the sandbox) and `workspace/autostart.sh` (agent-writable, inside the sandbox) |

Both scripts are launched once at boot. The core keeps each script's
process group and stops it on exit, so the services started there
stop with the core and release their ports for the next boot. A
failure in either script does not block the core.

## Paths

Paths are fixed in `nan.config.Paths`.

| Key | Value | Meaning |
|-----|---------|---------|
| `paths.workspace` | `<repo>/workspace` | The agents' writable territory |
| `paths.builtin` | `<repo>/builtin` | Read-only resource root (tools/skills as plain files) |
| `paths.snapshots` | `<repo>/snapshots` | Per-agent recovery snapshots; kept outside the sandbox so a command cannot erase them |
| `paths.package` | `<repo>/nan` | The package root (read-only to agents) |
| `paths.persona` | `<repo>/nan/persona.md` | The global persona, re-read every turn |
| `paths.electron` | `<repo>/electron` | The desktop shell package |
| `paths.frontend` | `<repo>/electron/renderer/dist` | The built renderer served by the gateway |
| `paths.autostart` | `<repo>/builtin/autostart.sh` | Boot script, owned by the user (unsandboxed) |
| `paths.agent_autostart` | `<repo>/workspace/autostart.sh` | Boot script, writable by agents (sandboxed) |
| `paths.config` | `<repo>/config/nan.yaml` | This file |
