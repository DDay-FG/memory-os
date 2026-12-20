# memoryOs

`memoryOs` is a local, privacy-preserving memory gateway and sidecar starter stack for coding agents. It pairs an AES-256-GCM hash-chained journal, a SQLite lease-fenced receipt store, a secret-quarantining content filter, and stdio MCP recall surfaces in front of local Hindsight and Honcho services.

## Architecture

```mermaid
flowchart LR
  Agents["Agent Sessions (Claude Code, Codex, Antigravity, Grok)"] --> Filter["ContentFilter (secret quarantine)"]
  Filter -->|"accepted"| Journal["EncryptedJournal (AES-256-GCM + SHA-256 chain)"]
  Filter -->|"quarantined"| Drop["Blocked (receipt only)"]
  Journal --> Receipts[("ReceiptStore (SQLite WAL + stage leases)")]
  Receipts --> Hindsight["Hindsight (:8888, world/experiences/doctrine)"]
  Receipts --> Queue["Doctrine Approval Queue (confirmation_required)"]
  Queue --> Review["reviewDoctrineCandidates.py (loopback UI + one-use token)"]
  Receipts --> Honcho["Honcho (:8000, optional authenticated capture)"]
  Hindsight --> Recall["memoryGatewayMcp.py / hindsightMcpBridge.py"]
  Honcho --> Recall
```

## Components

| Path | Role |
| --- | --- |
| `memoryOs/memoryGateway.py` | Coordinates filtering, encrypted journal appends, SQLite stage leases with fencing tokens, bounded concurrent recall, decision corrections, and exact-or-bounded forget receipts. |
| `memoryOs/encryptedJournal.py` | Append-only AES-256-GCM JSONL journal with hash-chain verification, detached head store in `~/.local/state/memoryOs/`, per-purpose key IDs, and fixed named locations (`local`, `external`, `externalCopy`). |
| `memoryOs/contentFilter.py` | Detects API tokens, private keys, bearer credentials, high-entropy secrets, and disallowed payloads before any persistence or backend call. |
| `memoryOs/receiptStore.py` | SQLite WAL receipt ledger with content-free opaque keys (`turn:{sha256}`), stage leases, fencing tokens, and doctrine approval state transitions. |
| `memoryOs/hindsightMcpBridge.py` | Standard-library stdio-to-Streamable-HTTP MCP bridge for Hindsight with per-request token loading and redirect rejection. |
| `memoryOs/sessionStartContext.py` | SessionStart hook helper that injects a bounded memory summary and conversation-excerpt recall instructions without blocking agent startup. |
| `memoryOs/preCompactInstructions.py` | Zero-connection PreCompact hook command that emits topic-preserving compaction instructions so early session subjects survive context compaction. |
| `memoryOs/*Capture.py` | Forward-only capture parsers (`timerCapture.py`, `codexCapture.py`, `antigravityCapture.py`, `grokCapture.py`, `grokBotCapture.py`) with prompt authorship filtering (separating human prompts from inter-agent messages) and an encrypted retry spool (`captureSpool.py`). |
| `scripts/correctCaptureLabels.py` | Dry-run-by-default repair tool for relabeling captured documents after authorship-attribution fixes. |
| `memoryOs/adjudication.py`, `memoryOs/training*.py` | Human adjudication, encrypted split export, model snapshot manifest hashing, and bounded MLX/CUDA write-policy training runners. |
| `scripts/correctDecision.py` | Retains an owner correction into Hindsight, marks superseded memories cleanly, and triggers summary refresh. |
| `scripts/memoryGateway.py`, `scripts/memoryGatewayMcp.py`, `scripts/honcho_mcp.py` | CLI coordinator, FastMCP stdio server, and local Honcho recall server. |
| `scripts/reviewDoctrineCandidates.py`, `scripts/confirmationTokens.py` | Loopback review UI and single-use owner confirmation tokens for promoting queued doctrine rules. |
| `scripts/recallChecks.py`, `scripts/connectionChecks.py`, `scripts/sessionSummaryModel.py` | Recall regression runner (configured by `deploy/recallChecks/checks.toml`), connectivity checks, and summary refresh tooling. |
| `docker-compose.yml`, `honcho-config.toml` | Local-only Compose topology for Hindsight, Honcho API/deriver, pgvector, and Redis backed by host Ollama (`gemma3:12b` and `nomic-embed-text`). |

## Quickstart

Requires Python 3.12+ for the gateway package and test suite. Running the optional local sidecars requires Docker Compose and host Ollama with `gemma3:12b` and `nomic-embed-text`.

Install editable with development tools and run the full offline unit test suite:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
```

Copy the environment template before wiring live sidecars:

```sh
cp .env.example .env
```

To run the Compose sidecars locally, pull `gemma3:12b` and `nomic-embed-text` in Ollama, clone upstream Honcho into `./vendor/honcho` if you want the Honcho API/deriver containers (kept out of this MIT repository because Honcho is AGPL-licensed), and start the stack:

```sh
ollama pull gemma3:12b
ollama pull nomic-embed-text
docker compose up -d
docker compose ps
```

## Core Gateway Commands

Every write command prints a content-free receipt and keeps turn text out of standard output:

```sh
# Filter and record one completed turn
.venv/bin/python scripts/memoryGateway.py remember completedTurn.json

# Recall separate bounded Hindsight and Honcho sections
printf '%s\n' '{"query":"Which package manager is preferred?"}' \
  | .venv/bin/python scripts/memoryGateway.py recall -

# Correct an outdated decision in Hindsight
.venv/bin/python scripts/correctDecision.py --help

# Inspect or review queued doctrine candidates on loopback
.venv/bin/python scripts/reviewDoctrineCandidates.py status

# Start the stdio FastMCP gateway server
.venv/bin/python scripts/memoryGatewayMcp.py
```

## Configuration

All environment variables are listed in [.env.example](.env.example):

| Variable | Default | Purpose |
| --- | --- | --- |
| `MEMORY_OS_HINDSIGHT_URL` | `http://127.0.0.1:8888` | Loopback Hindsight REST base URL. |
| `MEMORY_OS_HONCHO_URL` | `http://127.0.0.1:8000/v3` | Loopback Honcho v3 API base URL. |
| `MEMORY_OS_HONCHO_WORKSPACE` | `default` | Honcho workspace identifier. |
| `MEMORY_OS_USER_PEER` | `owner` | Honcho peer identifier for the human user. |
| `MEMORY_OS_JOURNAL_LOCATION` | `local` | Fixed journal location (`local`, `external`, or `externalCopy`). |
| `MEMORY_OS_HINDSIGHT_TOKEN` | empty | Optional bearer token for Hindsight. |
| `MEMORY_OS_HONCHO_TOKEN` | empty | Optional bearer token for Honcho (required when `MEMORY_OS_HONCHO_CAPTURE=1`). |
| `MEMORY_OS_HONCHO_CAPTURE` | `0` | Set to `1` with a non-empty token to allow direct Honcho turn capture. |

## Design Guarantees

Sidecar memory is advisory and stays off the agent critical path; an outage returns structured per-service errors so agent sessions continue without blocking. Accepted turns require strict schema fields (`turnId`, `sessionId`, `project`, `agentPeer`, `userText`, `assistantText`, `completedAt`) and reject extra fields, raw tool output, attachments, and unknown peers.

Encrypted journal reads enforce hard limits (256 MiB file cap, 1 MiB line cap, 100,000 records, 512 KiB decrypted record cap) and fail closed on truncated lines, broken hash chains, or head-file mismatches. `forget` records a tombstone, requests deterministic Hindsight document deletion when promoted, purges the encrypted journal record, and marks Honcho as `unsupported_exactly` so receipts stay honest about what was removed.

## License

MIT. See [LICENSE](LICENSE).
