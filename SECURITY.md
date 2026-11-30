# Security Policy

## Trust Boundaries

`memoryOs` coordinates local encrypted storage, secret screening, receipt tracking, and loopback HTTP calls to Hindsight and Honcho sidecars.

### Local-Only Network Boundary

`HindsightClient`, `HonchoClient`, and `scripts/honcho_mcp.py` accept only `http://127.0.0.1` and `http://localhost` endpoints, disable proxy environment variables (`trust_env=False`), refuse HTTP redirects, bound response bodies to 1 MiB before JSON parsing, and enforce short request timeouts. `docker-compose.yml` binds every exposed container port to `127.0.0.1`.

### Encryption and Integrity Verification

`memoryOs/encryptedJournal.py` encrypts every journal record with AES-256-GCM using a 32-byte key retrieved from macOS Keychain or an injected key provider, chains each envelope to the previous SHA-256 hash, and verifies record count and chain head against a separate owner-only head file in `~/.local/state/memoryOs/`. Journal locations are resolved from a fixed table (`local`, `external`, `externalCopy`) so environment variables cannot redirect writes to arbitrary paths.

### Secret Quarantine and Approval Gates

`memoryOs/contentFilter.py` scans every submitted turn for API keys, private key headers, tokens, high-entropy credentials, and blocked attachments before writing to the encrypted journal or calling any backend. Quarantined turns never reach the journal or memory services.

Standing doctrine promotions (`rule` and `preference` classes) enter the receipt store as `confirmation_required` and wait for explicit owner approval through single-use confirmation tokens issued by `scripts/confirmationTokens.py` or the loopback review UI (`scripts/reviewDoctrineCandidates.py`). Neither approval nor rejection is exposed over MCP.

### Content-Free Logs and Receipts

`ReceiptStore` (`memoryOs/receiptStore.py`), CLI write outputs, and capture hooks emit opaque `turn:{sha256(...)}` keys, status values, and counts while keeping raw conversation text inside the encrypted journal.

## Reporting a Vulnerability

Report security issues privately through GitHub Security Advisories on this repository. Include reproduction steps, OS and Python versions, and sanitized command output.
