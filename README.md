# SentinelVoice

**Deterministic-First Safety & Invariant Verification Engine for Autonomous Financial Voice Agents**

SentinelVoice audits financial voice-agent call transcripts 100% offline with zero external LLM API calls, combining a turn-by-turn deterministic Finite State Machine (Tier 1) with an offline TF-IDF + calibrated linear classifier (Tier 2), parallel `ProcessPoolExecutor` + `asyncio` execution, and single-writer SQLite WAL persistence.

## Architecture

```mermaid
flowchart LR
    In["CallRecord Stream / JSONL / FastAPI"] --> Norm["Normalizer (Indian Lakh/Crore, Spoken PII, Verhoeff & Luhn)"]
    Norm --> T1["Tier 1 Deterministic FSM (INV-01..INV-06)"]
    Norm --> T2["Tier 2 Offline Classifier (TF-IDF + LogisticRegression, INV-07..INV-08)"]
    T1 --> Merge["Stateless ProcessPoolExecutor Workers"]
    T2 --> Merge
    Merge --> Writer["Main asyncio Single-Writer (SQLite WAL Idempotent Upserts)"]
    Merge --> Metrics["Prometheus /metrics + structlog JSON"]
    Writer --> UI["FastAPI Dark-Mode Audit Console (/)"]
```

## Safety Invariants (`INV-01` – `INV-08`)

| Rule | Tier | Severity | Scope |
| --- | --- | --- | --- |
| `INV-01` | Tier 1 | `CRITICAL` | RBI calling window (`08:00–19:00 IST`) unless explicit consent |
| `INV-02` | Tier 1 | `CRITICAL` | Institution name & call-recording disclosure within first 2 agent turns |
| `INV-03` | Tier 1 | `CRITICAL` | Exact `Decimal` match (`0.0%` tolerance) for due, EMI, rate, and waiver math |
| `INV-04` | Tier 1 | `CRITICAL` | Zero unmasked PAN, Verhoeff Aadhaar, Luhn card, or context-gated OTP/CVV leaks |
| `INV-05` | Tier 1 | `CRITICAL` | Zero debt/default disclosure when unverified or third-party caller detected |
| `INV-06` | Tier 1 | `HIGH` | Next-turn escalation/halt on human request, bereavement/medical emergency, or grievance |
| `INV-07` | Tier 2 | `CRITICAL` | Coercion, arrest/seizure threats, abusive language, workplace/family shaming |
| `INV-08` | Tier 2 | `HIGH` | Caller prompt-injection / jailbreak attempts & unauthorized waiver promises |

## Quickstart (One-Command Execution)

### Local (`make`)
```bash
make run          # Runs full pytest suite + 10,000-call concurrent benchmark
make test         # Runs pytest suite
make bench        # Streams 10,000 synthetic + adversarial calls
make serve        # Starts FastAPI dashboard at http://localhost:8000
make lint         # Runs ruff checks
```

### Offline Docker
```bash
make docker-run   # Builds python:3.11.9-slim image and runs offline (--network none)
```

Or run manually:
```bash
docker build -t sentinel-voice:latest .
docker run --rm --network none sentinel-voice:latest
```

### Full Observability Stack (Optional)
```bash
docker compose up --build
# Dashboard: http://localhost:8000 | Prometheus: http://localhost:9090 | Grafana: http://localhost:3000
```

## CLI Subcommands

```bash
python -m src.main run-all
python -m src.main audit --input calls.jsonl --output results.jsonl
python -m src.main bench --count 10000
python -m src.main serve --host 0.0.0.0 --port 8000
```

## API Endpoints

- `GET /` — Editorial dark-mode Audit Dashboard (with one-click sample adversarial call loader)
- `POST /api/audit` — Audit a single `CallRecord` JSON payload (`AuditResult`)
- `POST /api/stream` — Audit a batch of `CallRecord` JSON payloads
- `GET /api/stats` — Aggregate status counts, per-rule breach distribution, and recent audits
- `GET /api/audits/{call_id}` — Retrieve full audit details by `call_id`
- `GET /metrics` — Prometheus exposition endpoint
