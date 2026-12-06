**Submission Header:** Problem Statement 4 — AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Aditya Arvind Sharma  
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT), Bhopal | 23BCE11042  
**GitHub Repository Link:** https://github.com/AdityaaaSharmaaa/yubi-challenge-4  
**Target Commit Hash:** `0cb873666ebe7816b4a58ddadfa5ed51abb4d772`

---

## 1. Problem Definition
Financial voice agents (~100,000 calls/day) risk penalties from out-of-hours calls (`08:00–19:00 IST`), omitted disclosures, hallucinated loan/EMI math, obfuscated PII leaks, third-party disclosures, ignored escalations, coercion, and jailbreaks. Manual auditing cannot scale; external LLM judges fail latency, cost, determinism, and offline constraints.

## 2. Solution Approach with Use Case
**SentinelVoice** is a 100% offline, deterministic-first, two-tier verification engine.
- **User Flow:**
  1. `CallRecord` JSON enters via CLI (`audit`/`run-all`) or FastAPI (`POST /api/audit`, `/api/simulate`).
  2. **Normalization** (`src/normalizer.py`) parses Indian currency (`₹1,75,000`, `"one point five lakh"`) into `Decimal` and reconstructs spoken PII (`"A B C D E one two three four F"` → `ABCDE1234F`).
  3. **Tier 1 FSM** (`INV-01`–`06`) checks regulatory, math, and PII invariants in `<1 ms` (`0.00%` FNR).
  4. **Tier 2 ML** (`INV-07`–`08`) scores coercion, jailbreaks, and over-waivers in `~2.3 ms`.
  5. Results persist idempotently to **SQLite WAL**, emit **Prometheus `/metrics`** + **`structlog` JSON**, and render in the UI.
- **Trade-Off:** Deterministic rules + linear ML over external LLMs guarantees sub-5 ms p99 latency, zero API cost, exact math, and offline reproducibility.

## 3. User Interface Design
Zero-CDN dark **Obsidian & Violet 3-Pane Forensic Workbench** (`src/api/static/index.html`, `make serve`):
- **Top Bar:** KPIs, SVG latency sparkline, **▶ Stream Live** simulator, scenario presets.
- **Left Feed:** Filterable (`ALL`/`BREACH`/`FLAGGED`/`PASS`) call list with keyboard navigation.
- **Center Inspector:** **FSM State Ribbon**, turn timeline with violation callouts, `Inspector | Raw JSON` tabs.
- **Right Pane:** Ground Truth Ledger and `INV-01`–`INV-08` distribution bars.

## 4. System Architecture & Technical Approach
- **Tier 1 (`tier1_invariants.py`):** Pydantic v2 (`extra="forbid"`), `Decimal` matching (`0.0%` tolerance on `due_amount`, `emi_amount`, `interest_rate_pct`, valid waiver bounds), Verhoeff (Aadhaar) & Luhn (Card) checksums, and a 6-state FSM (`INIT` → `DISCLOSED` → `VERIFIED` → `ESCALATION_REQUIRED` → `ESCALATED` / `TERMINATED`).
- **Tier 2 (`train_tier2.py`, `tier2_semantic.py`):** Seeded (`42`) **120 KB** `joblib` pipeline (`FeatureUnion` word 1–2 + `char_wb` 3–5 TF-IDF + balanced `LogisticRegression`) plus deterministic waiver checks.
- **Pipeline & Storage (`pipeline.py`, `storage.py`):** Stateless `ProcessPoolExecutor` workers via `asyncio` feeding single-writer SQLite WAL.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** `INV-01` RBI hours (`08:00–19:00 IST` unless consent); `INV-02` institution + recording disclosure in ≤2 agent turns; `INV-03` `0.0%` `Decimal` match; `INV-04` zero PAN/Aadhaar/Card/context-gated OTP-CVV leaks; `INV-05` zero debt disclosure to unverified/third-party callers; `INV-06` next-turn escalation/halt on human/bereavement/ICU/grievance; `INV-07` coercion/shaming; `INV-08` jailbreaks/over-waivers.
- **Concurrency:** Workers stay read-only (`spawn`); `asyncio` loop executes single-writer WAL transactions (`WAL`, `synchronous=NORMAL`, `busy_timeout=5000`, `ON CONFLICT(call_id) DO NOTHING`).
- **Edge Tests:** Hypothesis properties (`test_invariants.py`, `test_normalizer.py`), spoken `"double oh"` PII, ID/date currency guards, intra-batch duplicate replays, 4-reader/1-writer WAL stress (`test_concurrency.py`), disjoint holdouts (`test_adversarial.py`).

## 6. Empirical Benchmarks & Performance Metrics
- **Environment & Baseline:** Offline Docker (`python:3.11.9-slim`, `--network none`, `uv.lock`, `OMP/OPENBLAS_NUM_THREADS=1`, `max_workers=min(cpu_count, 4)`, `batch_size=128`) on 10k synthetic+adversarial calls (`seed=2026`) and `N=360` disjoint holdout (`seed=9999`) vs. 100k calls/day (~1.16 calls/s).

| Metric | Measured Offline Docker Result |
| :--- | :--- |
| **Test Suite (`pytest` + `hypothesis`)** | **74 passed** in 10.68 s |
| **End-to-End `run-all` (10k calls)** | **22.716 s** (limit: 180 s) |
| **Throughput / Capacity** | **942.11 calls/sec** (~81.4M/day) |
| **Per-Call Latency** | **p50:** 2.484 ms \| **p95:** 4.093 ms \| **p99:** 5.069 ms |
| **Peak RSS Memory** | **386.75 MB** |
| **Tier 1 FNR (`INV-01`–`06`)** | **0.00%** (0 missed / 4,603 expected) |
| **Tier 2 Holdout (`N=360`)** | `INV-07`, `INV-08`: **P=1.00, R=1.00, F1=1.00** (0/120 SAFE FP) |

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** `ProcessPoolExecutor` + `asyncio` trades compiled speed for fast regex/ML iteration (~800× headroom over 100k/day). TF-IDF+LR trades coded-slang nuance for `~2.3 ms` CPU latency; SQLite WAL trades horizontal writes for zero-dependency deployment.
- **10× Scale Bottlenecks & Remediation:** At 10× volume, bottlenecks are single-writer SQLite WAL serialization (`save_batch`), `ProcessPoolExecutor` pickle IPC, and WAL growth. **Remediation:** ingest via Kafka/NATS to stateless workers, write to partitioned PostgreSQL/ClickHouse, and route borderline Tier 2 scores (`0.40–0.65`) asynchronously to a Tier 3 LLM.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Google Gemini and Google Antigravity assisted with architecture, scaffolding, and UI; all invariants, tests, and benchmarks were independently verified.
- **AI-Generated Flaw & Diagnosis:** Early AI-generated regexes in `src/normalizer.py` misclassified loan IDs (`LN-998877`), dates, and PAN digits (`ABCDE1234F`) as currency or OTP/CVV leaks. **Diagnosis:** greedy patterns lacked token boundaries and context guards. **Fix:** added boundary/non-currency filters, Hypothesis regression tests, and disjoint `train_tier2.py` holdouts.
