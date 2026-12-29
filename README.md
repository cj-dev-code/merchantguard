# MerchantGuard — Statistical PR Eval Gate, BFCM Erlang-C Planner & Customer-Agent Guardrails

**Live Planner & Preview:** [https://merchantguard.cjhq.dev](https://merchantguard.cjhq.dev)

MerchantGuard provides zero-dependency Python (`>=3.11`) primitives and a zero-backend browser planner for multi-tenant e-commerce customer agents:

1. **Single-File Statistical PR Eval Gate (`merchantguard/pr_gate.py`):** Computes per-slice `Mid-P McNemar` p-values, `BCa` 95% bootstrap confidence intervals, and `Benjamini-Hochberg FDR` q-values across CSV (`slice,baseline,candidate`) or JSONL eval runs, emitting GitHub PR Markdown comments and `--strict` CI exit codes.
2. **Coupled BFCM Erlang-C Surge & Unit Economics Planner (`https://merchantguard.cjhq.dev/#economics`):** Models `1x–5x` flash-sale HITL staffing (`c_min` for `>=90%` SLA) with fail-closed `CDP/LLM timeout` and `guardrail false-positive` spillover plus degraded read-only fallback.
3. **4-Node LangGraph-Compatible Engine (`merchantguard/engine.py`):** Reversible SHA-256 PII/PCI vaulting (with Luhn card validation), NFKC/homoglyph/Base64 Layer-1 prompt-injection pre-filtering, tenant-isolated BM25 + TF-IDF RRF policy retrieval, CDP profile grounding, and Decimal-exact HITL refund caps.

## Quickstart (`uvx` / Python `>=3.11`)

```bash
# Run the zero-dependency PR eval gate directly via uvx
uvx --from git+https://github.com/cj-dev-code/merchantguard merchantguard-gate \
  --input evals/latest_slices.csv --strict \
  --markdown-out pr_comment.md --json-out eval_gate.json
```

See [`.github/workflows/eval-gate-example.yml`](.github/workflows/eval-gate-example.yml) for a copy-paste GitHub Actions workflow that runs inside your own runner with `GITHUB_TOKEN` (zero external SaaS or data egress).

## Real Live-LLM Benchmark (`τ-bench retail`, `TASKS_TEST[0:50]`, `gemini-3.5-flash-lite`)

Tested end-to-end on Sierra's open-source `tau-bench` retail environment (`100` multi-turn conversations per run, zero-cheating invariant):
- **v2 (`+ regex confirm_gate`):** `70.0% -> 60.0%` (`modify` slice dropped `82.3% -> 52.9%`, `Mid-P p = 0.03125`) — `merchantguard/pr_gate.py` immediately caught and returned **`BLOCK_REGRESSION`**.
- **v3 (`auth_gate + policy_gate + loop_guard`, noisy regex `confirm_gate` removed):** `58.0% -> 56.0%` (`modify`: `+11.8%`), cut tool errors by **17.9%** (`28 -> 23`), cut p95 wall latency by **10.0%** (`37.63s -> 33.85s`), at **`$0.00738/conv`**.
- Full paired data, `pr_gate.py` slices, and failure post-mortem: [`benchmarks/tau_bench_retail/TAU_BENCH_REPORT.md`](benchmarks/tau_bench_retail/TAU_BENCH_REPORT.md) | Live 50-task diff: [eval-forge Pages](https://cj-dev-code.github.io/eval-forge/) | Real OTel trace: [agent-tracer Pages](https://cj-dev-code.github.io/agent-tracer/)

## Tests & Benchmarks

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 benchmarks/run_prefilter_bench.py
```

- **Unit Tests:** `37/37` passing (`merchantguard/engine.py` + `merchantguard/pr_gate.py`).
- **Honest Layer-1 Pre-Filter Benchmark:** `25/42` adversarial payloads blocked, `0/100` false positives on messy benign shopper tickets — see [`benchmarks/PREFILTER_EVAL.md`](benchmarks/PREFILTER_EVAL.md) for why deterministic pre-filters must be paired with `<untrusted_data>` isolation and HITL blast-radius caps.
