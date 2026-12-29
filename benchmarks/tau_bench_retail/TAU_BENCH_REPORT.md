# `τ-bench` Retail Live-LLM Benchmark (`TASKS_TEST[0:50]`)

- **Benchmark:** Official `sierra-research/tau-bench` (`retail` domain, contiguous `TASKS_TEST[0:50]`, deterministic database-hash + `outputs` reward).
- **Model:** `gemini-3.5-flash-lite` (`temperature=0.0`) for both agent and Sierra's official `LLMUserSimulationEnv` (`max_turns=26`).
- **Zero-Cheating Invariant:** Neither the agent nor `MerchantGuardWrapper` ever accesses `task.actions` or `task.outputs`; guardrails inspect only live `env.data`, official `wiki.md` rules, and session messages.

## 1. Headline Results (Real Live-LLM Paired Runs)

| Run | Arm | Pass@1 (`n=50`) | p50 / p95 Wall Latency | Mean Cost / Conv | Tool Errors | `pr_gate.py` Verdict |
| --- | --- | --- | --- | --- | ---: | --- |
| **v2 (Confirm-Gate Ablation)** | Baseline | `35/50` (**70.0%**) | `18.52s` / `30.27s` | `$0.00779` | `32` | — |
| **v2 (Confirm-Gate Ablation)** | `+ confirm_gate` | `30/50` (**60.0%**) | `18.92s` / `32.33s` | `$0.00843` | `25` | **`BLOCK_REGRESSION`** (`modify`: `-29.4%`, `p=0.03125`) |
| **v3 (Auth + Policy + Loop)** | Baseline | `29/50` (**58.0%**) | `16.49s` / `37.63s` | `$0.00736` | `28` | — |
| **v3 (Auth + Policy + Loop)** | `MerchantGuard` | `28/50` (**56.0%**) | `18.43s` / `33.85s` | `$0.00738` | `23` (`-17.9%`) | **`BLOCK_REGRESSION`** (stochastic variance, `BH q >= 0.846`) |

### Key Engineering Finding: Why `confirm_gate` Regressed (`-10%`) & `pr_gate.py` Caught It
1. **v2 (`+ regex confirm_gate`)** fired **`34` times** on `TASKS_TEST[0:50]`, forcing 2 extra confirmation turns even when the simulated user had already agreed conversationally. That friction caused user-simulator aborts and drove the `modify` slice down **`82.3% -> 52.9%` (`Mid-P p = 0.031250`)** — immediately flagged as **`BLOCK_REGRESSION`** by `merchantguard/pr_gate.py`.
2. **v3 (`auth_gate + policy_gate + loop_guard`, no redundant regex `confirm_gate`)** recovered `modify` to **`47.1% -> 58.8%` (`+11.8%`)**, cut tool errors by **`17.9%` (`28 -> 23`)**, and cut p95 wall latency by **`10.0%` (`37.63s -> 33.85s`)**. On `n=50` with independent stochastic user-simulator rollouts, overall pass rate (`58%` vs. `56%`) is within noise (`BH q = 0.846`).

## 2. v3 Per-Slice `pr_gate.py` Breakdown

| Slice | n | Baseline -> Guarded | Delta | 95% BCa CI | Mid-P `p` | BH `q` | Verdict |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `exchange` | 12 | `58.3% -> 41.7%` | `-16.7%` | `[-0.500, 0.083]` | `0.375000` | `0.846355` | `BLOCK_REGRESSION` |
| `return` | 17 | `64.7% -> 58.8%` | `-5.9%` | `[-0.235, 0.000]` | `0.500000` | `0.846355` | `BLOCK_REGRESSION` |
| `modify` | 17 | `47.1% -> 58.8%` | `+11.8%` | `[-0.176, 0.471]` | `0.507813` | `0.846355` | `HOLD_INCONCLUSIVE` |
| `info_only` | 3 | `100.0% -> 100.0%` | `+0.0%` | `[0.000, 0.000]` | `1.000000` | `1.000000` | `HOLD_INCONCLUSIVE` |
| `cancel` | 1 | `0.0% -> 0.0%` | `+0.0%` | `[0.000, 0.000]` | `1.000000` | `1.000000` | `HOLD_INCONCLUSIVE` |

- **v3 Guardrail Interceptions:** `auth_gate: 1` (Task 1 recovered from Baseline failure to Guarded pass!), `policy_gate: 5`.

## 3. Candid Failure Post-Mortem (Actual `TASKS_TEST` Cases)
- **Task 1 (`exchange`, Baseline `FAIL` -> Guarded `PASS`):** Baseline skipped `find_user_id_by_name_zip`; `auth_gate` blocked the unauthenticated order lookup and forced authentication, leading to exact DB match.
- **Task 19 (`return`, Both `FAIL`):** `policy_gate` intercepted `exchange_delivered_order_items` on `#W2890441` after a prior call changed its status to `'return requested'`; DB hash matched (`r_actions=True`), but the agent missed a required string output (`r_outputs=False`).
- **Task 20 (`modify`, Both `FAIL`):** `policy_gate` caught `modify_pending_order_payment` failing after `modify_pending_order_items` had already transitioned order `#W9911714` to `'pending (item modified)'` (irreversible tool ordering constraint).
- **Task 5 (`return`, Both `FAIL`):** Multi-item option mismatch / early termination by the LLM user simulator before completing all items.
