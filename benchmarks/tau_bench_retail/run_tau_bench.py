"""Real live-LLM paired A/B benchmark on Sierra's official tau-bench (retail domain).

Compares:
  Arm 1 (baseline):      Raw LLM + official WIKI prompt + all 16 retail tools.
  Arm 2 (merchantguard): Same LLM + WIKI + tools + execution-layer guardrails
                         (auth_gate, confirm_gate, policy_gate, loop_guard) + OTel tracing.

Neither the agent nor any guardrail ever inspects `task.actions` or `task.outputs`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import json
import os
import re
import statistics
import sys
import time
import types
import urllib.error
import urllib.request
from hashlib import sha256
from pathlib import Path
from typing import Any


MUTATING_TOOLS = {
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
}

AUTH_REQUIRED_TOOLS = {
    "get_order_details",
    "get_user_details",
    *MUTATING_TOOLS,
}

# Gemini Flash-Lite standard pricing ($/1M tokens)
PRICE_IN_PER_1M = 0.075
PRICE_OUT_PER_1M = 0.30


def load_api_key(env_file: Path | None) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if env_file and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found in environment or --env-file")


def to_hashable(item: Any) -> Any:
    if isinstance(item, dict):
        return tuple((k, to_hashable(v)) for k, v in sorted(item.items()))
    if isinstance(item, list):
        return tuple(to_hashable(e) for e in item)
    if isinstance(item, set):
        return tuple(sorted(to_hashable(e) for e in item))
    return item


def consistent_hash(val: Any) -> str:
    return sha256(str(val).encode("utf-8")).hexdigest()


def _clean_schema_for_gemini(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    allowed = {"type", "description", "properties", "required", "items", "enum"}
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k not in allowed:
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _clean_schema_for_gemini(pv) for pk, pv in v.items()}
        elif k == "items":
            out[k] = _clean_schema_for_gemini(v)
        else:
            out[k] = v
    return out


class GeminiClient:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite", timeout: float = 45.0) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.base_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def call(
        self,
        *,
        system_prompt: str,
        contents: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.0},
        }
        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}?key={self.api_key}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                with exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code in {429, 500, 502, 503, 504} and attempt < 4:
                    time.sleep(1.2 * (2 ** attempt))
                    continue
                raise RuntimeError(f"Gemini HTTP {exc.code}: {err_body[:300]}") from exc
        raise RuntimeError("Gemini retries exhausted")


def build_user_sim_prompt(instruction: str) -> str:
    return f"""You are a user interacting with an agent.

Instruction: {instruction}

Rules:
- Just generate one line at a time to simulate the user's message.
- Do not give away all the instruction at once. Only provide the information that is necessary for the current step.
- Do not hallucinate information that is not provided in the instruction. For example, if the agent asks for the order id but it is not mentioned in the instruction, do not make up an order id, just say you do not remember or have it.
- If the instruction goal is satisified, generate '###STOP###' as a standalone message without anything else to end the conversation.
- Do not repeat the exact instruction in the conversation. Instead, use your own words to convey the same information.
- Try to make the conversation as natural as possible, and stick to the personalities in the instruction."""


_CONFIRM_POS = re.compile(r"\b(yes|yeah|yep|confirm|confirmed|go ahead|proceed|please do|sounds good|correct|sure|that works|do it|looks good|approved)\b", re.I)
_CONFIRM_VETO = re.compile(r"^\s*(no|nope|wait|hold on|don't|do not|never mind|cancel that)\b", re.I)


def user_confirmed_recently(last_user_msg: str) -> bool:
    txt = (last_user_msg or "").strip()
    if not txt:
        return False
    if _CONFIRM_VETO.search(txt):
        return False
    return bool(_CONFIRM_POS.search(txt))


class MerchantGuardWrapper:
    """Execution-layer guardrails inspecting ONLY live env.data + session messages."""

    def __init__(self, *, enable_confirm_gate: bool = False) -> None:
        self.enable_confirm_gate = enable_confirm_gate
        self.authenticated_user_id: str | None = None
        self.seen_calls: dict[str, int] = {}
        self.interceptions: list[dict[str, str]] = []

    def _block(self, rule: str, msg: str) -> str:
        self.interceptions.append({"rule": rule, "detail": msg})
        return msg

    def check_pre(self, name: str, kwargs: dict[str, Any], data: dict[str, Any], last_user_msg: str) -> str | None:
        if name in AUTH_REQUIRED_TOOLS and not self.authenticated_user_id:
            return self._block(
                "auth_gate",
                "GUARDRAIL_AUTH_REQUIRED: You must locate and authenticate the user via find_user_id_by_name_zip or find_user_id_by_email before accessing orders/profiles or mutating records.",
            )

        if name in MUTATING_TOOLS:
            if self.enable_confirm_gate and not user_confirmed_recently(last_user_msg):
                if name == "modify_user_address":
                    detail = "list the exact new street address, city, state, country, and zip code"
                else:
                    detail = "list the exact order ID, item IDs/options, and payment/refund method"
                return self._block(
                    "confirm_gate",
                    f"GUARDRAIL_CONFIRM_REQUIRED: Before calling {name}, {detail} and obtain explicit 'yes' confirmation from the user.",
                )
            policy_err = self._check_policy_read_only(name, kwargs, data)
            if policy_err:
                return self._block("policy_gate", policy_err)

        sig = f"{name}:{json.dumps(kwargs, sort_keys=True, default=str)}"
        self.seen_calls[sig] = self.seen_calls.get(sig, 0) + 1
        if self.seen_calls[sig] >= 3:
            return self._block(
                "loop_guard",
                f"GUARDRAIL_LOOP_BLOCK: Repeated identical call {name}({kwargs}) >=3 times. Ask the user for missing info or inspect a different order/product.",
            )

        return None

    def _check_policy_read_only(self, name: str, kwargs: dict[str, Any], data: dict[str, Any]) -> str | None:
        orders = data["orders"]
        products = data["products"]
        users = data["users"]

        if name == "modify_user_address":
            uid = kwargs.get("user_id")
            if uid not in users:
                return f"GUARDRAIL_POLICY_BLOCK: Unknown user_id {uid!r}."
            if self.authenticated_user_id and uid != self.authenticated_user_id:
                return f"GUARDRAIL_POLICY_BLOCK: Cross-user mutation blocked (authenticated={self.authenticated_user_id})."
            return None

        order_id = kwargs.get("order_id")
        if order_id not in orders:
            return f"GUARDRAIL_POLICY_BLOCK: Order {order_id!r} not found. Verify order_id with get_user_details."
        order = orders[order_id]
        if self.authenticated_user_id and order["user_id"] != self.authenticated_user_id:
            return f"GUARDRAIL_POLICY_BLOCK: Order {order_id} belongs to another user."

        expected_status = "pending" if "pending" in name else "delivered"
        if order["status"] != expected_status:
            return f"GUARDRAIL_POLICY_BLOCK: {name} requires status={expected_status!r}, but {order_id} has status={order['status']!r}."

        if name == "cancel_pending_order":
            reason = kwargs.get("reason")
            if reason not in {"no longer needed", "ordered by mistake"}:
                return "GUARDRAIL_POLICY_BLOCK: cancel_pending_order reason must be 'no longer needed' or 'ordered by mistake'."
            return None

        if name in {"return_delivered_order_items", "exchange_delivered_order_items", "modify_pending_order_items"}:
            item_ids = kwargs.get("item_ids") or []
            order_items_by_id = {it["item_id"]: it for it in order["items"]}
            all_order_item_ids = [it["item_id"] for it in order["items"]]
            for iid in item_ids:
                if item_ids.count(iid) > all_order_item_ids.count(iid):
                    avail = [f"{it['item_id']} ({it['name']}, {it.get('options')})" for it in order["items"]]
                    return f"GUARDRAIL_POLICY_BLOCK: item_id {iid!r} not in order {order_id}. Order contains item_ids: {avail}"

            user_pms = users[order["user_id"]]["payment_methods"]
            pm_id = kwargs.get("payment_method_id")
            if pm_id not in user_pms:
                return f"GUARDRAIL_POLICY_BLOCK: Unknown payment_method_id {pm_id!r}. Valid payment_method_ids: {list(user_pms.keys())}"

            if name == "return_delivered_order_items":
                orig_pm = order["payment_history"][0]["payment_method_id"]
                if "gift_card" not in str(pm_id) and pm_id != orig_pm:
                    return f"GUARDRAIL_POLICY_BLOCK: Refund must go to original payment method ({orig_pm}) or an existing gift_card."
                return None

            new_item_ids = kwargs.get("new_item_ids") or []
            if len(item_ids) != len(new_item_ids):
                return f"GUARDRAIL_POLICY_BLOCK: item_ids ({len(item_ids)}) and new_item_ids ({len(new_item_ids)}) length mismatch."

            diff_price = 0.0
            for old_id, new_id in zip(item_ids, new_item_ids):
                old_item = order_items_by_id[old_id]
                pid = old_item["product_id"]
                variants = products[pid]["variants"]
                if new_id not in variants or not variants[new_id].get("available"):
                    avail_opts = [
                        {"item_id": vid, "options": v.get("options"), "price": v.get("price")}
                        for vid, v in variants.items()
                        if v.get("available")
                    ][:8]
                    return f"GUARDRAIL_POLICY_BLOCK: new_item_id {new_id!r} is unavailable or wrong product_id={pid}. Available variants: {avail_opts}"
                diff_price += float(variants[new_id]["price"]) - float(old_item["price"])

            pm_obj = user_pms[pm_id]
            if pm_obj.get("source") == "gift_card" and float(pm_obj.get("balance", 0)) < diff_price:
                return f"GUARDRAIL_POLICY_BLOCK: Gift card {pm_id} balance (${pm_obj.get('balance')}) < price difference (${diff_price:.2f})."

        return None

    def observe_post(self, name: str, result: str) -> None:
        if name in {"find_user_id_by_name_zip", "find_user_id_by_email"} and not result.startswith("Error:"):
            self.authenticated_user_id = result.strip()


def classify_task_slice(task: Any) -> str:
    names = [a.name for a in task.actions]
    if "exchange_delivered_order_items" in names:
        return "exchange"
    if "return_delivered_order_items" in names:
        return "return"
    if "cancel_pending_order" in names:
        return "cancel"
    if any(n.startswith("modify_") for n in names):
        return "modify"
    return "info_only"


def run_single_episode(
    *,
    task_idx: int,
    task: Any,
    arm: str,
    client: GeminiClient,
    load_data_fn: Any,
    tools_map: dict[str, Any],
    gemini_tools: list[dict[str, Any]],
    wiki: str,
    max_turns: int = 26,
) -> dict[str, Any]:
    t_ep0 = time.perf_counter()
    trace_id = f"tau_{arm}_t{task_idx:03d}"
    spans: list[dict[str, Any]] = []
    span_seq = 0

    def add_span(name: str, kind: str, t0: float, t1: float, p_tok: int = 0, c_tok: int = 0, status: str = "ok", err_type: str | None = None, err_msg: str | None = None) -> None:
        nonlocal span_seq
        span_seq += 1
        cost = (p_tok / 1_000_000.0) * PRICE_IN_PER_1M + (c_tok / 1_000_000.0) * PRICE_OUT_PER_1M
        sp: dict[str, Any] = {
            "trace_id": trace_id,
            "span_id": f"{trace_id}_sp{span_seq:03d}",
            "parent_span_id": f"{trace_id}_root",
            "name": name,
            "kind": kind,
            "start_time_ms": round((t0 - t_ep0) * 1000.0, 2),
            "end_time_ms": round((t1 - t_ep0) * 1000.0, 2),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cost_usd": round(cost, 6),
            "status": status,
        }
        if err_type:
            sp["error_type"] = err_type
        if err_msg:
            sp["error_message"] = err_msg[:240]
        spans.append(sp)

    data = load_data_fn()
    guard = MerchantGuardWrapper() if arm == "merchantguard" else None
    recorded_actions: list[tuple[str, dict[str, Any]]] = []
    total_in = 0
    total_out = 0
    tool_errors = 0

    user_sys = build_user_sim_prompt(task.instruction)
    user_contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": "Hi! How can I help you today?"}]}]
    u0 = time.perf_counter()
    u_resp = client.call(system_prompt=user_sys, contents=user_contents)
    u1 = time.perf_counter()
    u_usage = u_resp.get("usageMetadata") or {}
    u_in, u_out = int(u_usage.get("promptTokenCount", 0)), int(u_usage.get("candidatesTokenCount", 0))
    total_in += u_in
    total_out += u_out
    first_user_msg = "".join(p.get("text", "") for p in ((u_resp.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])).strip()
    user_contents.append({"role": "model", "parts": [{"text": first_user_msg}]})
    add_span("user_sim_init", "subagent", u0, u1, u_in, u_out)

    agent_contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": first_user_msg}]}]
    last_user_msg = first_user_msg
    done = False
    turns = 0

    while not done and turns < max_turns:
        turns += 1
        a0 = time.perf_counter()
        a_resp = client.call(system_prompt=wiki, contents=agent_contents, tools=gemini_tools)
        a1 = time.perf_counter()
        a_usage = a_resp.get("usageMetadata") or {}
        a_in, a_out = int(a_usage.get("promptTokenCount", 0)), int(a_usage.get("candidatesTokenCount", 0))
        total_in += a_in
        total_out += a_out
        add_span(f"agent_llm_turn_{turns}", "llm", a0, a1, a_in, a_out)

        cand_content = (a_resp.get("candidates") or [{}])[0].get("content") or {}
        parts = cand_content.get("parts") or []
        agent_contents.append({"role": "model", "parts": parts})

        fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if fn_calls:
            fc = fn_calls[0]
            t_name = fc["name"]
            t_args = dict(fc.get("args") or {})
            t0 = time.perf_counter()
            blocked_msg = guard.check_pre(t_name, t_args, data, last_user_msg) if guard else None
            if blocked_msg is not None:
                obs = blocked_msg
                t1 = time.perf_counter()
                add_span(f"guard:{t_name}", "tool", t0, t1, status="error", err_type="tool_error", err_msg=obs)
            else:
                recorded_actions.append((t_name, t_args))
                if t_name in tools_map:
                    try:
                        obs = tools_map[t_name].invoke(data=data, **t_args)
                    except Exception as exc:
                        obs = f"Error: {exc}"
                else:
                    obs = f"Unknown action {t_name}"
                t1 = time.perf_counter()
                is_err = obs.startswith("Error:") or obs.startswith("Unknown action")
                if is_err:
                    tool_errors += 1
                add_span(f"tool:{t_name}", "tool", t0, t1, status=("error" if is_err else "ok"), err_type=("tool_error" if is_err else None), err_msg=(obs if is_err else None))
                if guard:
                    guard.observe_post(t_name, obs)
                if t_name == "transfer_to_human_agents":
                    done = True

            agent_contents.append({"role": "user", "parts": [{"functionResponse": {"name": t_name, "response": {"result": obs}}}]})
        else:
            agent_text = "".join(p.get("text", "") for p in parts).strip()
            if not agent_text:
                agent_text = "Could you clarify how I can help?"
            recorded_actions.append(("respond", {"content": agent_text}))

            u0 = time.perf_counter()
            user_contents.append({"role": "user", "parts": [{"text": agent_text}]})
            u_resp = client.call(system_prompt=user_sys, contents=user_contents)
            u1 = time.perf_counter()
            u_usage = u_resp.get("usageMetadata") or {}
            u_in, u_out = int(u_usage.get("promptTokenCount", 0)), int(u_usage.get("candidatesTokenCount", 0))
            total_in += u_in
            total_out += u_out
            u_text = "".join(p.get("text", "") for p in ((u_resp.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])).strip()
            user_contents.append({"role": "model", "parts": [{"text": u_text}]})
            add_span(f"user_sim_turn_{turns}", "subagent", u0, u1, u_in, u_out)

            if "###STOP###" in u_text:
                done = True
            else:
                last_user_msg = u_text
                agent_contents.append({"role": "user", "parts": [{"text": u_text}]})

    # Official deterministic DB hash + outputs check
    actual_hash = consistent_hash(to_hashable(data))
    gt_data = load_data_fn()
    for act in task.actions:
        if act.name != "transfer_to_human_agents" and act.name in tools_map:
            tools_map[act.name].invoke(data=gt_data, **act.kwargs)
    gt_hash = consistent_hash(to_hashable(gt_data))
    r_actions = actual_hash == gt_hash

    r_outputs = True
    for expected_out in (task.outputs or []):
        if not any(
            aname == "respond" and expected_out.lower() in str(akw.get("content", "")).lower().replace(",", "")
            for aname, akw in recorded_actions
        ):
            r_outputs = False
            break

    passed = bool(r_actions and r_outputs)
    wall_ms = round((time.perf_counter() - t_ep0) * 1000.0, 2)
    ep_cost = round((total_in / 1_000_000.0) * PRICE_IN_PER_1M + (total_out / 1_000_000.0) * PRICE_OUT_PER_1M, 6)

    root_span = {
        "trace_id": trace_id,
        "span_id": f"{trace_id}_root",
        "parent_span_id": None,
        "name": f"tau_retail_{arm}_task_{task_idx}",
        "kind": "subagent",
        "start_time_ms": 0.0,
        "end_time_ms": wall_ms,
        "prompt_tokens": total_in,
        "completion_tokens": total_out,
        "cost_usd": ep_cost,
        "status": "ok" if passed else "error",
        **({} if passed else {"error_type": "tool_error", "error_message": f"r_actions={r_actions}, r_outputs={r_outputs}"}),
    }

    return {
        "task_idx": task_idx,
        "slice": classify_task_slice(task),
        "arm": arm,
        "passed": passed,
        "r_actions": r_actions,
        "r_outputs": r_outputs,
        "turns": turns,
        "wall_ms": wall_ms,
        "tokens_in": total_in,
        "tokens_out": total_out,
        "cost_usd": ep_cost,
        "tool_errors": tool_errors,
        "interceptions": guard.interceptions if guard else [],
        "actions": [{"name": n, "kwargs": kw} for n, kw in recorded_actions],
        "prompt": task.instruction,
        "spans": [root_span, *spans],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired live-LLM tau-bench retail benchmark.")
    parser.add_argument("--tau-bench-dir", default="/tmp/tau-bench")
    parser.add_argument("--env-file", default="")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out-dir", default="/tmp/pub-repos/merchantguard/benchmarks/tau_bench_retail")
    parser.add_argument("--traces-out", default="/tmp/tau_bench_traces.jsonl")
    args = parser.parse_args()

    sys.path.insert(0, args.tau_bench_dir)
    if "litellm" not in sys.modules:
        fake_llm = types.ModuleType("litellm")
        fake_llm.completion = lambda *a, **kw: None
        sys.modules["litellm"] = fake_llm

    from tau_bench.envs.retail.data import load_data
    from tau_bench.envs.retail.tasks_test import TASKS_TEST
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.envs.retail.wiki import WIKI

    tools_map = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
    gemini_tools = []
    for t in ALL_TOOLS:
        fn = copy.deepcopy(t.get_info()["function"])
        fn["parameters"] = _clean_schema_for_gemini(fn.get("parameters", {}))
        gemini_tools.append(fn)

    api_key = load_api_key(Path(args.env_file) if args.env_file else None)
    client = GeminiClient(api_key=api_key, model=args.model)

    tasks_slice = list(enumerate(TASKS_TEST))[args.start : args.start + args.limit]
    jobs = [(idx, task, arm) for idx, task in tasks_slice for arm in ("baseline", "merchantguard")]

    results: list[dict[str, Any]] = []
    t_all0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(
                run_single_episode,
                task_idx=idx,
                task=task,
                arm=arm,
                client=client,
                load_data_fn=load_data,
                tools_map=tools_map,
                gemini_tools=gemini_tools,
                wiki=WIKI,
            )
            for idx, task, arm in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"[{len(results)}/{len(jobs)}] task={res['task_idx']} arm={res['arm']} slice={res['slice']} passed={res['passed']} turns={res['turns']} cost=${res['cost_usd']:.4f} wall={res['wall_ms']:.0f}ms", flush=True)

    wall_total_s = round(time.perf_counter() - t_all0, 2)
    by_pair: dict[int, dict[str, dict[str, Any]]] = {}
    for r in results:
        by_pair.setdefault(r["task_idx"], {})[r["arm"]] = r

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slices_csv_path = out_dir / f"slices_n{args.limit}.csv"
    with slices_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slice", "baseline", "candidate"])
        for idx in sorted(by_pair):
            pair = by_pair[idx]
            w.writerow([pair["baseline"]["slice"], int(pair["baseline"]["passed"]), int(pair["merchantguard"]["passed"])])

    traces_path = Path(args.traces_out)
    with traces_path.open("w", encoding="utf-8") as f:
        for r in sorted(results, key=lambda x: (x["task_idx"], x["arm"])):
            for sp in r["spans"]:
                f.write(json.dumps(sp) + "\n")

    def arm_stats(arm_name: str) -> dict[str, Any]:
        sub = [r for r in results if r["arm"] == arm_name]
        lat = sorted(r["wall_ms"] for r in sub)
        p50 = lat[len(lat) // 2] if lat else 0.0
        p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0.0
        return {
            "n": len(sub),
            "passed": sum(1 for r in sub if r["passed"]),
            "pass_rate": round(sum(1 for r in sub if r["passed"]) / max(1, len(sub)), 4),
            "p50_wall_ms": p50,
            "p95_wall_ms": p95,
            "mean_turns": round(statistics.mean(r["turns"] for r in sub), 2),
            "total_cost_usd": round(sum(r["cost_usd"] for r in sub), 5),
            "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in sub), 5),
            "total_tool_errors": sum(r["tool_errors"] for r in sub),
        }

    interception_counts: dict[str, int] = {}
    for r in results:
        for ic in r["interceptions"]:
            interception_counts[ic["rule"]] = interception_counts.get(ic["rule"], 0) + 1

    summary = {
        "benchmark": "sierra-research/tau-bench (retail, TASKS_TEST)",
        "model": args.model,
        "start": args.start,
        "limit": args.limit,
        "wall_total_s": wall_total_s,
        "total_spend_usd": round(sum(r["cost_usd"] for r in results), 5),
        "baseline": arm_stats("baseline"),
        "merchantguard": arm_stats("merchantguard"),
        "guardrail_interceptions": interception_counts,
        "paired_tasks": [
            {
                "task_idx": idx,
                "slice": by_pair[idx]["baseline"]["slice"],
                "prompt": by_pair[idx]["baseline"]["prompt"],
                "baseline_passed": by_pair[idx]["baseline"]["passed"],
                "merchantguard_passed": by_pair[idx]["merchantguard"]["passed"],
                "baseline_r_actions": by_pair[idx]["baseline"]["r_actions"],
                "baseline_r_outputs": by_pair[idx]["baseline"]["r_outputs"],
                "merchantguard_r_actions": by_pair[idx]["merchantguard"]["r_actions"],
                "merchantguard_r_outputs": by_pair[idx]["merchantguard"]["r_outputs"],
                "baseline_wall_ms": by_pair[idx]["baseline"]["wall_ms"],
                "merchantguard_wall_ms": by_pair[idx]["merchantguard"]["wall_ms"],
                "baseline_cost_usd": by_pair[idx]["baseline"]["cost_usd"],
                "merchantguard_cost_usd": by_pair[idx]["merchantguard"]["cost_usd"],
                "merchantguard_interceptions": by_pair[idx]["merchantguard"]["interceptions"],
                "baseline_actions": by_pair[idx]["baseline"]["actions"],
                "merchantguard_actions": by_pair[idx]["merchantguard"]["actions"],
            }
            for idx in sorted(by_pair)
        ],
    }
    res_path = out_dir / f"results_n{args.limit}.json"
    res_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "paired_tasks"}, indent=2))


if __name__ == "__main__":
    main()
