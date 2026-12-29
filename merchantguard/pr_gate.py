"""Single-file zero-dependency CI PR Eval Gate (Mid-P McNemar + BCa + BH-FDR).

Usage:
  python3 -m merchantguard.pr_gate --input eval_slices.csv --strict \
    --markdown-out pr_comment.md --json-out eval_gate.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from merchantguard.engine import multi_slice_eval_gate


def _coerce_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(val)
    s = str(val).strip().lower()
    if s in {"1", "true", "pass", "passed", "yes"}:
        return True
    if s in {"0", "false", "fail", "failed", "no"}:
        return False
    raise ValueError(f"Expected binary outcome (0/1/true/false/pass/fail), got {val!r}")


def parse_eval_records(raw_text: str) -> dict[str, tuple[list[bool], list[bool]]]:
    """Parse CSV (`slice,baseline,candidate`) or JSONL (`{\"slice\",\"baseline\",\"candidate\"}`) rows."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Input eval file is empty.")

    grouped: dict[str, tuple[list[bool], list[bool]]] = {}
    if lines[0].startswith("{"):
        for idx, line in enumerate(lines, start=1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL on line {idx}: {exc}") from exc
            sl = str(obj.get("slice") or "default").strip() or "default"
            b = _coerce_bool(obj.get("baseline"))
            c = _coerce_bool(obj.get("candidate"))
            pair = grouped.setdefault(sl, ([], []))
            pair[0].append(b)
            pair[1].append(c)
        return grouped

    rows = list(csv.reader(lines))
    if not rows:
        raise ValueError("CSV contains no rows.")
    first = [c.strip().lower() for c in rows[0]]
    start_idx = 1 if ("slice" in first and "baseline" in first and "candidate" in first) else 0
    for idx, row in enumerate(rows[start_idx:], start=start_idx + 1):
        if len(row) < 3:
            raise ValueError(f"CSV row {idx} must have 3 columns: slice,baseline,candidate")
        sl = row[0].strip() or "default"
        b = _coerce_bool(row[1])
        c = _coerce_bool(row[2])
        pair = grouped.setdefault(sl, ([], []))
        pair[0].append(b)
        pair[1].append(c)
    if not grouped:
        raise ValueError("No eval rows found after CSV header.")
    return grouped


def format_pr_markdown(report: dict[str, Any]) -> str:
    """Format a GitHub PR comment Markdown table from `multi_slice_eval_gate` output."""
    lines = [
        f"### Eval CI Gate Verdict: **{report['overall_verdict']}** (BH-FDR alpha={report['alpha']:.2f})",
        "",
        "| Slice | n | Baseline -> Candidate | Delta | 95% BCa CI | Mid-P p | BH q | Verdict |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for slice_id, s in report["slices"].items():
        bca = s["bca_95_ci"]
        lines.append(
            f"| `{slice_id}` | {s['n']} | "
            f"{s['baseline_pass_rate']*100:.1f}% -> {s['candidate_pass_rate']*100:.1f}% | "
            f"{s['delta']*100:+.1f}% | [{bca[0]:.3f}, {bca[1]:.3f}] | "
            f"{s['mid_p_value']:.6f} | {s['bh_q_value']:.6f} | **{s['verdict']}** |"
        )
    return "\n".join(lines) + "\n"


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Statistical multi-slice PR eval gate (Mid-P McNemar + BCa + BH-FDR).")
    parser.add_argument("--input", required=True, help="Path to CSV (slice,baseline,candidate) or JSONL eval results.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Benjamini-Hochberg FDR alpha threshold (default: 0.05).")
    parser.add_argument("--markdown-out", help="Optional path to write GitHub PR Markdown comment.")
    parser.add_argument("--json-out", help="Optional path to write JSON gate report.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on BLOCK_REGRESSION.")
    args = parser.parse_args(argv)

    try:
        raw = Path(args.input).read_text(encoding="utf-8")
        slices = parse_eval_records(raw)
        report = multi_slice_eval_gate(slices, alpha=args.alpha)
    except Exception as exc:
        print(f"pr_gate error: {exc}", file=sys.stderr)
        return 2

    md = format_pr_markdown(report)
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(md, end="")
    if args.strict and report["overall_verdict"] == "BLOCK_REGRESSION":
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
