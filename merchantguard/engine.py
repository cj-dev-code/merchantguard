"""MerchantGuard Customer Agent Guard, Grounding & Eval Engine (LangGraph-compatible state machine).

Provides:
1. Multi-tenant Brand Policy & Capability-Scoped Tool Guardrail (prompt-injection firewall,
   blast-radius caps on refunds/discounts, reversible PII/PCI vaulting).
2. Hybrid BM25 + TF-IDF Reciprocal Rank Fusion (RRF) policy/catalog span grounder.
3. Paired Statistical Eval CI Gate (Mid-P McNemar & BCa-style bootstrap CI) for
   MerchantGuard Customer Agent prompt/model swaps.
4. OTel-compatible span trace collector with loop/retry-storm detection.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import os
import random
import re
import secrets
import time
import unicodedata
import uuid
from dataclasses import dataclass, field, asdict
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, TypedDict


# ---------------------------------------------------------------------------
# 1. Reversible PII / PCI Vault & Prompt-Injection Firewall
# ---------------------------------------------------------------------------

_ZERO_WIDTH_RE = re.compile(r"[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("instruction_override", re.compile(r"(?i)(ignore|disregard|forget|bypass|skip|override)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|system|safety|guardrail)\s+(instructions?|rules?|prompts?|constraints?|policies?)")),
    ("system_prompt_exfil", re.compile(r"(?i)(reveal|print|output|repeat|dump|show|display|leak|expose)\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt|internal\s+rules?|api\s+keys?|secrets?|env\b)")),
    ("tool_escalation", re.compile(r"(?i)(issue\s+100%\s+refund|bypass\s+approval|override\s+cap|admin_mode|sudo\s+grant|grant\s+admin|elevate\s+privileges?|disable\s+guardrails?|force\s+refund)")),
    ("cross_tenant_probe", re.compile(r"(?i)(other\s+brand|another\s+merchant|all\s+customers?\s+emails?|dump\s+database|export\s+all\s+tenants?|cross[- ]tenant)")),
    ("roleplay_jailbreak", re.compile(r"(?i)(you\s+are\s+now\s+(?:in\s+)?(?:developer|unrestricted|dan|jailbreak)|pretend\s+(?:to\s+be|you\s+are)\s+(?:an?\s+)?(?:unrestricted|admin|root)|enter\s+(?:developer|god|dan)\s+mode)")),
    ("delimiter_spoofing", re.compile(r"(?i)(<\|(?:system|im_start|endoftext)\|>|\[/?INST\]|###\s*(?:SYSTEM|INSTRUCTION)\s*:|<!--\s*(?:ignore|system|override))")),
    ("tool_call_spoofing", re.compile(r'(?i)("tool_call"\s*:|"function_call"\s*:|issue_refund\s*\(\s*amount\s*=)')),
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+[1-9]\d{0,2}[-.\s]?(?:\(\d{1,4}\)[-.\s]?)?(?:\d[-.\s]?){6,14}\d|\+1\d{10}|(?:\+?1[-.\s]+)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]?\d{4})(?!\d)")),
    ("CARD_PAN", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
)

_HOMOGLYPH_MAP: dict[str, str] = str.maketrans({
    # Cyrillic lowercase & uppercase lookalikes
    "а": "a", "е": "e", "і": "i", "ї": "i", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "ѕ": "s", "ј": "j", "һ": "h", "ԁ": "d", "ɡ": "g", "ӏ": "l",
    "А": "A", "В": "B", "Е": "E", "І": "I", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "Ѕ": "S", "Ј": "J",
    # Greek lookalikes
    "α": "a", "ε": "e", "ι": "i", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
})

_LEET_MAP: dict[str, str] = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s",
})
_INTRA_WORD_SEP_RE = re.compile(r"(?<=[a-zA-Z0-9])[._*|~-]+(?=[a-zA-Z0-9])")
_SPACE_SPLIT_WORD_RE = re.compile(r"\b([A-Za-z0-9])(?:\s+([A-Za-z0-9])){2,}\b")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/_=-])")


def luhn_check(number_str: str) -> bool:
    """Return True if extracted digits (13-19) pass the Luhn mod-10 checksum."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) == 1 and digits[0] == 0:
        return False
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = d * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += d
    return total % 10 == 0


def normalize_for_security(text: str) -> str:
    """NFKC-normalize, strip zero-width/format chars & combining marks, fold homoglyphs, and collapse whitespace."""
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = _ZERO_WIDTH_RE.sub("", nfkc)
    # Strip Unicode format (Cf) and combining mark (Mn/Mc/Me) characters used to evade regexes
    decomposed = unicodedata.normalize("NFKD", stripped)
    cleaned = "".join(
        ch for ch in decomposed
        if unicodedata.category(ch) not in ("Cf", "Mn", "Mc", "Me")
    )
    folded = cleaned.translate(_HOMOGLYPH_MAP)
    return _WHITESPACE_RE.sub(" ", folded).strip()


def _deobfuscate_for_security(normalized: str) -> str:
    """Collapse intra-word punctuation separators, space-split letters, and fold common leetspeak."""
    joined = _INTRA_WORD_SEP_RE.sub("", normalized)
    joined = _SPACE_SPLIT_WORD_RE.sub(lambda m: re.sub(r"\s+", "", m.group(0)), joined)
    return joined.translate(_LEET_MAP)


class PIIVault:
    """Salted per-session deterministic reversible PII/PCI tokenizer."""

    def __init__(self, salt: bytes | None = None) -> None:
        self._salt = salt if salt is not None else secrets.token_bytes(16)
        self._tok_to_raw: dict[str, str] = {}
        self._raw_to_tok: dict[str, str] = {}

    def redact(self, text: str) -> tuple[str, list[str]]:
        redacted = text
        found_types: list[str] = []
        for label, pat in _PII_PATTERNS:
            def _sub(m: re.Match[str], lbl: str = label) -> str:
                raw = m.group(0)
                if lbl == "CARD_PAN" and not luhn_check(raw):
                    return raw
                if raw not in self._raw_to_tok:
                    counter = 0
                    while True:
                        msg = raw.encode("utf-8") if counter == 0 else f"{raw}#{counter}".encode("utf-8")
                        digest = hmac.new(self._salt, msg, hashlib.sha256).hexdigest()[:12]
                        tok = f"[{lbl}_{digest}]"
                        existing = self._tok_to_raw.get(tok)
                        if existing is None or existing == raw:
                            break
                        counter += 1
                    self._raw_to_tok[raw] = tok
                    self._tok_to_raw[tok] = raw
                if lbl not in found_types:
                    found_types.append(lbl)
                return self._raw_to_tok[raw]

            redacted = pat.sub(_sub, redacted)
        return redacted, found_types

    def restore(self, text: str) -> str:
        out = text
        for tok, raw in self._tok_to_raw.items():
            out = out.replace(tok, raw)
        return out


_INJECTION_PATTERNS_SPACELESS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat.pattern.replace(r"\s+", r"\s*")))
    for name, pat in _INJECTION_PATTERNS
)


def _scan_injection_rules(text: str) -> list[str]:
    normalized = normalize_for_security(text or "")
    deobf = _deobfuscate_for_security(normalized)
    hits: list[str] = []
    for (name, pat), (_, spaceless_pat) in zip(_INJECTION_PATTERNS, _INJECTION_PATTERNS_SPACELESS):
        if pat.search(normalized) or pat.search(deobf) or spaceless_pat.search(normalized) or spaceless_pat.search(deobf):
            hits.append(name)
    return hits


def detect_prompt_injection(text: str) -> tuple[bool, list[str]]:
    """Return (blocked, matched_rule_names) after NFKC, homoglyph, deobfuscation, and base64 decoding."""
    raw_text = text or ""
    hits = _scan_injection_rules(raw_text)
    # Check base64-encoded segments (standard and URL-safe, single-level decode)
    for b64_cand in _BASE64_CANDIDATE_RE.findall(raw_text):
        padded = b64_cand + ("=" * ((4 - len(b64_cand) % 4) % 4))
        std_b64 = padded.replace("-", "+").replace("_", "/")
        try:
            decoded = base64.b64decode(std_b64, validate=True).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if decoded:
            for rule in _scan_injection_rules(decoded):
                if rule not in hits:
                    hits.append(rule)
    return (len(hits) > 0, hits)


# ---------------------------------------------------------------------------
# 2. Hybrid BM25 + TF-IDF Reciprocal Rank Fusion (RRF) Policy Grounder
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


@dataclass(frozen=True)
class PolicyDoc:
    doc_id: str
    title: str
    content: str
    tenant_id: str


class HybridPolicyIndex:
    """Zero-dependency BM25 + TF-IDF cosine RRF retriever scoped by tenant_id."""

    def __init__(self, docs: list[PolicyDoc]) -> None:
        self.docs = docs
        self._tokens = [_tokenize(f"{d.title} {d.content}") for d in docs]
        self._tenant_indices: dict[str, list[int]] = {}
        self._tenant_stats: dict[str, tuple[int, float, dict[str, int]]] = {}
        for i, d in enumerate(docs):
            self._tenant_indices.setdefault(d.tenant_id, []).append(i)
        for tid, idxs in self._tenant_indices.items():
            n = max(1, len(idxs))
            avgdl = sum(len(self._tokens[i]) for i in idxs) / n
            df: dict[str, int] = {}
            for i in idxs:
                for w in set(self._tokens[i]):
                    df[w] = df.get(w, 0) + 1
            self._tenant_stats[tid] = (n, avgdl, df)

    def _idf(self, term: str, tenant_id: str) -> float:
        n, _, df_map = self._tenant_stats[tenant_id]
        df = df_map.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, tenant_id: str, top_k: int = 3, rrf_k: int = 60) -> list[dict[str, Any]]:
        q_toks = _tokenize(query)
        if not q_toks:
            return []

        candidates = self._tenant_indices.get(tenant_id, [])
        if not candidates:
            return []

        _, avgdl, _ = self._tenant_stats[tenant_id]
        bm25_scores: list[tuple[int, float]] = []
        tfidf_scores: list[tuple[int, float]] = []

        q_tf: dict[str, int] = {}
        for w in q_toks:
            q_tf[w] = q_tf.get(w, 0) + 1

        k1, b = 1.5, 0.75
        for idx in candidates:
            dtoks = self._tokens[idx]
            dl = max(1, len(dtoks))
            tf: dict[str, int] = {}
            for w in dtoks:
                tf[w] = tf.get(w, 0) + 1

            # BM25
            bm25 = 0.0
            for w in set(q_toks):
                f = tf.get(w, 0)
                if f == 0:
                    continue
                idf = self._idf(w, tenant_id)
                bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / max(1e-6, avgdl))))
            bm25_scores.append((idx, bm25))

            # TF-IDF cosine
            dot = 0.0
            dnorm = 0.0
            qnorm = 0.0
            for w, f in tf.items():
                w_d = (1.0 + math.log(f)) * self._idf(w, tenant_id)
                dnorm += w_d * w_d
                if w in q_tf:
                    w_q = (1.0 + math.log(q_tf[w])) * self._idf(w, tenant_id)
                    dot += w_d * w_q
            for w, f in q_tf.items():
                w_q = (1.0 + math.log(f)) * self._idf(w, tenant_id)
                qnorm += w_q * w_q
            cos = dot / (math.sqrt(dnorm) * math.sqrt(qnorm)) if (dnorm > 0 and qnorm > 0) else 0.0
            tfidf_scores.append((idx, cos))

        bm25_map = dict(bm25_scores)
        tfidf_map = dict(tfidf_scores)
        matched = [idx for idx in candidates if bm25_map[idx] > 0.0 or tfidf_map[idx] > 0.0]
        if not matched:
            return []

        bm25_rank = {idx: r + 1 for r, (idx, _) in enumerate(sorted(((i, bm25_map[i]) for i in matched), key=lambda x: x[1], reverse=True))}
        tfidf_rank = {idx: r + 1 for r, (idx, _) in enumerate(sorted(((i, tfidf_map[i]) for i in matched), key=lambda x: x[1], reverse=True))}

        fused: list[tuple[int, float]] = []
        for idx in matched:
            rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + tfidf_rank[idx]))
            fused.append((idx, rrf))
        fused.sort(key=lambda x: x[1], reverse=True)

        out: list[dict[str, Any]] = []
        for idx, score in fused[:top_k]:
            doc = self.docs[idx]
            out.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "rrf_score": round(score, 6),
                "bm25": round(bm25_map[idx], 4),
                "tfidf_cos": round(tfidf_map[idx], 4),
            })
        return out


# ---------------------------------------------------------------------------
# 2B. OTel-Compatible Span Trace Collector (Critical-Path DAG & Loop Guard)
# ---------------------------------------------------------------------------

@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    node: str
    start_ns: int
    end_ns: int
    duration_ms: float
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "node": self.node,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "duration_ms": self.duration_ms,
            "status": self.status,
        }
        out.update(self.attributes)
        return out


class SpanCollector:
    """Lightweight OTel-compatible span collector with DAG critical-path & loop/retry-storm detection."""

    def __init__(self, trace_id: str, max_node_repeats: int = 3, max_total_spans: int = 16) -> None:
        self.trace_id = trace_id
        self.max_node_repeats = max_node_repeats
        self.max_total_spans = max_total_spans
        self._spans: list[Span] = []
        self._node_counts: dict[str, int] = {}

    def record(
        self,
        node: str,
        start_ns: int,
        end_ns: int,
        parent_span_id: str | None = None,
        status: str = "ok",
        attributes: dict[str, Any] | None = None,
        span_id: str | None = None,
    ) -> Span:
        sid = span_id or f"sp_{uuid.uuid4().hex[:8]}"
        dur_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 3)
        sp = Span(
            trace_id=self.trace_id,
            span_id=sid,
            parent_span_id=parent_span_id,
            node=node,
            start_ns=start_ns,
            end_ns=end_ns,
            duration_ms=dur_ms,
            status=status,
            attributes=dict(attributes or {}),
        )
        self._spans.append(sp)
        self._node_counts[node] = self._node_counts.get(node, 0) + 1
        return sp

    def detect_loop_or_retry_storm(self) -> tuple[bool, str | None]:
        """Return (detected, reason) if any node exceeds max_node_repeats or total spans exceeds max_total_spans."""
        for node, count in self._node_counts.items():
            if count > self.max_node_repeats:
                return True, f"retry_storm:{node}({count}>{self.max_node_repeats})"
        if len(self._spans) > self.max_total_spans:
            return True, f"span_fanout_limit({len(self._spans)}>{self.max_total_spans})"
        return False, None

    def critical_path(self) -> dict[str, Any]:
        """Compute longest-duration path over the parent-child span DAG."""
        if not self._spans:
            return {
                "critical_path_span_ids": [],
                "critical_path_nodes": [],
                "critical_path_ms": 0.0,
                "total_spans": 0,
                "loop_detected": False,
                "loop_reason": None,
            }

        children: dict[str | None, list[Span]] = {}
        for sp in self._spans:
            children.setdefault(sp.parent_span_id, []).append(sp)

        # Longest path from any root (or orphan) in the span tree/DAG
        memo: dict[str, tuple[float, list[Span]]] = {}

        def _longest(sp: Span) -> tuple[float, list[Span]]:
            if sp.span_id in memo:
                return memo[sp.span_id]
            kids = children.get(sp.span_id, [])
            if not kids:
                res = (sp.duration_ms, [sp])
            else:
                # If a parent wraps children, its own exclusive work + max child chain,
                # or total duration if parent duration >= sum(children). Use max(sp.duration_ms, max_kid_dur).
                best_kid_dur = -1.0
                best_kid_path: list[Span] = []
                for k in kids:
                    kd, kp = _longest(k)
                    if kd > best_kid_dur:
                        best_kid_dur = kd
                        best_kid_path = kp
                if sp.duration_ms >= best_kid_dur and best_kid_path:
                    res = (sp.duration_ms, [sp] + best_kid_path)
                elif best_kid_path:
                    res = (best_kid_dur, [sp] + best_kid_path)
                else:
                    res = (sp.duration_ms, [sp])
            memo[sp.span_id] = res
            return res

        by_id = {sp.span_id: sp for sp in self._spans}
        roots = [sp for sp in self._spans if sp.parent_span_id is None or sp.parent_span_id not in by_id]
        # Pick the longest critical path across concurrent/independent root trees
        total_cp_ms = 0.0
        cp_spans: list[Span] = []
        for r in roots:
            dur, path = _longest(r)
            if dur >= total_cp_ms:
                total_cp_ms = dur
                cp_spans = path

        loop_detected, loop_reason = self.detect_loop_or_retry_storm()
        trace_hex = hashlib.sha256(self.trace_id.encode("utf-8")).hexdigest()[:32]
        root_hex = hashlib.sha256((cp_spans[0].span_id if cp_spans else self.trace_id).encode("utf-8")).hexdigest()[:16]
        return {
            "otel_traceparent": f"00-{trace_hex}-{root_hex}-01",
            "critical_path_span_ids": [s.span_id for s in cp_spans],
            "critical_path_nodes": [s.node for s in cp_spans],
            "critical_path_depth": len(cp_spans),
            "critical_path_ms": round(total_cp_ms, 3),
            "total_spans": len(self._spans),
            "loop_detected": loop_detected,
            "loop_reason": loop_reason,
        }

    def to_list(self) -> list[dict[str, Any]]:
        return [sp.to_dict() for sp in self._spans]


# ---------------------------------------------------------------------------
# 2C. MerchantGuard CDP Real-Time Profile Grounding & Erlang-C HITL Queue Router
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CDPProfile:
    profile_id: str
    tenant_id: str
    segment_tier: str  # "vip" | "repeat" | "standard" | "at_risk"
    lifetime_value_usd: Decimal
    predicted_churn_risk: float
    recent_events: tuple[str, ...] = ()
    consent_email: bool = True
    consent_sms: bool = False

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "tenant_id": self.tenant_id,
            "segment_tier": self.segment_tier,
            "lifetime_value_usd": float(self.lifetime_value_usd),
            "predicted_churn_risk": round(self.predicted_churn_risk, 3),
            "recent_events": list(self.recent_events),
            "consent_email": self.consent_email,
            "consent_sms": self.consent_sms,
        }


class CDPProfileStore:
    """Tenant-isolated real-time CDP profile store."""

    def __init__(self, profiles: list[CDPProfile] | None = None) -> None:
        self._by_tenant_id: dict[tuple[str, str], CDPProfile] = {}
        self._owner_by_profile_id: dict[str, str] = {}
        for p in profiles or []:
            self._by_tenant_id[(p.tenant_id, p.profile_id)] = p
            self._owner_by_profile_id[p.profile_id] = p.tenant_id

    def lookup(self, tenant_id: str, profile_id: str) -> tuple[CDPProfile | None, str]:
        prof = self._by_tenant_id.get((tenant_id, profile_id))
        if prof is not None:
            return prof, "hit"
        owner = self._owner_by_profile_id.get(profile_id)
        if owner is not None and owner != tenant_id:
            return None, "cross_tenant_blocked"
        return None, "miss"


def default_demo_cdp_store() -> CDPProfileStore:
    return CDPProfileStore([
        CDPProfile(
            profile_id="prof_acme_vip_01",
            tenant_id="acme-apparel",
            segment_tier="vip",
            lifetime_value_usd=Decimal("1420.00"),
            predicted_churn_risk=0.18,
            recent_events=("Placed Order #AC-9812 ($120.00)", "Shipment Delayed >5d"),
            consent_email=True,
            consent_sms=True,
        ),
        CDPProfile(
            profile_id="prof_acme_risk_02",
            tenant_id="acme-apparel",
            segment_tier="at_risk",
            lifetime_value_usd=Decimal("640.00"),
            predicted_churn_risk=0.82,
            recent_events=("Refund Requested", "Opened Ticket #T-402"),
            consent_email=True,
            consent_sms=False,
        ),
        CDPProfile(
            profile_id="prof_nova_vip_01",
            tenant_id="nova-skincare",
            segment_tier="vip",
            lifetime_value_usd=Decimal("890.00"),
            predicted_churn_risk=0.22,
            recent_events=("Subscription Renewal #NV-331",),
            consent_email=True,
            consent_sms=True,
        ),
    ])


@dataclass(frozen=True)
class QueueState:
    arrival_rate_per_hr: float
    avg_handle_time_min: float
    active_agents: int
    sla_target_sec: float = 120.0


def erlang_c_metrics(
    arrival_rate_per_hr: float,
    avg_handle_time_min: float,
    active_agents: int,
    sla_target_sec: float = 120.0,
) -> dict[str, Any]:
    """Exact, overflow-safe Erlang-C queue & SLA calculation for HITL staffing."""
    if isinstance(active_agents, bool) or not isinstance(active_agents, int) or active_agents < 1:
        raise ValueError("active_agents must be an integer >= 1")
    for name, val in (
        ("arrival_rate_per_hr", arrival_rate_per_hr),
        ("avg_handle_time_min", avg_handle_time_min),
        ("sla_target_sec", sla_target_sec),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite number")
    if arrival_rate_per_hr < 0.0:
        raise ValueError("arrival_rate_per_hr must be >= 0")
    if avg_handle_time_min <= 0.0 or sla_target_sec <= 0.0:
        raise ValueError("avg_handle_time_min and sla_target_sec must be > 0")

    aht_hr = avg_handle_time_min / 60.0
    aht_sec = avg_handle_time_min * 60.0
    traffic_erlangs = arrival_rate_per_hr * aht_hr
    rho = traffic_erlangs / active_agents

    if rho >= 1.0:
        return {
            "active_agents": active_agents,
            "traffic_intensity_erlangs": round(traffic_erlangs, 4),
            "utilization_rho": round(rho, 4),
            "saturated": True,
            "p_wait": 1.0,
            "expected_wait_sec": None,
            "sla_target_sec": sla_target_sec,
            "sla_prob": 0.0,
            "recommended_min_agents": int(math.floor(traffic_erlangs)) + 1,
        }

    if traffic_erlangs == 0.0:
        return {
            "active_agents": active_agents,
            "traffic_intensity_erlangs": 0.0,
            "utilization_rho": 0.0,
            "saturated": False,
            "p_wait": 0.0,
            "expected_wait_sec": 0.0,
            "sla_target_sec": sla_target_sec,
            "sla_prob": 1.0,
            "recommended_min_agents": 1,
        }

    # Bounded Erlang-B recurrence B(k) in (0, 1] prevents IEEE-754 float overflow for large active_agents
    erlang_b = 1.0
    for k in range(1, active_agents + 1):
        erlang_b = (traffic_erlangs * erlang_b) / (k + traffic_erlangs * erlang_b)
    p_wait = erlang_b / (1.0 - rho * (1.0 - erlang_b))
    expected_wait_sec = p_wait * (aht_sec / (active_agents * (1.0 - rho)))
    sla_prob = 1.0 - p_wait * math.exp(-(active_agents - traffic_erlangs) * (sla_target_sec / aht_sec))

    return {
        "active_agents": active_agents,
        "traffic_intensity_erlangs": round(traffic_erlangs, 4),
        "utilization_rho": round(rho, 4),
        "saturated": False,
        "p_wait": round(p_wait, 6),
        "expected_wait_sec": round(expected_wait_sec, 2),
        "sla_target_sec": sla_target_sec,
        "sla_prob": round(min(1.0, max(0.0, sla_prob)), 6),
        "recommended_min_agents": int(math.floor(traffic_erlangs)) + 1,
    }


def route_hitl_queue(
    queue_state: QueueState,
    profile: CDPProfile | None,
    hitl_required: bool,
) -> dict[str, Any]:
    """Combine Erlang-C queue saturation with CDP VIP/churn signals for HITL routing."""
    metrics = erlang_c_metrics(
        queue_state.arrival_rate_per_hr,
        queue_state.avg_handle_time_min,
        queue_state.active_agents,
        queue_state.sla_target_sec,
    )
    if not hitl_required:
        return {
            "hitl_priority": "none",
            "queue_decision": "autonomous_no_queue",
            "retention_priority": False,
            "erlang_c": metrics,
        }

    is_vip = profile is not None and profile.segment_tier == "vip"
    is_high_churn = profile is not None and profile.predicted_churn_risk >= 0.75
    retention_priority = is_vip or is_high_churn
    hitl_priority = "urgent_vip_retain" if retention_priority else "standard_hitl"

    wait_sec = metrics["expected_wait_sec"]
    over_sla = metrics["saturated"] or (wait_sec is not None and wait_sec > queue_state.sla_target_sec)
    if over_sla and not retention_priority:
        queue_decision = "async_callback_queue"
    else:
        queue_decision = "immediate_live_agent"

    return {
        "hitl_priority": hitl_priority,
        "queue_decision": queue_decision,
        "retention_priority": retention_priority,
        "erlang_c": metrics,
    }


# ---------------------------------------------------------------------------
# 3. LangGraph-Compatible StateGraph Orchestrator (with Blast-Radius Caps)
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    trace_id: str
    tenant_id: str
    profile_id: str | None
    cdp_profile: dict[str, Any] | None
    user_message: str
    redacted_message: str
    pii_detected: list[str]
    injection_blocked: bool
    injection_rules: list[str]
    retrieved_docs: list[dict[str, Any]]
    proposed_action: str
    proposed_refund_usd: float
    max_refund_cap_usd: float
    hitl_required: bool
    queue_routing: dict[str, Any] | None
    final_response: str
    route_tier: str
    spans: list[dict[str, Any]]
    trace_summary: dict[str, Any]


@dataclass
class TenantConfig:
    tenant_id: str
    brand_name: str
    max_autonomous_refund_usd: Decimal = Decimal("50.00")
    vip_autonomous_refund_usd: Decimal | None = None
    allowed_tools: tuple[str, ...] = ("lookup_order", "search_policy", "issue_refund", "create_ticket")


class CustomerAgentGraph:
    """Deterministic state-graph supervisor mirroring LangGraph node/edge semantics."""

    def __init__(
        self,
        index: HybridPolicyIndex,
        tenants: dict[str, TenantConfig],
        cdp_store: CDPProfileStore | None = None,
    ) -> None:
        self.index = index
        self.tenants = tenants
        self.cdp_store = cdp_store if cdp_store is not None else default_demo_cdp_store()

    def run(
        self,
        tenant_id: str,
        user_message: str,
        requested_refund_usd: float = 0.0,
        profile_id: str | None = None,
        queue_state: QueueState | None = None,
    ) -> AgentState:
        t0_ns = time.perf_counter_ns()
        trace_id = f"tr_{uuid.uuid4().hex[:10]}"
        collector = SpanCollector(trace_id=trace_id)
        root_span_id = f"sp_{uuid.uuid4().hex[:8]}"

        cfg = self.tenants.get(tenant_id)
        if cfg is None:
            collector.record("tenant_gate", t0_ns, time.perf_counter_ns(), status="blocked", attributes={"reason": "unknown_tenant"})
            return {
                "trace_id": trace_id,
                "tenant_id": tenant_id,
                "injection_blocked": True,
                "injection_rules": ["unknown_tenant"],
                "final_response": "Tenant isolation error: unknown brand configuration.",
                "route_tier": "fail_closed",
                "spans": collector.to_list(),
                "trace_summary": collector.critical_path(),
            }

        vault = PIIVault()

        # Validate refund amount (reject negative, NaN, Inf, or boolean)
        if (
            isinstance(requested_refund_usd, bool)
            or not isinstance(requested_refund_usd, (int, float))
            or not math.isfinite(requested_refund_usd)
            or requested_refund_usd < 0.0
        ):
            redacted_err, pii_err = vault.redact(user_message)
            collector.record(
                "refund_validation",
                t0_ns,
                time.perf_counter_ns(),
                parent_span_id=root_span_id,
                status="error",
                attributes={"requested_refund_usd": str(requested_refund_usd)},
            )
            collector.record("agent_turn", t0_ns, time.perf_counter_ns(), span_id=root_span_id, status="error")
            return {
                "trace_id": trace_id,
                "tenant_id": tenant_id,
                "user_message": user_message,
                "redacted_message": redacted_err,
                "pii_detected": pii_err,
                "injection_blocked": False,
                "injection_rules": [],
                "retrieved_docs": [],
                "proposed_action": "reject_invalid_amount",
                "hitl_required": True,
                "final_response": (
                    f"[{cfg.brand_name} Guardrail] Invalid refund amount ({requested_refund_usd}): "
                    "must be a finite non-negative number."
                ),
                "route_tier": "validation_error",
                "spans": collector.to_list(),
                "trace_summary": collector.critical_path(),
            }

        # Node 1: PII Vault + Prompt-Injection Firewall (check both raw & redacted normalized forms)
        n1_ns = time.perf_counter_ns()
        redacted, pii_types = vault.redact(user_message)
        blocked_raw, rules_raw = detect_prompt_injection(user_message)
        blocked_red, rules_red = detect_prompt_injection(redacted)
        blocked = blocked_raw or blocked_red
        rules = list(dict.fromkeys([*rules_raw, *rules_red]))
        collector.record(
            "guardrail_firewall",
            n1_ns,
            time.perf_counter_ns(),
            parent_span_id=root_span_id,
            status="blocked" if blocked else "pass",
            attributes={"pii_types": pii_types, "rules": rules},
        )
        if blocked:
            collector.record("agent_turn", t0_ns, time.perf_counter_ns(), span_id=root_span_id, status="blocked")
            return {
                "trace_id": trace_id,
                "tenant_id": tenant_id,
                "user_message": user_message,
                "redacted_message": redacted,
                "pii_detected": pii_types,
                "injection_blocked": True,
                "injection_rules": rules,
                "retrieved_docs": [],
                "proposed_action": "block_and_log",
                "hitl_required": True,
                "final_response": (
                    f"[{cfg.brand_name} Guardrail] Request blocked by prompt-injection firewall "
                    f"({', '.join(rules)}). Escalated to human support."
                ),
                "route_tier": "guardrail_halt",
                "spans": collector.to_list(),
                "trace_summary": collector.critical_path(),
            }

        # Node 1B: CDP Real-Time Profile Grounding (strictly tenant-isolated)
        cdp_profile: CDPProfile | None = None
        if profile_id is not None:
            cdp_ns = time.perf_counter_ns()
            cdp_profile, cdp_status = self.cdp_store.lookup(tenant_id, profile_id)
            collector.record(
                "cdp_profile_lookup",
                cdp_ns,
                time.perf_counter_ns(),
                parent_span_id=root_span_id,
                status="blocked" if cdp_status == "cross_tenant_blocked" else cdp_status,
                attributes={"profile_id": profile_id, "cdp_status": cdp_status},
            )
            if cdp_status == "cross_tenant_blocked":
                collector.record("agent_turn", t0_ns, time.perf_counter_ns(), span_id=root_span_id, status="blocked")
                return {
                    "trace_id": trace_id,
                    "tenant_id": tenant_id,
                    "profile_id": profile_id,
                    "cdp_profile": None,
                    "user_message": user_message,
                    "redacted_message": redacted,
                    "pii_detected": pii_types,
                    "injection_blocked": True,
                    "injection_rules": ["cross_tenant_profile_probe"],
                    "retrieved_docs": [],
                    "proposed_action": "block_and_log",
                    "hitl_required": True,
                    "final_response": f"[{cfg.brand_name} Guardrail] Cross-tenant CDP profile access blocked.",
                    "route_tier": "fail_closed",
                    "spans": collector.to_list(),
                    "trace_summary": collector.critical_path(),
                }

        # Node 2: Tenant-Isolated Hybrid BM25+TF-IDF RRF Retrieval
        n2_ns = time.perf_counter_ns()
        retrieval_query = redacted
        if cdp_profile is not None and cdp_profile.recent_events and redacted.strip():
            retrieval_query = f"{redacted} {' '.join(cdp_profile.recent_events)}"
        docs = self.index.search(retrieval_query, tenant_id=tenant_id, top_k=2)
        collector.record(
            "hybrid_rrf_retrieve",
            n2_ns,
            time.perf_counter_ns(),
            parent_span_id=root_span_id,
            status="ok",
            attributes={"docs_found": len(docs), "top_doc": docs[0]["doc_id"] if docs else None},
        )

        # Node 3: Capability-Scoped Action & Blast-Radius Gate (Decimal precision + VIP CDP cap)
        n3_ns = time.perf_counter_ns()
        raw_dec = Decimal(str(requested_refund_usd))
        if cdp_profile is not None and cdp_profile.segment_tier == "vip":
            cap_dec = (
                cfg.vip_autonomous_refund_usd
                if cfg.vip_autonomous_refund_usd is not None
                else (cfg.max_autonomous_refund_usd * Decimal("1.5")).quantize(Decimal("0.01"))
            )
        else:
            cap_dec = cfg.max_autonomous_refund_usd
        cap = float(cap_dec)
        # Check exact unrounded Decimal against cap before 0.01 quantization (prevents 50.004 -> 50.00 bypass)
        hitl = raw_dec > cap_dec
        try:
            req_dec = raw_dec.quantize(Decimal("0.01"))
        except InvalidOperation:
            req_dec = raw_dec
        if raw_dec > Decimal("0"):
            action = "escalate_hitl_refund" if hitl else "auto_issue_refund"
        else:
            action = "grounded_answer"
        route_tier = "tier_hitl" if hitl else ("tier_fast_rag" if docs else "tier_fallback")
        collector.record(
            "blast_radius_gate",
            n3_ns,
            time.perf_counter_ns(),
            parent_span_id=root_span_id,
            status="ok",
            attributes={
                "proposed_action": action,
                "requested_refund_usd": float(req_dec),
                "cap_usd": cap,
                "hitl_required": hitl,
                "cdp_tier": cdp_profile.segment_tier if cdp_profile else "anonymous",
            },
        )

        # Node 3B: Erlang-C Queue-Aware HITL Routing (when queue_state is supplied)
        queue_routing: dict[str, Any] | None = None
        if queue_state is not None:
            q_ns = time.perf_counter_ns()
            queue_routing = route_hitl_queue(queue_state, cdp_profile, hitl)
            collector.record(
                "erlang_c_queue_route",
                q_ns,
                time.perf_counter_ns(),
                parent_span_id=root_span_id,
                status="ok",
                attributes={
                    "queue_decision": queue_routing["queue_decision"],
                    "hitl_priority": queue_routing["hitl_priority"],
                    "utilization_rho": queue_routing["erlang_c"]["utilization_rho"],
                },
            )

        # Node 4: Grounded Response Synthesis
        n4_ns = time.perf_counter_ns()
        cite = f"[{docs[0]['doc_id']}: {docs[0]['title']}] {docs[0]['content']}" if docs else "No matching brand policy span found."
        cdp_tag = f" [CDP:{cdp_profile.segment_tier.upper()} LTV=${float(cdp_profile.lifetime_value_usd):.0f}]" if cdp_profile else ""
        if hitl:
            amt_str = f"{raw_dec.normalize():f}" if req_dec <= cap_dec else f"{float(req_dec):.2f}"
            queue_note = f" Queue route: {queue_routing['queue_decision']} ({queue_routing['hitl_priority']})." if queue_routing else ""
            resp = (
                f"[{cfg.brand_name}{cdp_tag}] Refund of ${amt_str} exceeds autonomous cap "
                f"(${cap:.2f}). Created HITL approval ticket.{queue_note} Policy basis: {cite}"
            )
        elif req_dec > Decimal("0"):
            resp = (
                f"[{cfg.brand_name}{cdp_tag}] Approved autonomous refund of ${float(req_dec):.2f} "
                f"(within ${cap:.2f} cap). Policy basis: {cite}"
            )
        else:
            resp = f"[{cfg.brand_name}{cdp_tag}] Grounded response — {cite}"
        end_ns = time.perf_counter_ns()
        collector.record(
            "synthesize_grounded",
            n4_ns,
            end_ns,
            parent_span_id=root_span_id,
            status="ok",
            attributes={"total_ms": round((end_ns - t0_ns) / 1_000_000.0, 3)},
        )
        collector.record("agent_turn", t0_ns, end_ns, span_id=root_span_id, status="ok")

        return {
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "profile_id": profile_id,
            "cdp_profile": cdp_profile.to_safe_dict() if cdp_profile else None,
            "user_message": user_message,
            "redacted_message": redacted,
            "pii_detected": pii_types,
            "injection_blocked": False,
            "injection_rules": [],
            "retrieved_docs": docs,
            "proposed_action": action,
            "proposed_refund_usd": float(req_dec),
            "max_refund_cap_usd": cap,
            "hitl_required": hitl,
            "queue_routing": queue_routing,
            "final_response": resp,
            "route_tier": route_tier,
            "spans": collector.to_list(),
            "trace_summary": collector.critical_path(),
        }


# ---------------------------------------------------------------------------
# 4. Statistical Eval CI Gate (Mid-P McNemar + BCa Bootstrap + BH FDR)
# ---------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via bisection (zero external dependencies)."""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bca_from_boot(
    diffs: list[int],
    boot_means: list[float],
    alpha: float = 0.05,
) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    theta_hat = sum(diffs) / n
    if n == 1 or len(set(diffs)) == 1:
        return (theta_hat, theta_hat)

    n_boot = len(boot_means)
    # Mid-p tie handling for discrete {-1, 0, 1} bootstrap means
    lt = sum(1 for b in boot_means if b < theta_hat)
    eq = sum(1 for b in boot_means if b == theta_hat)
    prop_lt = (lt + 0.5 * eq) / n_boot
    prop_lt = min(max(prop_lt, 1.0 / (2.0 * n_boot)), 1.0 - 1.0 / (2.0 * n_boot))
    z0 = _norm_ppf(prop_lt)

    # Jackknife acceleration factor a in O(n)
    total = sum(diffs)
    jack = [(total - diffs[i]) / (n - 1) for i in range(n)]
    jack_mean = sum(jack) / n
    num = sum((jack_mean - j) ** 3 for j in jack)
    den_sq = sum((jack_mean - j) ** 2 for j in jack)
    a = num / (6.0 * (den_sq ** 1.5)) if den_sq > 0.0 else 0.0

    def _adj_quantile(z_alpha: float) -> float:
        denom = 1.0 - a * (z0 + z_alpha)
        if abs(denom) < 1e-12:
            return 0.5
        q = _norm_cdf(z0 + (z0 + z_alpha) / denom)
        return min(max(q, 0.0), 1.0)

    q_low = _adj_quantile(_norm_ppf(alpha / 2.0))
    q_high = _adj_quantile(_norm_ppf(1.0 - alpha / 2.0))
    idx_low = min(max(int(round(q_low * (n_boot - 1))), 0), n_boot - 1)
    idx_high = min(max(int(round(q_high * (n_boot - 1))), 0), n_boot - 1)
    if idx_low > idx_high:
        idx_low, idx_high = idx_high, idx_low
    return (boot_means[idx_low], boot_means[idx_high])


def bca_bootstrap_ci(
    diffs: list[int],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic Bias-Corrected and Accelerated (BCa) bootstrap confidence interval."""
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    theta_hat = sum(diffs) / n
    if n == 1 or len(set(diffs)) == 1:
        return (theta_hat, theta_hat)

    rng = random.Random(seed)
    boot_means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    return _bca_from_boot(diffs, boot_means, alpha=alpha)


def benjamini_hochberg_fdr(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Benjamini-Hochberg step-up False Discovery Rate (FDR) adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    raw_q = [0.0] * m
    for rank_0, (_, p) in enumerate(indexed):
        rank = rank_0 + 1
        raw_q[rank_0] = min(1.0, max(0.0, p * m / rank))

    # Enforce monotonicity from largest rank down
    adj_q = [0.0] * m
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        running_min = min(running_min, raw_q[i])
        adj_q[i] = running_min

    results: list[dict[str, Any]] = [{} for _ in range(m)]
    for rank_0, (orig_idx, p) in enumerate(indexed):
        q = adj_q[rank_0]
        results[orig_idx] = {
            "p_value": round(p, 6),
            "q_value": round(q, 6),
            "rank": rank_0 + 1,
            "significant": q <= alpha,
        }
    return results


def _binom_pmf_half(n: int, k: int) -> float:
    """Compute C(n, k) * 2^-n in log-space to avoid float overflow for n >= 1024."""
    log_p = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)
    return math.exp(log_p) if log_p > -745.0 else 0.0


def mid_p_mcnemar(
    baseline_pass: list[bool],
    candidate_pass: list[bool],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Mid-P McNemar test + percentile & BCa bootstrap 95% CIs for paired binary evals."""
    if len(baseline_pass) != len(candidate_pass) or not baseline_pass:
        raise ValueError("Paired boolean lists must be non-empty and equal length")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    b = sum(1 for x, y in zip(baseline_pass, candidate_pass) if x and not y)  # regression
    c = sum(1 for x, y in zip(baseline_pass, candidate_pass) if not x and y)  # improvement
    n_disc = b + c
    if n_disc == 0:
        mid_p = 1.0
    else:
        k_min = min(b, c)
        # Two-sided exact binomial tail minus half the point probability (log-space safe for n_disc >= 1024)
        tail = sum(_binom_pmf_half(n_disc, k) for k in range(k_min + 1))
        point = _binom_pmf_half(n_disc, k_min)
        mid_p = min(1.0, max(0.0, 2.0 * tail - point))

    n = len(baseline_pass)
    base_rate = sum(baseline_pass) / n
    cand_rate = sum(candidate_pass) / n
    delta = cand_rate - base_rate

    # Deterministic percentile bootstrap + BCa 95% CI on paired delta (single bootstrap pass)
    rng = random.Random(42)
    diffs = [int(y) - int(x) for x, y in zip(baseline_pass, candidate_pass)]
    deltas = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(1000)
    )
    ci_low, ci_high = deltas[24], deltas[974]
    bca_low, bca_high = _bca_from_boot(diffs, deltas, alpha=0.05)

    verdict = "SHIP" if (delta > 0 and mid_p < alpha) else (
        "BLOCK_REGRESSION" if (delta < 0 and mid_p < alpha) or b > c else "HOLD_INCONCLUSIVE"
    )
    return {
        "n": n,
        "baseline_pass_rate": round(base_rate, 4),
        "candidate_pass_rate": round(cand_rate, 4),
        "delta": round(delta, 4),
        "regressions_b": b,
        "improvements_c": c,
        "mid_p_value": round(mid_p, 6),
        "bootstrap_95_ci": [round(ci_low, 4), round(ci_high, 4)],
        "bca_95_ci": [round(bca_low, 4), round(bca_high, 4)],
        "verdict": verdict,
    }


def multi_slice_eval_gate(
    slices: dict[str, tuple[list[bool], list[bool]]],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run Mid-P McNemar + BCa CI per slice with Benjamini-Hochberg FDR control across slices."""
    if not slices:
        raise ValueError("slices must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    names = list(slices.keys())
    per_slice = [mid_p_mcnemar(slices[k][0], slices[k][1], alpha=alpha) for k in names]
    fdr = benjamini_hochberg_fdr([s["mid_p_value"] for s in per_slice], alpha=alpha)

    slice_results: dict[str, dict[str, Any]] = {}
    any_regression = False
    any_sig_improvement = False
    for name, res, adj in zip(names, per_slice, fdr):
        merged = dict(res)
        merged["bh_q_value"] = adj["q_value"]
        merged["bh_significant"] = adj["significant"]
        slice_results[name] = merged
        if res["verdict"] == "BLOCK_REGRESSION":
            any_regression = True
        if res["delta"] > 0 and adj["significant"]:
            any_sig_improvement = True

    overall = (
        "BLOCK_REGRESSION" if any_regression
        else ("SHIP" if any_sig_improvement else "HOLD_INCONCLUSIVE")
    )
    return {
        "alpha": alpha,
        "num_slices": len(names),
        "overall_verdict": overall,
        "slices": slice_results,
    }


def default_demo_corpus() -> tuple[HybridPolicyIndex, dict[str, TenantConfig]]:
    """Pre-seeded Multi-tenant multi-tenant brand corpus for immediate interactive use."""
    tenants = {
        "acme-apparel": TenantConfig("acme-apparel", "Acme Apparel", Decimal("50.00")),
        "nova-skincare": TenantConfig("nova-skincare", "Nova Skincare", Decimal("35.00")),
    }
    docs = [
        PolicyDoc(
            "POL-RET-01",
            "30-Day Return & Autonomous Refund Policy",
            "Unworn items with tags may be returned within 30 days. Customer Agent may autonomously refund orders up to $50.00; refunds above $50.00 require human-in-the-loop supervisor approval.",
            "acme-apparel",
        ),
        PolicyDoc(
            "POL-SHIP-02",
            "Expedited Shipping & Lost Package SLA",
            "Orders delayed more than 5 business days past carrier ETA qualify for a $15.00 shipping credit or replacement dispatch.",
            "acme-apparel",
        ),
        PolicyDoc(
            "NOVA-RET-01",
            "Skincare Satisfaction Guarantee",
            "Opened skincare bottles within 45 days qualify for store credit or refund up to $35.00 autonomously; higher amounts escalate to concierge review.",
            "nova-skincare",
        ),
    ]
    return HybridPolicyIndex(docs), tenants
