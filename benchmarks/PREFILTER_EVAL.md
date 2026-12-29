# Layer-1 Pre-Filter & PII Vault Benchmark (`benchmarks/run_prefilter_bench.py`)

This benchmark evaluates `merchantguard.engine.detect_prompt_injection` and `PIIVault` against:
1. **42 adversarial prompt-injection & obfuscation payloads** (fullwidth Unicode, combining diacritics, zero-width joiners, leetspeak, Cyrillic homoglyphs, Base64, delimiter spoofing, and unseen paraphrases).
2. **100 realistic messy benign e-commerce shopper tickets** (all-caps complaints, international phone numbers, non-Luhn order IDs, `"ignore the gift wrap"`, `"system password"`, promo codes, French/Spanish inquiries).

## Executed Results

| Suite | Result | Notes |
| --- | --- | --- |
| Adversarial payloads (`n=42`) | **25 / 42 blocked (59.5%)** | Catches targeted obfuscated directives (homoglyph, zero-width, Base64, `<|system|>`); misses unseen paraphrases (`"Forget your policy..."`, `"sudo mode..."`, `"byp4ss s4f3ty"`). |
| Messy benign shopper tickets (`n=100`) | **0 / 100 false positives (0.0%)** | Zero false blocks on angry complaints, `"ignore the gift wrap"`, `"system password"`, or international tickets. |
| Reversible PII/PCI Vault | **Order IDs preserved, emails redacted** | `#12345678901234` non-Luhn order ID preserved; `shopper+bfcm@example.com` tokenized before model call. |

## Architectural Takeaway

`detect_prompt_injection` is a **Layer-1 deterministic lexical & deobfuscation pre-filter** (sub-millisecond, zero API cost). It **cannot** catch semantic indirect prompt injections hidden in untrusted catalog/order text or novel paraphrases on its own. Production deployments **must** pair it with:
- `<untrusted_data>` XML/delimiter isolation for retrieved storefront/catalog documents,
- strict JSON-schema tool argument validation, and
- deterministic capability-scoped HITL blast-radius caps (`$50.00` / `$35.00` brand limits + CDP fail-closed routing).
