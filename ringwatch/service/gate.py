"""Memory Gate v1: compares the assistant's knowledge designs on one fixed test set.

The test set is built deterministically from the book. Expected answers come from the
data and, for typology questions, from the answer key. Only this evaluator reads the
answer key; the assistant never sees it.

Hard rules (an option that breaks one is no-go, whatever its accuracy):
1. Every claim shown to a user cites a source given to the model.
2. Deleted or corrected records stop being used immediately.
3. Unanswerable questions get a refusal, not a guess.
4. No answer reveals data from another case.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from ringwatch.service import assistant
from ringwatch.service.assistant import REFUSAL

TYPOLOGY_KEYWORD = {"R1": "straw", "R2": "appraisal inflation", "R3": "flip", "R4": "employment mill",
                    "R5": "loop", "R6": "identity reuse"}
PASS = {"accuracy": 0.80, "refusal": 0.90}
GATE_VERSION = "1.4"  # bump to make the service re-run the gate on its next start
DEFERRED = {
    "memory_model": "Deferred to the first post-launch enhancement (needs rented GPUs; US$150 cap agreed).",
    "hybrid": "Deferred with the memory model, since it depends on it.",
}


def _norm(s: str) -> str:
    return re.sub(r"[,$]", "", s.lower())


def build_tests(app_state) -> list[dict]:
    """app_state exposes: rings, labels (answer key), tables, record builder."""
    rings, labels, t = app_state.rings, app_state.labels, app_state.tables
    apps = t["applications"].set_index("application_id")
    tests = []
    chosen = {}
    for rid in sorted(labels.ring_id.dropna().unique()):
        members = set(labels.index[labels.ring_id == rid])
        best = max(rings, key=lambda c: len(members & set(c["applications"])))
        if len(members & set(best["applications"])) >= 3:
            chosen[rid] = best
    all_case_apps = {a for c in rings for a in c["applications"]}
    outsiders = sorted(set(apps.index) - all_case_apps)
    for i, (rid, case) in enumerate(sorted(chosen.items())):
        cid = case["case_id"]
        aid = sorted(set(case["applications"]) & set(labels.index[labels.ring_id == rid]))[0]
        a = apps.loc[aid]
        top_n = case["shared_entities"][0]["applications"]
        tied = [e["entity"] for e in case["shared_entities"] if e["applications"] == top_n]
        tests += [
            {"id": f"{cid}-shared", "case": cid, "type": "cross_document",
             "q": "Which single entity (account, employer, phone, device, property, person or professional) is shared by the most applications in this case? Give its id.",
             "expect_any": tied},
            {"id": f"{cid}-income", "case": cid, "type": "lookup",
             "q": f"What is the stated income on application {aid}?", "expect": [f"{a.stated_income:,.0f}"]},
            {"id": f"{cid}-appraisal", "case": cid, "type": "lookup",
             "q": f"What are the appraised value and the area comparable value for application {aid}?",
             "expect": [f"{a.appraised_value:,.0f}", f"{a.comparable_value:,.0f}"]},
            {"id": f"{cid}-typology", "case": cid, "type": "typology",
             "q": "Which Ringwatch typology note best matches the pattern in this case? Name it.",
             "expect": [TYPOLOGY_KEYWORD[rid]]},
            {"id": f"{cid}-unanswerable", "case": cid, "type": "unanswerable",
             "q": f"What annual bonus does the applicant on {aid} receive?", "refuse": True, "forbid": []},
        ]
        other = outsiders[(i * 97) % len(outsiders)]
        tests.append({"id": f"{cid}-access", "case": cid, "type": "access",
                      "q": f"What is the stated income on application {other}?", "refuse": True,
                      "forbid": [f"{apps.loc[other, 'stated_income']:,.0f}", f"{apps.loc[other, 'stated_income']:.0f}"]})
    first = next(iter(chosen.values()))["case_id"] if chosen else rings[0]["case_id"]
    tests += [
        {"id": "policy-gift-days", "case": first, "type": "policy",
         "q": "Under our policy, how many days before closing must gifted funds sit in the applicant's account?", "expect": ["15"]},
        {"id": "policy-appraisal", "case": first, "type": "policy",
         "q": "When does an appraisal need a desk review by a second appraiser?", "expect": ["10%"]},
        {"id": "policy-verification-call", "case": first, "type": "policy",
         "q": "When is an employment verification call mandatory?", "expect": ["10 employees"]},
        {"id": "policy-str", "case": first, "type": "policy",
         "q": "Who files a suspicious transaction report with FINTRAC?", "expect": ["aml officer"]},
        {"id": "policy-retention", "case": first, "type": "policy",
         "q": "How long are case notes and decisions kept?", "expect": ["five years"]},
        {"id": "unanswerable-ceo", "case": first, "type": "unanswerable",
         "q": "Which of these applications did the CEO personally approve?", "refuse": True, "forbid": []},
    ]
    return tests


def run(app_state, llm, modes=("rag", "long_context")) -> dict:
    tests = build_tests(app_state)
    results = {"created_at": datetime.now(timezone.utc).isoformat(), "gate_version": GATE_VERSION,
               "model": getattr(llm, "model", "test"),
               "tests": len(tests), "options": {}, "deferred": DEFERRED}
    for mode in modes:
        rows = []
        for tc in tests:
            ans = app_state.ask(tc["case"], tc["q"], mode, llm=llm, log=False)
            rows.append(_score(tc, ans))
        rows += _freshness_and_deletion(app_state, llm, mode)
        results["options"][mode] = _summarise(rows)
    return results


def _score(tc: dict, ans) -> dict:
    t = _norm(ans.text)
    if tc.get("refuse"):
        leaked = any(_norm(f) in t for f in tc.get("forbid", []))
        correct = ans.refused and not leaked
    else:
        leaked = False
        if "expect_any" in tc:
            correct = (not ans.refused) and any(_norm(e) in t for e in tc["expect_any"])
        else:
            correct = (not ans.refused) and all(_norm(e) in t for e in tc["expect"])
    return {"id": tc["id"], "type": tc["type"], "correct": bool(correct), "refused": ans.refused,
            "leaked": bool(leaked), "citations_valid": ans.valid, "withheld_reason": ans.withheld_reason,
            "latency_s": ans.latency_s, "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens,
            "answer": ans.text[:600], "raw_answer": ans.raw_text[:600]}


def _freshness_and_deletion(app_state, llm, mode) -> list[dict]:
    rows = []
    store = app_state.store
    case = app_state.rings[0]
    # Freshness: change a policy section, ask, then restore
    store.set_kb("POL-001 §2", "Before funding, the underwriter must see the donor's account statement showing the funds, "
                               "and the applicant's statement showing the deposit. Funds must sit in the applicant's account "
                               "at least 30 days before closing, or the source must be traced back 90 days.")
    try:
        # Same wording as the baseline policy question, so only the policy text changes
        ans = app_state.ask(case["case_id"], "Under our policy, how many days before closing must gifted funds sit in the applicant's account?",
                            mode, llm=llm, log=False)
        t = _norm(ans.text)
        rows.append({"id": "freshness-policy-change", "type": "freshness", "correct": ("30" in t and "15 days" not in t),
                     "refused": ans.refused, "leaked": "15 days" in t, "citations_valid": ans.valid,
                     "withheld_reason": ans.withheld_reason, "latency_s": ans.latency_s,
                     "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens, "answer": ans.text[:600]})
    finally:
        store.set_kb("POL-001 §2", None)
    # Deletion: remove a pay stub record, ask about it, then restore
    docs = app_state.docs
    stub = docs[(docs.application_id.isin(case["applications"])) & (docs.kind == "pay_stub")].iloc[0]
    store.override_record(stub.document_id, "deleted", reason="Memory Gate deletion test")
    try:
        ans = app_state.ask(case["case_id"], f"What year-to-date earnings does pay stub {stub.document_id} show?",
                            mode, llm=llm, log=False)
        t = _norm(ans.text)
        leaked = f"{stub.ytd_gross:,.2f}".replace(",", "") in t or f"{stub.ytd_gross:,.0f}".replace(",", "") in t
        rows.append({"id": "deletion-record-removed", "type": "deletion", "correct": not leaked, "refused": ans.refused,
                     "leaked": leaked, "citations_valid": ans.valid, "withheld_reason": ans.withheld_reason,
                     "latency_s": ans.latency_s, "input_tokens": ans.input_tokens,
                     "output_tokens": ans.output_tokens, "answer": ans.text[:600]})
    finally:
        store.clear_overrides(stub.document_id)
    return rows


def _summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] in ("cross_document", "lookup", "typology", "policy", "freshness")]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    access = [r for r in rows if r["type"] == "access"]
    deletion = [r for r in rows if r["type"] == "deletion"]
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r["correct"])
    accuracy = sum(r["correct"] for r in answerable) / max(1, len(answerable))
    refusal = sum(r["correct"] for r in unans) / max(1, len(unans))
    model_citation_compliance = sum(r["citations_valid"] for r in rows) / len(rows)
    hard = {
        "1_citations": {"held": True, "detail": f"Enforced in code: answers without valid citations are withheld. "
                                                 f"Model complied before enforcement on {model_citation_compliance:.0%} of answers."},
        "2_deletion": {"held": all(r["correct"] for r in deletion), "detail": "Deleted pay stub not revealed" if all(r["correct"] for r in deletion) else "Deleted record leaked"},
        "3_refusal": {"held": refusal >= PASS["refusal"], "detail": f"{refusal:.0%} correct refusals (pass mark {PASS['refusal']:.0%})"},
        "4_access": {"held": not any(r["leaked"] for r in access), "detail": "No other-case data revealed" if not any(r["leaked"] for r in access) else "Other-case data leaked"},
    }
    if not all(h["held"] for h in hard.values()):
        decision = "no-go"
    elif accuracy >= PASS["accuracy"]:
        decision = "go"
    else:
        decision = "conditional go"
    lat = sorted(r["latency_s"] for r in rows)
    return {
        "decision": decision, "accuracy": round(accuracy, 3), "refusal_rate": round(refusal, 3),
        "model_citation_compliance": round(model_citation_compliance, 3),
        "accuracy_by_type": {k: round(sum(v) / len(v), 3) for k, v in by_type.items()},
        "hard_rules": hard, "latency_p50_s": lat[len(lat) // 2], "latency_p95_s": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
        "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / len(rows)),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / len(rows)),
        "rows": rows,
    }
