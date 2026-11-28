"""Evaluation against the pass marks set in the PRD before any model was trained.

Test design: train on months 1-18, test on months 19-24. Labels for months
19-24 are never shown to any model. Ring detection runs over the whole book
with out-of-fold scores, as a batch investigation would.

Run:  python -m ringwatch.evaluate --data data/generated --out reports
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ringwatch import pipeline

TEST_ALERT_BUDGET = 100      # alerts reviewed in the 6-month test window
BOOK_ALERT_BUDGET = 400      # same review rate across the 24-month book

PASS_MARKS = {
    "rings_found": ("Planted rings found (half their members flagged in one case, and that case mostly the ring)", ">=", 5),
    "precision_lift": ("Top-100 precision, combined vs. baseline (relative improvement)", ">=", 0.10),
    "lookalike_flag_rate": ("Look-alike applications flagged", "<", 0.02),
    "fraud_caught_before_funding": ("Test-window fraud flagged before funding", ">=", 0.70),
    "altered_docs_detected": ("Planted altered income documents detected", ">=", 0.85),
    "doc_false_match_rate": ("Honest income documents falsely flagged", "<", 0.03),
    "fairness_max_ratio": ("Largest flag-rate ratio across proxy groups (non-fraud applications)", "<=", 1.25),
}


def _passes(v, op, mark):
    return {">=": v >= mark, "<": v < mark, "<=": v <= mark}[op]


def evaluate(data_dir: str, out_dir: str | None = None) -> dict:
    d = Path(data_dir)
    labels_df = pd.read_csv(d / "answer_key" / "labels.csv").set_index("application_id")
    r = pipeline.run(d, labels_df.is_fraud)
    apps, s = r.apps, r.scores
    y = labels_df.is_fraud.reindex(apps.index).astype(int)
    test = apps.month > pipeline.TRAIN_MONTHS

    def top(col, idx, k):
        return s.loc[idx, col].sort_values(ascending=False).head(k).index

    test_idx = apps.index[test]
    base_alerts = top("baseline", test_idx, TEST_ALERT_BUDGET)
    comb_alerts = top("combined", test_idx, TEST_ALERT_BUDGET)
    graph_alerts = top("graph", test_idx, TEST_ALERT_BUDGET)
    p_base = y[base_alerts].mean()
    p_comb = y[comb_alerts].mean()
    p_graph = y[graph_alerts].mean()

    # Ring detection over the full book
    book_alerts = top("combined", apps.index, BOOK_ALERT_BUDGET)
    rings = pipeline.assemble_rings(r, book_alerts)
    ring_results = {}
    for rid, members in labels_df[labels_df.ring_id.notna()].groupby("ring_id").groups.items():
        members = set(members)
        best_case = max(rings, key=lambda c: len(members & set(c["new_alerts"])), default=None)
        best = len(members & set(best_case["new_alerts"])) if best_case else 0
        purity = (len(members & set(best_case["applications"])) / len(best_case["applications"])) if best_case else 0.0
        ring_results[rid] = {"members": len(members), "flagged_in_one_case": best,
                             "case_id": best_case["case_id"] if best_case else None,
                             "case_size": len(best_case["applications"]) if best_case else 0,
                             "case_purity": round(purity, 3),
                             "found": best >= 0.5 * len(members) and purity >= 0.5}

    la = labels_df.lookalike.reindex(apps.index)
    la_test = test_idx[la[test_idx].notna()]
    la_rate = float(pd.Index(la_test).isin(comb_alerts).mean())
    la_by_group = {g: float(pd.Index(ix).isin(comb_alerts).mean())
                   for g, ix in la[la_test].groupby(la[la_test]).groups.items()}

    test_fraud = test_idx[y[test_idx] == 1]
    caught = float(pd.Index(test_fraud).isin(comb_alerts).mean())

    docs = r.docs
    income_docs = docs[docs.kind.isin(["pay_stub", "employer_letter"])]
    altered = labels_df.altered_documents.reindex(income_docs.application_id).fillna(False).astype(bool).values
    app_level = income_docs.assign(altered=altered).groupby("application_id").agg(altered=("altered", "max"),
                                                                                 flagged=("flagged", "max"))
    detected = float(app_level[app_level.altered].flagged.mean())
    honest_docs = income_docs[~altered]
    false_rate = float(honest_docs.flagged.mean())

    people = pd.read_csv(d / "people.csv").set_index("person_id")
    nf = test_idx[y[test_idx] == 0]
    flagged_nf = pd.Series(pd.Index(nf).isin(comb_alerts), index=nf)
    groups = {}
    for proxy in ["newcomer", "student"]:
        g = apps.loc[nf, "applicant_id"].map(people[proxy]).astype(bool)
        rate_in, rate_out = flagged_nf[g].mean(), flagged_nf[~g].mean()
        n_in = int(g.sum())
        ratio = (rate_in / rate_out) if rate_out > 0 else (float("inf") if rate_in > 0 else 1.0)
        groups[proxy] = {"flag_rate_in_group": float(rate_in), "flag_rate_rest": float(rate_out),
                         "ratio": float(ratio), "non_fraud_in_group": n_in,
                         "flagged_in_group": int(flagged_nf[g].sum())}
    max_ratio = max(v["ratio"] for v in groups.values())

    metrics = {
        "rings_found": sum(v["found"] for v in ring_results.values()),
        "precision_lift": float((p_comb - p_base) / p_base) if p_base else float("inf"),
        "lookalike_flag_rate": la_rate,
        "fraud_caught_before_funding": caught,
        "altered_docs_detected": detected,
        "doc_false_match_rate": false_rate,
        "fairness_max_ratio": float(max_ratio),
    }
    gate = {k: {"label": PASS_MARKS[k][0], "value": metrics[k], "pass_mark": f"{PASS_MARKS[k][1]} {PASS_MARKS[k][2]}",
                "passed": bool(_passes(metrics[k], PASS_MARKS[k][1], PASS_MARKS[k][2]))} for k in metrics}
    report = {
        "data": {"applications": int(len(apps)), "test_applications": int(test.sum()),
                 "test_fraud": int(y[test].sum()), "train_months": pipeline.TRAIN_MONTHS},
        "precision_top100": {"baseline": float(p_base), "graph_only": float(p_graph), "combined": float(p_comb)},
        "gate": gate,
        "rings": ring_results,
        "lookalikes_by_group": la_by_group,
        "fairness": groups,
        "ring_cases": len(rings),
        "all_passed": all(v["passed"] for v in gate.values()),
        "notes": [
            "Synthetic data; results show the method works on planted patterns, not real-world performance.",
            "Investigator time per case and assistant metrics are measured separately.",
        ],
    }
    if out_dir:
        o = Path(out_dir)
        pipeline.save_outputs(r, o, BOOK_ALERT_BUDGET, rings)
        (o / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/generated")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    rep = evaluate(a.data, a.out)
    print(json.dumps({k: rep[k] for k in ["precision_top100", "gate", "rings", "fairness", "lookalikes_by_group"]}, indent=2))


if __name__ == "__main__":
    main()
