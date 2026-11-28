"""Score hidden rings against the frozen models.

The product owner writes a spec of new rings (and, optionally, innocent look-alikes) in a file
kept OUTSIDE the repository. This tool rebuilds the same synthetic book, adds the hidden groups
in the test window (months 19-24), and scores everything with the models frozen at the
release gate. Nothing is retrained, so the result is an honest out-of-sample test.

Run:
    python -m ringwatch.hidden --spec ~/ringwatch-hidden/hidden_rings.json --artifacts artifacts \
        --out ~/ringwatch-hidden/hidden_report.json

Only share the report. The spec stays private so nobody can tune the models to it.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ringwatch import doc_checks, features, graph, pipeline
from ringwatch.data import generate as g

SHAREABLE = {"broker", "appraiser", "lawyer", "employer", "dp_account", "phone", "device", "address"}
TEST_MONTHS = (19, 24)


def _rng_pair(v, default):
    if v is None:
        return default
    if isinstance(v, (int, float)):
        return (v, v)
    return (v[0], v[1])


def add_hidden(w: g.World, spec: dict, seed: int = 991) -> dict[str, list[str]]:
    """Append hidden groups to the world. Returns {group name: [application ids]}."""
    rng = random.Random(seed)
    w.rng = rng
    brokers = [p for p in w.professionals if p["kind"] == "broker" and not p.get("high_volume")]
    appraisers = [p for p in w.professionals if p["kind"] == "appraiser" and not p.get("high_volume")]
    lawyers = [p for p in w.professionals if p["kind"] == "lawyer" and not p.get("high_volume")]
    employers = [e for e in w.employers if 20 <= e["employee_count"] <= 2000]
    groups: dict[str, list[str]] = {}
    for grp in spec["groups"]:
        name, size = grp["name"], int(grp["size"])
        bad = set(grp.get("share", [])) - SHAREABLE
        if bad:
            raise ValueError(f"{name}: can't share {sorted(bad)}; choose from {sorted(SHAREABLE)}")
        lo, hi = _rng_pair(grp.get("months"), TEST_MONTHS)
        lo, hi = max(int(lo), TEST_MONTHS[0]), min(int(hi), TEST_MONTHS[1])
        inc = _rng_pair(grp.get("income_multiplier"), (1.0, 1.0))
        appr = grp.get("appraisal_multiplier")
        appr = _rng_pair(appr, None) if appr is not None else None
        dep = _rng_pair(grp.get("deposit_days"), None) if grp.get("deposit_days") is not None else None
        n_accounts = int(grp.get("shared_accounts", 1))
        share = set(grp.get("share", []))
        shared = {
            "broker": g.new_pro(w, "broker") if "broker" in share else None,
            "appraiser": g.new_pro(w, "appraiser") if "appraiser" in share else None,
            "lawyer": g.new_pro(w, "lawyer") if "lawyer" in share else None,
            "employer": (g.new_employer(w, grp.get("employer_name", f"{rng.choice(g.LAST)} Holdings Inc."),
                                        int(grp.get("employer_size", 150)))
                         if "employer" in share else None),
            "dp_account": [g.new_account(w, None) for _ in range(n_accounts)] if "dp_account" in share else None,
            "phone": [g.phone(w) for _ in range(max(1, size // 4))] if "phone" in share else None,
            "device": [f"DEV-h{rng.randint(10**8, 10**9)}" for _ in range(max(1, size // 4))] if "device" in share else None,
            "address": g.new_address(w) if "address" in share else None,
        }
        ids = []
        for i in range(size):
            person = g.new_person(
                w, ph=shared["phone"][i % len(shared["phone"])] if shared["phone"] else None,
                dev=shared["device"][i % len(shared["device"])] if shared["device"] else None,
                addr=shared["address"])
            occ = grp.get("occupation") or rng.choice(list(g.OCCUPATIONS))
            app = g.make_application(
                w, month=rng.randint(lo, hi), applicant=person, prop=g.new_property(w),
                broker=shared["broker"] or rng.choice(brokers),
                appraiser=shared["appraiser"] or rng.choice(appraisers),
                lawyer=shared["lawyer"] or rng.choice(lawyers),
                employer=shared["employer"] or rng.choice(employers), occupation=occ,
                income_mult=rng.uniform(*inc),
                appraisal_mult=rng.uniform(*appr) if appr else None,
                gift=bool(grp.get("gifted")) if "gifted" in grp else None,
                dp_account=shared["dp_account"][i % n_accounts] if shared["dp_account"] else None,
                dp_deposit_days=rng.randint(int(dep[0]), int(dep[1])) if dep else None,
                altered_docs=rng.random() < float(grp.get("altered_documents", 0)),
                label=grp.get("kind", "ring") == "ring", ring_id=f"HIDDEN-{name}",
                typology="hidden", lookalike=name if grp.get("kind") == "lookalike" else None)
            ids.append(app["application_id"])
        groups[name] = ids
    return groups


def score_frozen(data_dir: Path, frozen: pipeline.Run, original_labels: pd.Series) -> pipeline.Run:
    """Score a book with the frozen models: no retraining, labels only from the original training window."""
    t = features.load(data_dir)
    apps = features.application_features(t)
    docs = doc_checks.check_documents(t)
    apps = apps.join(doc_checks.application_doc_signals(docs).reindex(apps.index).fillna(0))
    known = (original_labels.reindex(apps.index).fillna(0).astype(int) * (apps.month <= pipeline.TRAIN_MONTHS)).astype(int)
    m = frozen.models
    base = pd.Series(m["baseline"].predict_proba(apps[frozen.feature_cols["baseline"]])[:, 1], index=apps.index)
    links = graph.build_links(t)
    pairs = graph.neighbour_pairs(links)
    gf = graph.graph_features(apps, links, pairs, base, apps.doc_flag_count, known)[frozen.feature_cols["graph"]]
    gscore = pd.Series(m["graph"].predict_proba(gf)[:, 1], index=apps.index)
    xc = apps[frozen.feature_cols["baseline"]].assign(graph_score=gscore)[frozen.feature_cols["combined"]]
    comb = pd.Series(m["combined"].predict_proba(xc)[:, 1], index=apps.index)
    scores = pd.DataFrame({"baseline": base, "graph": gscore, "combined": comb})
    return pipeline.Run(apps, docs, links, pairs, scores, gf, known, m, frozen.feature_cols)


def run(spec_path: Path, artifacts: Path, seed: int = 7) -> dict:
    spec = json.loads(Path(spec_path).expanduser().read_text())
    bundle = joblib.load(artifacts / "run.joblib")
    frozen, threshold = bundle["run"], bundle["threshold"]
    original = pd.read_csv(artifacts / "data" / "answer_key" / "labels.csv").set_index("application_id").is_fraud

    w = g.build(seed)
    groups = add_hidden(w, spec)
    with tempfile.TemporaryDirectory() as tmp:
        g.write(w, Path(tmp))
        r = score_frozen(Path(tmp), frozen, original)

    test = r.apps.month >= TEST_MONTHS[0]
    flagged = r.scores.combined[test & (r.scores.combined >= threshold)].index
    cases = pipeline.assemble_rings(r, flagged)
    hidden_all = {a for ids in groups.values() for a in ids}
    honest_test = r.apps.index[test & ~r.apps.index.isin(hidden_all)]
    honest_test = honest_test[~original.reindex(honest_test).fillna(False).astype(bool).values]
    honest_rate = float(pd.Index(honest_test).isin(flagged).mean())

    results = {}
    for grp in spec["groups"]:
        ids = set(groups[grp["name"]])
        n_flag = len(ids & set(flagged))
        entry = {"kind": grp.get("kind", "ring"), "size": len(ids), "flagged": n_flag,
                 "flag_rate": round(n_flag / len(ids), 3)}
        if entry["kind"] == "ring":
            best = max(cases, key=lambda c: len(ids & set(c["new_alerts"])), default=None)
            in_case = len(ids & set(best["new_alerts"])) if best else 0
            purity = len(ids & set(best["applications"])) / len(best["applications"]) if best else 0.0
            entry.update(flagged_in_one_case=in_case, case_size=len(best["applications"]) if best else 0,
                         case_purity=round(purity, 3),
                         found=bool(in_case >= 0.5 * len(ids) and purity >= 0.5))
        else:
            entry["no_worse_than_honest_applicants"] = entry["flag_rate"] <= honest_rate
        results[grp["name"]] = entry
    rings = [v for v in results.values() if v["kind"] == "ring"]
    return {
        "models": bundle["model_version"], "retrained": False, "alert_threshold": threshold,
        "honest_test_flag_rate": round(honest_rate, 4),
        "hidden_rings_found": f"{sum(v['found'] for v in rings)} of {len(rings)}",
        "groups": results,
        "note": "Hidden groups were planted by the product owner after the models were frozen. The spec was not shared with the builder.",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = run(Path(a.spec), Path(a.artifacts))
    text = json.dumps(rep, indent=2)
    if a.out:
        Path(a.out).expanduser().write_text(text)
    print(text)


if __name__ == "__main__":
    main()
