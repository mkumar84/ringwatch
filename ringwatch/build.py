"""Build everything the API serves: data, frozen models, scores, ring cases, reasons,
evaluation report and the knowledge base. Deterministic for a given seed.

Run:  python -m ringwatch.build --out artifacts
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from ringwatch import evaluate, graph, pipeline
from ringwatch.data import generate

MODEL_VERSION = "2026.11.28-r2"


def build(out: Path, seed: int = 7) -> dict:
    data = out / "data"
    generate.write(generate.build(seed), data)
    report = evaluate.evaluate(str(data), str(out))
    labels = pd.read_csv(data / "answer_key" / "labels.csv").set_index("application_id")
    r = pipeline.run(data, labels.is_fraud)

    book_alerts = r.scores.combined.sort_values(ascending=False).head(evaluate.BOOK_ALERT_BUDGET).index
    rings = pipeline.assemble_rings(r, book_alerts)
    reasons = {}
    for app_id in set(book_alerts) | {a for c in rings for a in c["applications"]}:
        reasons[app_id] = {
            "model": pipeline.feature_reasons(r, app_id),
            "links": graph.explain_links(app_id, r.pairs, r.known_fraud, r.apps),
            "documents": sorted({x for xs in r.docs[r.docs.application_id == app_id].reasons for x in xs}),
        }
    # Live checks use the fitted model, so the threshold comes from its scores in the test window
    test = r.apps.month > pipeline.TRAIN_MONTHS
    threshold = float(r.scores.combined[test].sort_values(ascending=False).iloc[evaluate.TEST_ALERT_BUDGET - 1])
    joblib.dump({"run": r, "threshold": threshold, "model_version": MODEL_VERSION}, out / "run.joblib", compress=3)
    (out / "rings.json").write_text(json.dumps(rings, indent=2))
    (out / "reasons.json").write_text(json.dumps(reasons, indent=2))
    fingerprint = hashlib.sha256((out / "evaluation.json").read_bytes()).hexdigest()[:12]
    manifest = {
        "model_version": MODEL_VERSION, "seed": seed, "built_at": datetime.now(timezone.utc).isoformat(),
        "alert_threshold": threshold, "ring_cases": len(rings), "evaluation_fingerprint": fingerprint,
        "gate_passed": report["all_passed"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(json.dumps(build(Path(a.out), a.seed), indent=2))
