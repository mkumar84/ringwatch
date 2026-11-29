"""Live stage checks for a new or updated application.

The graph scores of existing parties are precomputed, so a live check only has to find the
new application's direct neighbours and aggregate their stored scores (milliseconds), which
closes the real-time gap Uber's batch-only design left open.
"""
from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ringwatch import features, graph, pipeline
from ringwatch.data.generate import OCCUPATIONS

STAGES = ("application", "documents", "appraisal", "pre_closing")


class PayStub(BaseModel):
    gross_per_period: float
    ytd_gross: float
    periods_ytd: int
    producer: str = "PayrollPro 7.2"
    font: str = "Helvetica"


class EmployerLetter(BaseModel):
    template_fingerprint: str


class ScoreRequest(BaseModel):
    stage: str = Field("application", description="application | documents | appraisal | pre_closing")
    application_id: str | None = None
    application_date: date = Field(default_factory=date.today)
    applicant_id: str
    credit_score: int
    co_applicant_id: str | None = None
    occupation: str
    employer_id: str
    stated_income: float
    time_at_employer_months: int
    purchase_price: float
    comparable_value: float
    appraised_value: float | None = None
    loan_amount: float
    down_payment_gifted: bool = False
    down_payment_account_id: str
    down_payment_deposit_days_before_closing: int = 120
    property_id: str
    broker_id: str
    appraiser_id: str
    lawyer_id: str
    phone: str
    device_id: str
    address_id: str | None = None
    channel: str = "broker"
    pay_stub: PayStub | None = None
    employer_letter: EmployerLetter | None = None


CONDITIONS = {
    "income": "Verify employment by phone using an independently found number, and obtain two years of notices of assessment (POL-002 §1–2).",
    "gift": "Confirm the gift letter and trace the gifted funds back 90 days (POL-001 §1–2).",
    "appraisal": "Order a desk review by a second, unrelated appraiser before funding (POL-003 §1).",
    "graph": "Send to the fraud team: this file is connected to suspicious applications.",
}


def doc_flags(req: ScoreRequest, employers: pd.DataFrame, apps_per_employer: pd.Series) -> list[str]:
    out = []
    if req.stage in ("documents", "appraisal", "pre_closing"):
        if req.pay_stub:
            ps = req.pay_stub
            implied = ps.gross_per_period * ps.periods_ytd
            if implied and abs(ps.ytd_gross - implied) / implied > 0.08:
                out.append("Year-to-date pay doesn't match pay per period")
            if ps.gross_per_period % 100 == 0:
                out.append("Pay per period is a suspiciously round number")
            if ps.producer != "PayrollPro 7.2":
                out.append("Pay stub was produced by a word processor or PDF editor, not payroll software")
            if ps.font != "Helvetica":
                out.append("Pay stub font differs from this payroll system's standard")
        if req.employer_letter and req.employer_letter.template_fingerprint != f"LTR-{req.employer_id}":
            out.append("Employer letter doesn't use the employer's letterhead")
        size = employers.employee_count.get(req.employer_id)
        if size is not None and apps_per_employer.get(req.employer_id, 0) + 1 > size and apps_per_employer.get(req.employer_id, 0) >= 4:
            out.append("Employer has more mortgage applicants than employees on record")
    if req.stage in ("appraisal", "pre_closing") and req.appraised_value and req.appraised_value / req.comparable_value > 1.10:
        out.append("Appraised value is more than 10% above area comparables")
    return out


def score(req: ScoreRequest, run: pipeline.Run, tables: dict, threshold: float, model_version: str,
          extra: dict | None = None) -> dict:
    """extra: live files already on the desk, so a new file can link to them as well as to the book.
    {"links": DataFrame[application_id, rel, entity], "base": Series, "docs": Series, "dates": Series}"""
    t0 = time.perf_counter()
    if req.stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    if req.occupation not in OCCUPATIONS:
        raise ValueError(f"unknown occupation; expected one of {sorted(OCCUPATIONS)}")
    aid = req.application_id or "APP-LIVE"
    appraised = req.appraised_value if (req.stage in ("appraisal", "pre_closing") and req.appraised_value) else req.purchase_price
    employers = tables["employers"].set_index("employer_id")
    apps_per_employer = tables["applications"].groupby("employer_id").size()
    flags = doc_flags(req, employers, apps_per_employer)

    row = {
        "ltv": req.loan_amount / appraised,
        "loan_to_income": req.loan_amount / req.stated_income,
        "income_vs_occupation": req.stated_income / OCCUPATIONS[req.occupation],
        "time_at_employer_months": req.time_at_employer_months,
        "credit_score": req.credit_score,
        "down_payment_gifted": int(req.down_payment_gifted),
        "dp_deposit_days": req.down_payment_deposit_days_before_closing,
        "appraisal_to_price": appraised / req.purchase_price,
        "price_to_comparable": req.purchase_price / req.comparable_value,
        "appraisal_to_comparable": appraised / req.comparable_value,
        "log_employer_size": float(np.log1p(employers.employee_count.get(req.employer_id, 50))),
        "channel_broker": int(req.channel == "broker"),
        "channel_online": int(req.channel == "online"),
        "has_co_applicant": int(bool(req.co_applicant_id)),
        "doc_flag_count": len(flags),
        "doc_income_flag": int(any("Pay" in f or "letter" in f.lower() or "Employer" in f for f in flags)),
        "doc_appraisal_flag": int(any("Appraised" in f for f in flags)),
    }
    base_cols = run.feature_cols["baseline"]
    xb = pd.DataFrame([row], index=[aid])[base_cols]
    base = float(run.models["baseline"].predict_proba(xb)[:, 1][0])

    # Graph: direct neighbours through each relation, using stored scores of existing applications
    ents = {"person": [req.applicant_id] + ([req.co_applicant_id] if req.co_applicant_id else []),
            "broker": [req.broker_id], "appraiser": [req.appraiser_id], "lawyer": [req.lawyer_id],
            "employer": [req.employer_id], "property": [req.property_id], "dp_account": [req.down_payment_account_id],
            "phone": [req.phone], "device": [req.device_id], "address": [req.address_id] if req.address_id else []}
    mine = pd.DataFrame([(aid, r, e) for r, es in ents.items() for e in es], columns=["application_id", "rel", "entity"])
    existing = run.links[["application_id", "rel", "entity"]]
    if extra is not None and len(extra["links"]):
        existing = pd.concat([existing, extra["links"][["application_id", "rel", "entity"]]], ignore_index=True)
    existing = existing[existing.application_id != aid]
    deg = existing.groupby(["rel", "entity"]).application_id.nunique()
    mine["degree"] = [deg.get((r, e), 0) + 1 for r, e in zip(mine.rel, mine.entity)]
    mine["super_node"] = mine.degree > graph.SUPER_NODE_DEGREE
    existing = existing.assign(super_node=[deg.get((r, e), 0) > graph.SUPER_NODE_DEGREE
                                           for r, e in zip(existing.rel, existing.entity)])
    nb = mine[~mine.super_node].merge(existing[~existing.super_node][["application_id", "rel", "entity"]],
                                      on=["rel", "entity"], suffixes=("", "_nb"))
    pairs = nb.rename(columns={"application_id_nb": "application_id_nb"})[["application_id", "rel", "entity", "application_id_nb"]]
    frame = pd.DataFrame({"application_date": [str(req.application_date)]}, index=[aid])
    nb_ids = list(pairs.application_id_nb.unique())
    book_nb = [i for i in nb_ids if i in run.apps.index]
    live_nb = [i for i in nb_ids if i not in run.apps.index]
    frame = pd.concat([frame, run.apps.loc[book_nb, ["application_date"]]])
    base_all = pd.concat([run.scores.baseline, pd.Series({aid: base})])
    docs_all = pd.concat([run.apps.doc_flag_count, pd.Series({aid: len(flags)})])
    if extra is not None and live_nb:
        frame = pd.concat([frame, pd.DataFrame({"application_date": extra["dates"].reindex(live_nb).astype(str)})])
        base_all = pd.concat([base_all, extra["base"].reindex(live_nb)])
        docs_all = pd.concat([docs_all, extra["docs"].reindex(live_nb)])
    kf = pd.concat([run.known_fraud, pd.Series({aid: 0})])
    gf = graph.graph_features(frame, mine, pairs, base_all, docs_all, kf).loc[[aid]][run.feature_cols["graph"]]
    gscore = float(run.models["graph"].predict_proba(gf)[:, 1][0])
    xc = xb.assign(graph_score=gscore)[run.feature_cols["combined"]]
    comb = float(run.models["combined"].predict_proba(xc)[:, 1][0])

    reasons = list(flags)
    for r in graph.explain_links(aid, pairs, run.known_fraud, run.apps, max_reasons=3):
        reasons.append(r)
    if row["income_vs_occupation"] > 1.25:
        reasons.append(f"Stated income is {row['income_vs_occupation']:.0%} of the typical level for {req.occupation}")
    if req.down_payment_gifted and req.down_payment_deposit_days_before_closing < 15:
        reasons.append("Gifted down payment deposited fewer than 15 days before closing")
    conditions = []
    if row["doc_income_flag"] or row["income_vs_occupation"] > 1.25:
        conditions.append(CONDITIONS["income"])
    if req.down_payment_gifted and req.down_payment_deposit_days_before_closing < 15:
        conditions.append(CONDITIONS["gift"])
    if row["doc_appraisal_flag"]:
        conditions.append(CONDITIONS["appraisal"])
    alert = comb >= threshold
    if alert and gscore >= 0.5:
        conditions.append(CONDITIONS["graph"])
    return {
        "application_id": aid, "stage": req.stage, "model_version": model_version,
        "scores": {"baseline": round(base, 4), "graph": round(gscore, 4), "combined": round(comb, 4)},
        "alert": bool(alert), "alert_threshold": round(threshold, 4),
        "recommendation": "Refer to fraud investigator" if alert else ("Add conditions" if conditions else "No action"),
        "reasons": reasons[:6], "suggested_conditions": conditions,
        "linked_applications": int(pairs.application_id_nb.nunique()),
        "super_node_links_ignored": mine[mine.super_node][["rel", "entity"]].to_dict("records"),
        "degraded": False, "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
