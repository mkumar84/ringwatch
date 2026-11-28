"""Ringwatch API.

Run locally:  uvicorn ringwatch.service.api:app --reload
Artifacts are built by `python -m ringwatch.build --out artifacts` (the Docker build does this).

Demo authentication: the caller's role comes from the X-Role header and their name from X-User.
Real deployments would take both from single sign-on. Admin actions need X-Admin-Token.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ringwatch import features
from ringwatch.service import assistant, evidence, gate, scoring
from ringwatch.service.store import Store

log = logging.getLogger("ringwatch")
ARTIFACTS = Path(os.environ.get("RINGWATCH_ARTIFACTS", "artifacts"))
ROLES = {"investigator", "underwriter", "fraud_manager", "aml_officer", "broker_channel_manager",
         "model_risk", "viewer"}

# action -> (roles that may request it, role that must approve it or None)
ACTIONS = {
    "accept_case": ({"investigator"}, None),
    "dismiss_case": ({"investigator"}, None),
    "merge_case": ({"investigator"}, None),
    "hold_funding": ({"investigator"}, None),
    "add_condition": ({"underwriter", "investigator"}, None),
    "decline_application": ({"investigator", "underwriter"}, "fraud_manager"),
    "restrict_professional": ({"broker_channel_manager", "investigator"}, "fraud_manager"),
    "record_str_filed": ({"aml_officer"}, None),
    "close_case": ({"investigator", "fraud_manager"}, None),
}
DISMISS_REASONS = {"legitimate_family_purchases", "high_volume_professional", "large_employer",
                   "new_build_shared_address", "insufficient_evidence", "other"}


class AppState:
    def __init__(self, artifacts: Path, store: Store | None = None):
        bundle = joblib.load(artifacts / "run.joblib")
        self.run = bundle["run"]
        self.threshold = bundle["threshold"]
        self.model_version = bundle["model_version"]
        self.tables = features.load(artifacts / "data")
        self.labels = pd.read_csv(artifacts / "data" / "answer_key" / "labels.csv").set_index("application_id")
        self.rings = json.loads((artifacts / "rings.json").read_text())
        self.reasons = json.loads((artifacts / "reasons.json").read_text())
        self.evaluation = json.loads((artifacts / "evaluation.json").read_text())
        self.manifest = json.loads((artifacts / "manifest.json").read_text())
        self.docs = self.run.docs
        self.case_index = {c["case_id"]: c for c in self.rings}
        self.store = store or Store()
        self.store.init_cases(list(self.case_index))
        subset = {a for c in self.rings for a in c["applications"]}
        self.store.load_edges(self.run.links, age_subset=subset)
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise HTTPException(503, "The assistant needs ANTHROPIC_API_KEY set on the service.")
            self._llm = assistant.LLM()
        return self._llm

    def records(self, case_id: str) -> list[evidence.Record]:
        return evidence.case_records(self.case_index[case_id], self.tables, self.docs, self.store.record_overrides())

    def kb(self) -> list[evidence.Record]:
        return evidence.load_kb(self.store.kb_overrides())

    def ask(self, case_id: str, question: str, mode: str, llm=None, log: bool = True, actor="system", role="system"):
        if case_id not in self.case_index:
            raise HTTPException(404, "Unknown case")
        ans = assistant.ask(question, self.records(case_id), self.kb(), mode, llm or self.llm)
        if log:
            self.store.log(actor, role, "assistant_question", case_id,
                           {"question": question, "mode": mode, "valid": ans.valid, "refused": ans.refused,
                            "withheld_reason": ans.withheld_reason, "citations": ans.citations,
                            "latency_s": ans.latency_s}, self.model_version)
        return ans


state: AppState | None = None


@asynccontextmanager
async def lifespan(_app):
    get_state()
    yield


app = FastAPI(title="Ringwatch API", version="1.0.0", lifespan=lifespan,
              description="Mortgage fraud ring detection for fictional Northbridge Financial Group. Synthetic data only.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def get_state() -> AppState:
    global state
    if state is None:
        state = AppState(ARTIFACTS)
        if os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("RINGWATCH_AUTORUN_GATE", "1") == "1" \
                and (state.store.latest_gate_run() or {}).get("gate_version") != gate.GATE_VERSION:
            threading.Thread(target=_run_gate_safely, daemon=True).start()
    return state


def _run_gate_safely():
    try:
        s = get_state()
        res = gate.run(s, s.llm)
        s.store.save_gate_run(res)
        for mode, o in res["options"].items():
            log.warning("Memory Gate %s: decision=%s accuracy=%s refusal=%s by_type=%s", mode, o["decision"],
                        o["accuracy"], o["refusal_rate"], o["accuracy_by_type"])
            for r in o["rows"]:
                if not r["correct"]:
                    log.warning("Memory Gate miss [%s] %s | withheld=%s | raw=%s", mode, r["id"], r.get("withheld_reason"),
                                (r.get("raw_answer") or r["answer"])[:300].replace("\n", " "))
    except Exception as exc:  # noqa: BLE001
        log.exception("Memory Gate run failed: %s", exc)


def caller(x_role: str = Header("viewer"), x_user: str = Header("demo-user")) -> tuple[str, str]:
    if x_role not in ROLES:
        raise HTTPException(400, f"X-Role must be one of {sorted(ROLES)}")
    return x_user, x_role


def admin(x_admin_token: str = Header("")):
    tok = os.environ.get("ADMIN_TOKEN")
    if not tok or x_admin_token != tok:
        raise HTTPException(403, "Admin token required")


# ------------------------------------------------------------------- overview
@app.get("/health")
def health():
    s = get_state()
    return {"status": "ok", "model_version": s.model_version, "graph_backend": s.store.graph_backend,
            "database": s.store.engine.dialect.name, "assistant_configured": bool(os.environ.get("ANTHROPIC_API_KEY"))}


@app.get("/summary")
def summary():
    s = get_state()
    a = s.tables["applications"]
    statuses = s.store.case_statuses()
    return {
        "lender": "Northbridge Financial Group (fictional)", "synthetic_data": True,
        "applications": int(len(a)), "months": int(a.month.max()), "ring_cases": len(s.rings),
        "open_cases": sum(1 for v in statuses.values() if v["status"] not in ("dismissed", "closed")),
        "alert_threshold": s.threshold, "model_version": s.model_version,
        "precision_top100": s.evaluation["precision_top100"],
        "gate": s.evaluation["gate"], "all_pass_marks_met": s.evaluation["all_passed"],
    }


# ------------------------------------------------------------------- cases
def _case_summary(s: AppState, c: dict, statuses: dict) -> dict:
    apps = s.tables["applications"].set_index("application_id").loc[c["applications"]]
    return {
        "case_id": c["case_id"], "risk": round(c["risk"], 4), "applications": len(c["applications"]),
        "new_alerts": len(c["new_alerts"]), "status": statuses.get(c["case_id"], {}).get("status", "new"),
        "assignee": statuses.get(c["case_id"], {}).get("assignee"),
        "loan_exposure": float(apps.loan_amount.sum()),
        "first_application": str(apps.application_date.min()), "last_application": str(apps.application_date.max()),
        "top_link": c["shared_entities"][0] if c["shared_entities"] else None,
        "link_types": sorted({e["rel"] for e in c["shared_entities"]}),
    }


@app.get("/cases")
def list_cases(status: str | None = None, limit: int = Query(100, le=500)):
    s = get_state()
    st = s.store.case_statuses()
    out = [_case_summary(s, c, st) for c in s.rings]
    if status:
        out = [c for c in out if c["status"] == status]
    return out[:limit]


@app.get("/cases/{case_id}")
def get_case(case_id: str):
    s = get_state()
    c = s.case_index.get(case_id)
    if not c:
        raise HTTPException(404, "Unknown case")
    st = s.store.case_statuses()
    apps = s.tables["applications"].set_index("application_id")
    people = s.tables["people"].set_index("person_id")
    rows = []
    for aid in c["applications"]:
        a = apps.loc[aid]
        rows.append({
            "application_id": aid, "application_date": a.application_date, "funding_date": a.funding_date,
            "applicant": f"{people.loc[a.applicant_id, 'first_name']} {people.loc[a.applicant_id, 'last_name']}",
            "applicant_id": a.applicant_id, "broker_id": a.broker_id, "appraiser_id": a.appraiser_id,
            "lawyer_id": a.lawyer_id, "employer_id": a.employer_id, "property_id": a.property_id,
            "loan_amount": float(a.loan_amount), "stated_income": float(a.stated_income),
            "scores": {k: round(float(s.run.scores.loc[aid, k]), 4) for k in ("baseline", "graph", "combined")},
            "new_alert": aid in c["new_alerts"],
            "reasons": s.reasons.get(aid, {}),
        })
    # Network for the ring view: applications plus the entities they share inside the case
    sub = s.run.pairs[s.run.pairs.application_id.isin(c["applications"]) & s.run.pairs.application_id_nb.isin(c["applications"])]
    ents = sub.groupby(["rel", "entity"]).application_id.unique()
    nodes = [{"id": aid, "type": "application", "risk": round(float(s.run.scores.loc[aid, "combined"]), 4)} for aid in c["applications"]]
    edges = []
    for (rel, ent), members in ents.items():
        nodes.append({"id": ent, "type": rel})
        edges += [{"source": m, "target": ent, "rel": rel} for m in members]
    return {**_case_summary(s, c, st), "shared_entities": c["shared_entities"], "applications_detail": rows,
            "network": {"nodes": nodes, "edges": edges}, "decisions": s.store.list_decisions(case_id)}


@app.get("/applications/{application_id}")
def get_application(application_id: str):
    s = get_state()
    apps = s.tables["applications"].set_index("application_id")
    if application_id not in apps.index:
        raise HTTPException(404, "Unknown application")
    a = apps.loc[application_id]
    docs = s.docs[s.docs.application_id == application_id]
    case = next((c["case_id"] for c in s.rings if application_id in c["applications"]), None)
    return {
        "application": {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in a.to_dict().items()},
        "scores": {k: round(float(s.run.scores.loc[application_id, k]), 4) for k in ("baseline", "graph", "combined")},
        "alert": bool(s.run.scores.loc[application_id, "combined"] >= s.threshold),
        "case_id": case, "reasons": s.reasons.get(application_id, {}),
        "documents": [{"document_id": d.document_id, "kind": d.kind, "flags": d.reasons} for d in docs.itertuples()],
        "neighbours": s.store.neighbourhood(application_id),
    }


# ------------------------------------------------------------------- live scoring
@app.post("/score")
def score(req: scoring.ScoreRequest, who=Depends(caller)):
    s = get_state()
    try:
        out = scoring.score(req, s.run, s.tables, s.threshold, s.model_version)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:  # noqa: BLE001  model failure: fall back to rules, mark degraded
        log.exception("Scoring failed")
        out = {"application_id": req.application_id, "stage": req.stage, "degraded": True,
               "recommendation": "Manual review: scoring unavailable, rules only",
               "reasons": scoring.doc_flags(req, s.tables["employers"].set_index("employer_id"),
                                            s.tables["applications"].groupby("employer_id").size()),
               "error": type(e).__name__, "model_version": s.model_version}
    s.store.log(who[0], who[1], "stage_check", req.application_id or "APP-LIVE",
                {"stage": req.stage, "scores": out.get("scores"), "alert": out.get("alert")}, s.model_version)
    return out


# ------------------------------------------------------------------- decisions
class DecisionIn(BaseModel):
    action: str
    application_id: str | None = None
    reason_code: str | None = None
    note: str = Field("", max_length=2000)


@app.post("/cases/{case_id}/decisions")
def request_decision(case_id: str, body: DecisionIn, who=Depends(caller)):
    s = get_state()
    if case_id not in s.case_index:
        raise HTTPException(404, "Unknown case")
    if body.action not in ACTIONS:
        raise HTTPException(422, f"action must be one of {sorted(ACTIONS)}")
    allowed, approver = ACTIONS[body.action]
    user, role = who
    if role not in allowed:
        raise HTTPException(403, f"{role} can't request {body.action}; allowed: {sorted(allowed)}")
    if body.action in ("hold_funding", "decline_application", "dismiss_case", "restrict_professional") and not body.reason_code:
        raise HTTPException(422, "A reason code is required for this action")
    if body.action == "dismiss_case" and body.reason_code not in DISMISS_REASONS:
        raise HTTPException(422, f"Dismissal reason must be one of {sorted(DISMISS_REASONS)}")
    status = "requested" if approver else "done"
    did = s.store.add_decision(case_id=case_id, application_id=body.application_id, action=body.action,
                               reason_code=body.reason_code, note=body.note, status=status, requested_by=user,
                               requested_role=role, model_version=s.model_version)
    if status == "done":
        _apply_case_effect(s, case_id, body.action, user)
    s.store.log(user, role, f"decision_{status}", case_id, {"decision_id": did, **body.model_dump()}, s.model_version)
    return {"decision_id": did, "status": status, "needs_approval_from": approver}


@app.post("/decisions/{decision_id}/approve")
def approve(decision_id: int, approve: bool = True, note: str = "", who=Depends(caller)):
    s = get_state()
    d = s.store.get_decision(decision_id)
    if not d:
        raise HTTPException(404, "Unknown decision")
    _, approver = ACTIONS[d["action"]]
    user, role = who
    if role != approver:
        raise HTTPException(403, f"Only {approver} can approve {d['action']}")
    if user == d["requested_by"]:
        raise HTTPException(403, "The requester can't approve their own decision")
    new = "approved" if approve else "rejected"
    s.store.update_decision(decision_id, status=new, approved_by=user, approved_role=role)
    if approve:
        _apply_case_effect(s, d["case_id"], d["action"], user)
    s.store.log(user, role, f"decision_{new}", d["case_id"], {"decision_id": decision_id, "note": note}, s.model_version)
    return {"decision_id": decision_id, "status": new}


def _apply_case_effect(s: AppState, case_id: str, action: str, user: str):
    effect = {"accept_case": "investigating", "dismiss_case": "dismissed", "merge_case": "merged",
              "hold_funding": "on_hold", "decline_application": "declined", "close_case": "closed"}.get(action)
    if effect:
        s.store.set_case_status(case_id, effect, user)


@app.get("/decisions")
def decisions(case_id: str | None = None):
    return get_state().store.list_decisions(case_id)


@app.get("/audit")
def audit_log(object_id: str | None = None, limit: int = Query(200, le=1000)):
    return get_state().store.audit_log(limit, object_id)


@app.get("/feedback/labels")
def feedback_labels():
    """Dismissals and confirmed findings, exported as labels for the next retrain."""
    out = []
    for d in get_state().store.list_decisions():
        if d["action"] == "dismiss_case":
            out.append({"case_id": d["case_id"], "label": "not_fraud", "reason": d["reason_code"]})
        elif d["action"] == "decline_application" and d["status"] == "approved":
            out.append({"case_id": d["case_id"], "application_id": d["application_id"], "label": "fraud"})
    return out


# ------------------------------------------------------------------- assistant
class AskIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: str = Field("rag", description="rag | long_context")


@app.post("/cases/{case_id}/ask")
def ask(case_id: str, body: AskIn, who=Depends(caller)):
    if body.mode not in ("rag", "long_context"):
        raise HTTPException(422, "mode must be rag or long_context (the memory model is deferred to v2)")
    s = get_state()
    ans = s.ask(case_id, body.question, body.mode, actor=who[0], role=who[1])
    recs = {r.id: r for r in s.records(case_id) + s.kb()}
    return {"answer": ans.text, "mode": ans.mode, "refused": ans.refused, "withheld_reason": ans.withheld_reason,
            "sources": [{"id": c, "title": recs[c].title, "text": recs[c].text} for c in dict.fromkeys(ans.citations) if c in recs],
            "latency_s": ans.latency_s}


@app.post("/cases/{case_id}/str-draft")
def str_draft(case_id: str, who=Depends(caller)):
    if who[1] not in ("investigator", "aml_officer"):
        raise HTTPException(403, "Only investigators and AML officers can draft a report")
    s = get_state()
    q = ("Draft a short suspicious transaction report narrative for this case for the AML officer to review: "
         "who is involved, what links them, which red flags apply, and the amounts. Use bullet points.")
    ans = s.ask(case_id, q, "long_context", actor=who[0], role=who[1])
    return {"draft": ans.text, "valid": ans.valid, "withheld_reason": ans.withheld_reason,
            "note": "Draft only. The AML officer reviews and files; Ringwatch never files a report."}


class CorrectionIn(BaseModel):
    state: str = Field(..., description="deleted | corrected")
    content: str | None = None
    reason: str


@app.post("/records/{record_id}/correction")
def correct_record(record_id: str, body: CorrectionIn, who=Depends(caller)):
    if who[1] not in ("investigator", "fraud_manager"):
        raise HTTPException(403, "Only investigators and fraud managers can correct records")
    if body.state not in ("deleted", "corrected") or (body.state == "corrected" and not body.content):
        raise HTTPException(422, "state must be deleted, or corrected with new content")
    s = get_state()
    s.store.override_record(record_id, body.state, body.content, body.reason)
    s.store.log(who[0], who[1], f"record_{body.state}", record_id, {"reason": body.reason}, s.model_version)
    return {"record_id": record_id, "state": body.state, "effective": "immediately"}


# ------------------------------------------------------------------- Memory Gate and governance
@app.get("/memory-gate")
def memory_gate():
    s = get_state()
    run = s.store.latest_gate_run()
    if not run:
        return {"status": "not run yet", "assistant_configured": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "deferred": gate.DEFERRED}
    slim = {k: v for k, v in run.items() if k != "options"}
    slim["options"] = {m: {k: v for k, v in o.items() if k != "rows"} for m, o in run["options"].items()}
    return slim


@app.get("/memory-gate/history")
def memory_gate_history():
    """Every gate run, so design changes and their effect stay on record."""
    return get_state().store.gate_history()


@app.get("/memory-gate/details")
def memory_gate_details():
    return get_state().store.latest_gate_run() or {"status": "not run yet"}


@app.post("/memory-gate/run", dependencies=[Depends(admin)])
def memory_gate_run():
    threading.Thread(target=_run_gate_safely, daemon=True).start()
    return {"status": "started"}


def _psi(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    q = np.quantile(a, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    pa = np.histogram(a, q)[0] / len(a) + 1e-6
    pb = np.histogram(b, q)[0] / len(b) + 1e-6
    return float(np.sum((pb - pa) * np.log(pb / pa)))


@app.get("/governance")
def governance():
    s = get_state()
    months = s.run.apps.month
    drift = {k: round(_psi(s.run.scores[k][months <= 18].values, s.run.scores[k][months > 18].values), 4)
             for k in ("baseline", "graph", "combined")}
    ev = s.evaluation
    gate_run = s.store.latest_gate_run()
    return {
        "model_version": s.model_version, "rollout_stage": "shadow (scores logged, no customer impact)",
        "inventory": [
            {"model": "Application model", "type": "Gradient-boosted trees", "risk_rating": "High",
             "training_window": "Months 1–18", "features": s.run.feature_cols["baseline"],
             "excluded_features": ["applicant age (protected ground)", "length of credit history (newcomer proxy)",
                                   "newcomer and student status (fairness testing only)"]},
            {"model": "Graph model", "type": "Typed-relation propagation + gradient-boosted trees", "risk_rating": "High",
             "training_window": "Months 1–18", "relations": 11, "super_node_degree": 80},
            {"model": "Document checks", "type": "Rules", "risk_rating": "Medium", "checks": 6},
            {"model": "Investigator assistant", "type": "LLM with retrieval, citation enforcement",
             "risk_rating": "Medium", "llm": os.environ.get("RINGWATCH_MODEL", "claude-haiku-5-5"),
             "memory_gate": (gate_run or {}).get("options") and {m: o["decision"] for m, o in gate_run["options"].items()}},
        ],
        "pass_marks": ev["gate"], "all_pass_marks_met": ev["all_passed"],
        "fairness": ev["fairness"], "lookalikes_by_group": ev["lookalikes_by_group"],
        "drift_psi_train_vs_test": drift, "drift_note": "PSI above 0.25 triggers a model review.",
        "tuning_log": [
            "Round 1: generator fixed to draw applicants in proportion to employer headcount (data realism); "
            "length of credit history removed (newcomer proxy).",
            "Round 2: applicant age removed (protected ground; student proxy). Tuning closed after two rounds.",
        ],
    }
