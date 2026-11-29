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
import hashlib
import threading
import time as _time
from datetime import datetime as _dt
from zoneinfo import ZoneInfo
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ringwatch import features
from ringwatch.service import assistant, evidence, gate, intake, scoring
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

    def live_case(self, case_id: str) -> dict | None:
        for c in self.store.list_live_cases():
            if c["case_id"] == case_id:
                return {**c, "new_alerts": c["applications"], "live": True}
        return None

    def get_case(self, case_id: str) -> dict | None:
        return self.case_index.get(case_id) or self.live_case(case_id)

    def all_cases(self) -> list[dict]:
        live = [{**c, "new_alerts": c["applications"], "live": True} for c in self.store.list_live_cases()]
        return live[::-1] + self.rings

    def records(self, case_id: str) -> list[evidence.Record]:
        if case_id in self.case_index:
            return evidence.case_records(self.case_index[case_id], self.tables, self.docs, self.store.record_overrides())
        case = self.live_case(case_id)
        rows = {r["id"]: r for r in self.store.list_intake(None)}
        return evidence.live_case_records(case, rows, self.store.record_overrides())

    def kb(self) -> list[evidence.Record]:
        return evidence.load_kb(self.store.kb_overrides())

    def ask(self, case_id: str, question: str, mode: str, llm=None, log: bool = True, actor="system", role="system"):
        if self.get_case(case_id) is None:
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


TORONTO = ZoneInfo("America/Toronto")
_intake: intake.Intake | None = None


def _today() -> str:
    return _dt.now(TORONTO).date().isoformat()


def _start_background(s: "AppState") -> None:
    global _intake
    if os.environ.get("INTAKE_ENABLED", "1") == "1":
        _intake = intake.Intake(s)
        threading.Thread(target=_intake.run_forever, args=(int(os.environ.get("INTAKE_SECONDS", "600")),),
                         daemon=True).start()
    if os.environ.get("DEMO_PASSCODE"):
        threading.Thread(target=_nightly_reset, daemon=True).start()


def _nightly_reset() -> None:
    """Public demo: reset to a clean state at 3 a.m. Toronto time."""
    hour = int(os.environ.get("DEMO_RESET_HOUR", "3"))
    last = None
    while True:
        now = _dt.now(TORONTO)
        if now.hour == hour and last != now.date():
            try:
                s = get_state()
                s.store.reset_demo()
                s.store.log("system", "system", "demo_reset", "demo", {"reason": "nightly reset"}, s.model_version)
                last = now.date()
            except Exception:  # noqa: BLE001
                log.exception("Nightly reset failed")
        _time.sleep(300)


def get_state() -> AppState:
    global state
    if state is None:
        state = AppState(ARTIFACTS)
        _start_background(state)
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


def _visitor(request: Request) -> str:
    ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "?")
    return hashlib.sha256(ip.encode()).hexdigest()[:16]  # never stored raw


def _unlocked(x_demo_passcode: str | None) -> bool:
    code = os.environ.get("DEMO_PASSCODE")
    return (not code) or (x_demo_passcode or "") == code


def demo_write(x_demo_passcode: str | None = Header(None)):
    if not _unlocked(x_demo_passcode):
        raise HTTPException(403, "This is a read-only public demo. Enter the demo passcode to record decisions or corrections.")


LIMITS = {"visitor": int(os.environ.get("ASK_LIMIT_PER_VISITOR", "15")),
          "unlocked": int(os.environ.get("ASK_LIMIT_UNLOCKED", "100")),
          "total": int(os.environ.get("ASK_LIMIT_TOTAL", "300"))}


def assistant_quota(request: Request, x_demo_passcode: str | None = Header(None)) -> int:
    """Daily limits on assistant calls, which spend API credits. Returns the caller's remaining calls."""
    s = get_state()
    day = _today()
    unlocked = bool(os.environ.get("DEMO_PASSCODE")) and _unlocked(x_demo_passcode)
    key = "unlocked" if unlocked else f"v:{_visitor(request)}"
    limit = LIMITS["unlocked"] if unlocked else LIMITS["visitor"]
    if s.store.used(day, "total") >= LIMITS["total"]:
        raise HTTPException(429, "The assistant has reached today's limit for the public demo. It resets at midnight Toronto time.")
    ok, remaining = s.store.take(day, key, limit)
    if not ok:
        raise HTTPException(429, f"You've used today's {limit} assistant questions for this demo. Try again tomorrow.")
    s.store.take(day, "total", LIMITS["total"])
    return remaining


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
        "live_cases": len(s.store.list_live_cases()),
        "open_cases": sum(1 for v in statuses.values() if v["status"] not in ("dismissed", "closed", "merged")),
        "alert_threshold": s.threshold, "model_version": s.model_version,
        "precision_top100": s.evaluation["precision_top100"],
        "gate": s.evaluation["gate"], "all_pass_marks_met": s.evaluation["all_passed"],
    }


# ------------------------------------------------------------------- cases
def _live_summary(s: AppState, c: dict, statuses: dict, rows: dict | None = None) -> dict:
    rows = rows if rows is not None else {r["id"]: r for r in s.store.list_intake(None)}
    files = [rows[a] for a in c["applications"] if a in rows]
    dates = sorted((f["created_at"] or "")[:10] for f in files)
    return {
        "case_id": c["case_id"], "risk": round(float(c["risk"]), 4), "applications": len(c["applications"]),
        "new_alerts": sum(1 for f in files if f["result"]["alert"]),
        "status": statuses.get(c["case_id"], {}).get("status", "new"),
        "assignee": statuses.get(c["case_id"], {}).get("assignee"),
        "loan_exposure": float(sum(f["payload"]["loan_amount"] for f in files)),
        "first_application": dates[0] if dates else None, "last_application": dates[-1] if dates else None,
        "top_link": c["shared_entities"][0] if c["shared_entities"] else None,
        "link_types": sorted({e["rel"] for e in c["shared_entities"]}),
        "live": True, "emerged_at": c["created_at"],
    }


def _case_summary(s: AppState, c: dict, statuses: dict, rows: dict | None = None) -> dict:
    if c.get("live"):
        return _live_summary(s, c, statuses, rows)
    apps = s.tables["applications"].set_index("application_id").loc[c["applications"]]
    return {
        "case_id": c["case_id"], "risk": round(c["risk"], 4), "applications": len(c["applications"]),
        "new_alerts": len(c["new_alerts"]), "status": statuses.get(c["case_id"], {}).get("status", "new"),
        "assignee": statuses.get(c["case_id"], {}).get("assignee"),
        "loan_exposure": float(apps.loan_amount.sum()),
        "first_application": str(apps.application_date.min()), "last_application": str(apps.application_date.max()),
        "top_link": c["shared_entities"][0] if c["shared_entities"] else None,
        "link_types": sorted({e["rel"] for e in c["shared_entities"]}),
        "live": False, "emerged_at": None,
    }


@app.get("/cases")
def list_cases(status: str | None = None, limit: int = Query(100, le=500)):
    s = get_state()
    st = s.store.case_statuses()
    rows = {r["id"]: r for r in s.store.list_intake(None)}
    out = [_case_summary(s, c, st, rows) for c in s.all_cases()]
    if status:
        out = [c for c in out if c["status"] == status]
    return out[:limit]


@app.get("/cases/{case_id}")
def get_case(case_id: str):
    s = get_state()
    c = s.get_case(case_id)
    if not c:
        raise HTTPException(404, "Unknown case")
    if c.get("live"):
        return _live_case_detail(s, c)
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


def _live_case_detail(s: AppState, c: dict) -> dict:
    st = s.store.case_statuses()
    rows = {r["id"]: r for r in s.store.list_intake(None)}
    detail = []
    for aid in c["applications"]:
        r = rows.get(aid)
        if not r:
            continue
        p, res = r["payload"], r["result"]
        detail.append({
            "application_id": aid, "application_date": (r["created_at"] or "")[:10], "funding_date": None,
            "applicant": p["applicant_id"], "applicant_id": p["applicant_id"], "broker_id": p["broker_id"],
            "appraiser_id": p["appraiser_id"], "lawyer_id": p["lawyer_id"], "employer_id": p["employer_id"],
            "property_id": p["property_id"], "loan_amount": float(p["loan_amount"]), "stated_income": float(p["stated_income"]),
            "scores": res["scores"], "new_alert": bool(res["alert"]), "stage": r["stage"], "live": True,
            "reasons": {"model": res.get("reasons", []), "links": [], "documents": []},
        })
    nodes = [{"id": a, "type": "application", "risk": rows[a]["result"]["scores"]["combined"]} for a in c["applications"] if a in rows]
    edges = []
    for e in c["shared_entities"]:
        nodes.append({"id": e["entity"], "type": e["rel"]})
        col = {v: k for k, v in intake.LIVE_RELS.items()}[e["rel"]]
        edges += [{"source": a, "target": e["entity"], "rel": e["rel"]} for a in c["applications"]
                  if a in rows and rows[a]["payload"].get(col) == e["entity"]]
    return {**_live_summary(s, c, st, rows), "shared_entities": c["shared_entities"], "applications_detail": detail,
            "network": {"nodes": nodes, "edges": edges}, "decisions": s.store.list_decisions(c["case_id"])}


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


@app.post("/cases/{case_id}/decisions", dependencies=[Depends(demo_write)])
def request_decision(case_id: str, body: DecisionIn, who=Depends(caller)):
    s = get_state()
    if s.get_case(case_id) is None:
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


@app.post("/decisions/{decision_id}/approve", dependencies=[Depends(demo_write)])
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
def ask(case_id: str, body: AskIn, who=Depends(caller), remaining: int = Depends(assistant_quota)):
    if body.mode not in ("rag", "long_context"):
        raise HTTPException(422, "mode must be rag or long_context (the memory model is deferred to v2)")
    s = get_state()
    ans = s.ask(case_id, body.question, body.mode, actor=who[0], role=who[1])
    recs = {r.id: r for r in s.records(case_id) + s.kb()}
    return {"answer": ans.text, "mode": ans.mode, "refused": ans.refused, "withheld_reason": ans.withheld_reason,
            "sources": [{"id": c, "title": recs[c].title, "text": recs[c].text} for c in dict.fromkeys(ans.citations) if c in recs],
            "latency_s": ans.latency_s, "questions_left_today": remaining}


@app.post("/cases/{case_id}/str-draft")
def str_draft(case_id: str, who=Depends(caller), remaining: int = Depends(assistant_quota)):
    if who[1] not in ("investigator", "aml_officer"):
        raise HTTPException(403, "Only investigators and AML officers can draft a report")
    s = get_state()
    q = ("Draft a short suspicious transaction report narrative for this case for the AML officer to review: "
         "who is involved, what links them, which red flags apply, and the amounts. Use bullet points.")
    ans = s.ask(case_id, q, "long_context", actor=who[0], role=who[1])
    return {"draft": ans.text, "valid": ans.valid, "withheld_reason": ans.withheld_reason,
            "note": "Draft only. The AML officer reviews and files; Ringwatch never files a report.",
            "questions_left_today": remaining}


class CorrectionIn(BaseModel):
    state: str = Field(..., description="deleted | corrected")
    content: str | None = None
    reason: str


@app.post("/records/{record_id}/correction", dependencies=[Depends(demo_write)])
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


# ------------------------------------------------------------------- roles, demo status, intake
ROLE_HOME = {"investigator": "/inbox", "underwriter": "/intake", "fraud_manager": "/inbox", "aml_officer": "/inbox",
             "broker_channel_manager": "/inbox", "model_risk": "/governance", "viewer": "/"}
ROLE_TITLE = {"investigator": "Your cases", "underwriter": "Files in underwriting", "fraud_manager": "Waiting for your approval",
              "aml_officer": "Reporting decisions", "broker_channel_manager": "Professionals linked to rings",
              "model_risk": "Model oversight", "viewer": "Overview"}


@app.get("/me")
def me(request: Request, who=Depends(caller), x_demo_passcode: str | None = Header(None)):
    """What this caller can do, and why not when they can't."""
    s = get_state()
    user, role = who
    locked = not _unlocked(x_demo_passcode)
    perms = {}
    for action, (allowed, approver) in ACTIONS.items():
        if role not in allowed:
            perms[action] = {"allowed": False, "reason": f"Only {', '.join(sorted(r.replace('_', ' ') for r in allowed))} can do this."}
        elif locked:
            perms[action] = {"allowed": False, "reason": "Read-only demo: enter the demo passcode to record decisions."}
        else:
            perms[action] = {"allowed": True, "needs_approval_from": approver}
    perms["approve_decisions"] = ({"allowed": False, "reason": "Only a fraud manager can approve."} if role != "fraud_manager"
                                  else {"allowed": not locked, "reason": None if not locked else "Read-only demo: enter the demo passcode."})
    perms["draft_str"] = {"allowed": role in ("investigator", "aml_officer"),
                          "reason": None if role in ("investigator", "aml_officer") else "Only investigators and AML officers can draft a report."}
    day = _today()
    unlocked_demo = bool(os.environ.get("DEMO_PASSCODE")) and not locked
    limit = LIMITS["unlocked"] if unlocked_demo else LIMITS["visitor"]
    used = s.store.used(day, "unlocked" if unlocked_demo else f"v:{_visitor(request)}")
    return {"user": user, "role": role, "home": ROLE_HOME[role], "title": ROLE_TITLE[role],
            "demo": {"passcode_required": bool(os.environ.get("DEMO_PASSCODE")), "unlocked": not locked,
                     "resets": "Every night at 3 a.m. Toronto time"},
            "assistant": {"questions_left_today": max(0, limit - used), "daily_limit": limit},
            "permissions": perms}


@app.get("/inbox")
def inbox(who=Depends(caller)):
    """The work waiting for this role."""
    s = get_state()
    user, role = who
    st = s.store.case_statuses()
    rows_all = {r["id"]: r for r in s.store.list_intake(None)}
    cases = [_case_summary(s, c, st, rows_all) for c in s.all_cases()]
    live = s.store.list_intake(200)
    out = {"role": role, "title": ROLE_TITLE[role], "items": [], "counts": {}}
    if role == "investigator":
        mine = [c for c in cases if c["status"] in ("new", "investigating", "on_hold")]
        new_links = {}
        for r in live:
            if r.get("case_id"):
                new_links[r["case_id"]] = new_links.get(r["case_id"], 0) + 1
        for c in mine:
            c["new_live_files"] = new_links.get(c["case_id"], 0)
        out["items"] = sorted(mine, key=lambda c: (not c["live"], -c["new_live_files"], -c["risk"]))
        out["counts"] = {"open_cases": len(mine), "new_live_cases": sum(1 for c in mine if c["live"]),
                         "live_files_joining_cases": sum(new_links.values())}
    elif role == "underwriter":
        files = [r for r in live if r["result"] and (r["result"].get("alert") or r["result"].get("suggested_conditions"))]
        out["items"] = files
        out["counts"] = {"files_needing_action": len(files), "files_in_progress": sum(1 for r in live if r["stage"] != "pre_closing")}
    elif role == "fraud_manager":
        pend = [d for d in s.store.list_decisions() if d["status"] == "requested"]
        out["items"] = pend
        out["counts"] = {"awaiting_approval": len(pend), "cases_on_hold": sum(1 for c in cases if c["status"] == "on_hold")}
    elif role == "aml_officer":
        ds = s.store.list_decisions()
        filed = {d["case_id"] for d in ds if d["action"] == "record_str_filed"}
        need = [c for c in cases if c["status"] in ("declined", "on_hold", "investigating") and c["case_id"] not in filed]
        out["items"] = need
        out["counts"] = {"cases_to_assess": len(need), "reports_recorded": len(filed)}
    elif role == "broker_channel_manager":
        apps = s.tables["applications"].set_index("application_id")
        pros = s.tables["professionals"].set_index("professional_id")
        seen: dict[str, set] = {}
        for c in s.rings:
            for col in ("broker_id", "appraiser_id", "lawyer_id"):
                for pid in apps.loc[c["applications"], col].value_counts().loc[lambda v: v >= 3].index:
                    seen.setdefault(pid, set()).add(c["case_id"])
        items = [{"professional_id": pid, "name": pros.loc[pid, "name"], "kind": pros.loc[pid, "kind"],
                  "firm": pros.loc[pid, "firm"], "cases": sorted(cs), "case_count": len(cs)} for pid, cs in seen.items()]
        out["items"] = sorted(items, key=lambda x: -x["case_count"])
        out["counts"] = {"professionals": len(items), "in_two_or_more_cases": sum(1 for i in items if i["case_count"] >= 2)}
    elif role == "model_risk":
        ev = s.evaluation
        failed = {k: v for k, v in ev["gate"].items() if not v["passed"]}
        gr = s.store.latest_gate_run()
        out["items"] = [{"type": "pass_mark_missed", "key": k, **v} for k, v in failed.items()]
        out["counts"] = {"pass_marks_missed": len(failed), "memory_gate": {m: o["decision"] for m, o in (gr or {}).get("options", {}).items()}}
    else:
        out["items"] = cases[:5]
        out["counts"] = {"ring_cases": len(cases)}
    return out


@app.get("/intake")
def intake_list(limit: int = Query(50, le=300)):
    """Newest live files first. Each shows its current stage, scores, reasons and stage history."""
    return get_state().store.list_intake(limit)


@app.get("/intake/{intake_id}")
def intake_get(intake_id: str):
    r = get_state().store.get_intake(intake_id)
    if not r:
        raise HTTPException(404, "Unknown file")
    r.pop("kind", None)
    r["payload"] = {k: v for k, v in r["payload"].items() if not k.startswith("_") and k != "true_income"}
    return r


@app.get("/intake-stats")
def intake_stats():
    rows = get_state().store.list_intake(300)
    today = _today()

    def local_day(ts: str | None) -> str:
        if not ts:
            return ""
        d = _dt.fromisoformat(ts)
        if d.tzinfo is None:
            from datetime import timezone as _tz
            d = d.replace(tzinfo=_tz.utc)
        return d.astimezone(TORONTO).date().isoformat()

    todays = [r for r in rows if local_day(r["created_at"]) == today]
    return {"files_today": len(todays), "alerts_today": sum(1 for r in todays if r["result"] and r["result"].get("alert")),
            "joined_cases_today": sum(1 for r in todays if r.get("case_id")),
            "every_seconds": int(os.environ.get("INTAKE_SECONDS", "600")),
            "running": _intake is not None,
            "campaign": _intake.campaign_status() if _intake else None}


@app.post("/admin/reset", dependencies=[Depends(admin)])
def admin_reset(full: bool = False):
    """full=true also clears live files, live cases and restarts the 4-week campaign."""
    s = get_state()
    s.store.reset_demo(full=full)
    s.store.log("admin", "admin", "demo_reset", "demo", {"reason": "manual", "full": full}, s.model_version)
    return {"status": "reset", "full": full}
