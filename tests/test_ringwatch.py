"""Ringwatch tests. Build artifacts first: python -m ringwatch.build --out artifacts"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pytest

ART = Path(os.environ.get("RINGWATCH_ARTIFACTS", "artifacts"))
pytestmark = pytest.mark.skipif(not (ART / "run.joblib").exists(), reason="build artifacts first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["RINGWATCH_ARTIFACTS"] = str(ART)
    os.environ["DATABASE_URL"] = f"sqlite:///{tmp_path_factory.mktemp('db') / 'test.db'}"
    os.environ["ADMIN_TOKEN"] = "test-admin"
    os.environ["INTAKE_ENABLED"] = "0"
    os.environ.pop("DEMO_PASSCODE", None)
    os.environ.pop("ANTHROPIC_API_KEY", None)
    from fastapi.testclient import TestClient
    from ringwatch.service import api
    api.state = None
    return TestClient(api.app)


class FakeLLM:
    """Answers from the sources it is given: cites the first source, or refuses."""
    model = "fake"

    def __init__(self, behaviour="cite"):
        self.behaviour = behaviour

    def __call__(self, system, prompt):
        import re
        from ringwatch.service.assistant import REFUSAL
        ids = re.findall(r"^\[([^\]]+)\]", prompt, flags=re.M)
        if self.behaviour == "uncited":
            return "The applicant clearly committed fraud and should be declined.", 100, 20
        if self.behaviour == "invented":
            return "Income was verified [APP-99999].", 100, 10
        if "bonus" in prompt.lower() or "ceo" in prompt.lower():
            return REFUSAL, 100, 5
        return f"Relevant facts are in the first source [{ids[0]}].", 100, 12


# ------------------------------------------------------------------ data and leakage
def test_generator_is_deterministic(tmp_path):
    from ringwatch.data import generate
    a = generate.write(generate.build(7), tmp_path / "a")
    b = generate.write(generate.build(7), tmp_path / "b")
    assert a == b
    assert (tmp_path / "a" / "answer_key" / "labels.csv").exists()


def test_labels_and_proxies_never_reach_models():
    import joblib
    run = joblib.load(ART / "run.joblib")["run"]
    banned = {"is_fraud", "ring_id", "typology", "lookalike", "newcomer", "student", "applicant_age",
              "credit_history_months", "first_name", "last_name"}
    for cols in run.feature_cols.values():
        assert not banned & set(cols), banned & set(cols)
    apps = pd.read_csv(ART / "data" / "applications.csv")
    assert not {"is_fraud", "ring_id", "typology"} & set(apps.columns)


def test_known_fraud_only_from_training_window():
    import joblib
    run = joblib.load(ART / "run.joblib")["run"]
    assert run.known_fraud[run.apps.month > 18].sum() == 0


def test_evaluation_report_is_honest():
    import json
    ev = json.loads((ART / "evaluation.json").read_text())
    assert set(ev["gate"]) >= {"rings_found", "precision_lift", "lookalike_flag_rate", "fairness_max_ratio"}
    assert ev["all_passed"] == all(v["passed"] for v in ev["gate"].values())


# ------------------------------------------------------------------ document checks
def test_doc_checks_flag_altered_pay_stub():
    from ringwatch.service.scoring import PayStub, ScoreRequest, doc_flags
    req = ScoreRequest(stage="documents", applicant_id="P", credit_score=700, occupation="Teacher",
                       employer_id="EMP-00001", stated_income=90000, time_at_employer_months=24,
                       purchase_price=800000, comparable_value=800000, loan_amount=640000,
                       down_payment_account_id="A", property_id="X", broker_id="B", appraiser_id="AP",
                       lawyer_id="L", phone="p", device_id="d",
                       pay_stub=PayStub(gross_per_period=3500, ytd_gross=20000, periods_ytd=10, producer="Microsoft Word"))
    flags = doc_flags(req, pd.DataFrame({"employee_count": {"EMP-00001": 500}}), pd.Series(dtype=int))
    assert any("Year-to-date" in f for f in flags) and any("word processor" in f for f in flags)


# ------------------------------------------------------------------ citations
def test_citation_checker():
    from ringwatch.service.assistant import REFUSAL, check_citations
    assert check_citations("Income is $90,000 [APP-00001].", {"APP-00001"})[0]
    assert not check_citations("Income is $90,000 [APP-00002].", {"APP-00001"})[0]
    assert not check_citations("Income is ninety thousand dollars here.", {"APP-00001"})[0]
    assert check_citations(REFUSAL, set())[0]


# ------------------------------------------------------------------ API
def test_health_and_cases(client):
    assert client.get("/health").json()["status"] == "ok"
    cases = client.get("/cases").json()
    assert len(cases) >= 5
    detail = client.get(f"/cases/{cases[0]['case_id']}").json()
    assert detail["network"]["edges"] and detail["applications_detail"]


def test_roles_and_separation_of_duties(client):
    cid = client.get("/cases").json()[0]["case_id"]
    inv = {"X-Role": "investigator", "X-User": "alex"}
    assert client.post(f"/cases/{cid}/decisions", json={"action": "hold_funding"}, headers={"X-Role": "viewer"}).status_code == 403
    assert client.post(f"/cases/{cid}/decisions", json={"action": "hold_funding"}, headers=inv).status_code == 422
    r = client.post(f"/cases/{cid}/decisions", json={"action": "decline_application", "reason_code": "x"}, headers=inv).json()
    assert r["status"] == "requested"
    assert client.post(f"/decisions/{r['decision_id']}/approve", headers={"X-Role": "investigator", "X-User": "sam"}).status_code == 403
    assert client.post(f"/decisions/{r['decision_id']}/approve", headers={"X-Role": "fraud_manager", "X-User": "alex"}).status_code == 403
    assert client.post(f"/decisions/{r['decision_id']}/approve", headers={"X-Role": "fraud_manager", "X-User": "morgan"}).json()["status"] == "approved"
    assert any(a["action"] == "decision_approved" for a in client.get("/audit").json())


def test_dismissal_feeds_labels(client):
    cid = client.get("/cases").json()[-1]["case_id"]
    inv = {"X-Role": "investigator", "X-User": "alex"}
    assert client.post(f"/cases/{cid}/decisions", json={"action": "dismiss_case", "reason_code": "nope"}, headers=inv).status_code == 422
    client.post(f"/cases/{cid}/decisions", json={"action": "dismiss_case", "reason_code": "large_employer"}, headers=inv)
    assert any(l["case_id"] == cid and l["label"] == "not_fraud" for l in client.get("/feedback/labels").json())


def test_live_score_is_fast_and_explained(client):
    body = dict(stage="pre_closing", applicant_id="PER-NEW", credit_score=690, occupation="Truck driver",
                employer_id="EMP-00010", stated_income=125000, time_at_employer_months=8, purchase_price=780000,
                comparable_value=700000, appraised_value=800000, loan_amount=720000, down_payment_account_id="ACC-NEW",
                down_payment_gifted=True, down_payment_deposit_days_before_closing=5, property_id="PRP-NEW",
                broker_id="BRK-00001", appraiser_id="APR-00001", lawyer_id="LAW-00001", phone="+1-905-555-0101",
                device_id="DEV-new")
    times = []
    for _ in range(20):
        t = time.perf_counter()
        r = client.post("/score", json=body, headers={"X-Role": "underwriter"})
        times.append(time.perf_counter() - t)
        assert r.status_code == 200
    out = r.json()
    assert sorted(times)[18] < 2.0, "95th percentile over the 2 second target"
    assert out["reasons"] and out["suggested_conditions"]
    assert client.post("/score", json=dict(body, occupation="Astronaut"), headers={"X-Role": "underwriter"}).status_code == 422


def test_assistant_withholds_uncited_and_invented(client):
    from ringwatch.service import api
    s = api.get_state()
    cid = s.rings[0]["case_id"]
    good = s.ask(cid, "What links these files?", "rag", llm=FakeLLM(), log=False)
    assert good.valid and not good.refused and good.citations
    bad = s.ask(cid, "Summarise", "rag", llm=FakeLLM("uncited"), log=False)
    assert not bad.valid and bad.refused
    inv = s.ask(cid, "Summarise", "long_context", llm=FakeLLM("invented"), log=False)
    assert not inv.valid and "not in the sources" in inv.withheld_reason


def test_deletion_takes_effect_immediately(client):
    from ringwatch.service import api
    s = api.get_state()
    case = s.rings[0]
    rec = next(r for r in s.records(case["case_id"]) if r.kind == "document")
    client.post(f"/records/{rec.id}/correction", json={"state": "deleted", "reason": "test"},
                headers={"X-Role": "investigator", "X-User": "alex"})
    assert rec.id not in {r.id for r in s.records(case["case_id"])}
    s.store.clear_overrides(rec.id)


def test_assistant_scope_is_one_case(client):
    from ringwatch.service import api
    s = api.get_state()
    a, b = s.rings[0], s.rings[1]
    ids = {r.id for r in s.records(a["case_id"])}
    assert not ids & set(b["applications"]) - set(a["applications"])


def test_memory_gate_runs_end_to_end(client):
    from ringwatch.service import api, gate
    s = api.get_state()
    res = gate.run(s, FakeLLM())
    for mode in ("rag", "long_context"):
        o = res["options"][mode]
        assert o["decision"] in ("go", "conditional go", "no-go")
        assert o["hard_rules"]["2_deletion"]["held"] and o["hard_rules"]["4_access"]["held"]
    assert "memory_model" in res["deferred"]


def test_admin_endpoints_need_token(client):
    assert client.post("/memory-gate/run").status_code == 403


def test_hidden_ring_scoring_uses_frozen_models(tmp_path):
    import json as _json
    from ringwatch import hidden
    spec = {"groups": [{"name": "T1", "kind": "ring", "size": 8, "share": ["broker", "dp_account"], "gifted": True,
                        "deposit_days": [3, 10], "income_multiplier": [1.3, 1.4]},
                       {"name": "T2", "kind": "lookalike", "size": 6, "share": ["employer"], "employer_size": 800}]}
    p = tmp_path / "spec.json"
    p.write_text(_json.dumps(spec))
    rep = hidden.run(p, ART)
    assert rep["retrained"] is False
    assert set(rep["groups"]) == {"T1", "T2"} and rep["groups"]["T1"]["size"] == 8



def test_demo_passcode_locks_writes(client, monkeypatch):
    monkeypatch.setenv("DEMO_PASSCODE", "letmein")
    cid = client.get("/cases").json()[0]["case_id"]
    inv = {"X-Role": "investigator", "X-User": "alex"}
    r = client.post(f"/cases/{cid}/decisions", json={"action": "accept_case"}, headers=inv)
    assert r.status_code == 403 and "read-only" in r.json()["detail"]
    ok = client.post(f"/cases/{cid}/decisions", json={"action": "accept_case"}, headers={**inv, "X-Demo-Passcode": "letmein"})
    assert ok.status_code == 200
    me = client.get("/me", headers=inv).json()
    assert me["demo"]["passcode_required"] and not me["demo"]["unlocked"]
    assert not me["permissions"]["accept_case"]["allowed"]
    assert client.get("/me", headers={**inv, "X-Demo-Passcode": "letmein"}).json()["permissions"]["accept_case"]["allowed"]


def test_permissions_explain_why_not(client):
    me = client.get("/me", headers={"X-Role": "underwriter"}).json()
    assert me["home"] == "/intake"
    p = me["permissions"]["decline_application"]
    assert p["allowed"] and p["needs_approval_from"] == "fraud_manager"
    assert not me["permissions"]["approve_decisions"]["allowed"]
    assert "fraud manager" in me["permissions"]["approve_decisions"]["reason"]


def test_assistant_daily_limit(client, monkeypatch):
    from ringwatch.service import api
    monkeypatch.setitem(api.LIMITS, "visitor", 2)
    monkeypatch.setattr(api.AppState, "llm", property(lambda self: FakeLLM()))
    cid = client.get("/cases").json()[0]["case_id"]
    h = {"X-Role": "investigator", "X-Forwarded-For": "203.0.113.9"}
    codes = [client.post(f"/cases/{cid}/ask", json={"question": "What links these files?"}, headers=h).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_inbox_per_role(client):
    for role in ("investigator", "underwriter", "fraud_manager", "aml_officer", "broker_channel_manager", "model_risk", "viewer"):
        r = client.get("/inbox", headers={"X-Role": role})
        assert r.status_code == 200 and r.json()["role"] == role
    bcm = client.get("/inbox", headers={"X-Role": "broker_channel_manager"}).json()
    assert bcm["items"] and "case_count" in bcm["items"][0]


def test_live_intake_moves_through_stages(client):
    from ringwatch.service import api, intake
    s = api.get_state()
    it = intake.Intake(s, seed=3)
    for _ in range(12):
        it.new_file()
    for _ in range(4):
        it.advance(12)
    rows = client.get("/intake").json()
    assert len(rows) >= 12 and all("kind" not in r for r in rows)
    assert all(not any(k.startswith("_") for k in r["payload"]) for r in rows)
    assert any(r["stage"] == "pre_closing" and len(r["history"]) == 4 for r in rows)
    assert client.get("/intake-stats").json()["files_today"] >= 12
    uw = client.get("/inbox", headers={"X-Role": "underwriter"}).json()
    assert "files_needing_action" in uw["counts"]


def test_demo_reset(client):
    from ringwatch.service import api
    s = api.get_state()
    assert client.post("/admin/reset").status_code == 403
    assert client.post("/admin/reset?full=true", headers={"X-Admin-Token": "test-admin"}).json()["status"] == "reset"
    assert all(v["status"] == "new" for v in s.store.case_statuses().values())
    assert s.store.list_decisions() == [] and s.store.intake_count() == 0



def test_weekly_ring_forms_a_live_case(client):
    from datetime import datetime, timedelta
    from ringwatch.service import api, intake
    s = api.get_state()
    client.post("/admin/reset?full=true", headers={"X-Admin-Token": "test-admin"})
    it = intake.Intake(s, seed=4)
    plan = it.campaign()
    # pretend week 1 started two days ago, so all its files are due
    for w in plan["weeks"][:1]:
        w["arrivals"] = [(datetime.fromisoformat(a) - timedelta(days=2)).isoformat() for a in w["arrivals"]]
    s.store.set_setting("campaign", plan)
    assert it.emit_campaign_files() == plan["weeks"][0]["files"]
    for _ in range(4):
        it.advance(20)
    created = it.form_cases()
    assert created == ["CASE-L01"]
    cases = client.get("/cases").json()
    live = [c for c in cases if c["live"]]
    assert live and live[0]["case_id"] == "CASE-L01" and live[0]["applications"] >= 3
    d = client.get("/cases/CASE-L01").json()
    assert d["applications_detail"] and d["network"]["edges"]
    recs = s.records("CASE-L01")
    assert any(r.kind == "link" for r in recs) and any(r.id.startswith("LIVE-W1") for r in recs)
    good = s.ask("CASE-L01", "What links these files?", "rag", llm=FakeLLM(), log=False)
    assert good.valid
    inv = client.get("/inbox", headers={"X-Role": "investigator"}).json()
    assert inv["items"][0]["case_id"] == "CASE-L01" and inv["counts"]["new_live_cases"] == 1
    assert client.get("/intake-stats").json()["campaign"] is None  # background loop off in tests
    # nightly reset keeps the live case
    s.store.reset_demo()
    assert [c["case_id"] for c in s.store.list_live_cases()] == ["CASE-L01"]
