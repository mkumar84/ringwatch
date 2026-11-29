"""Live intake: new synthetic applications arrive every few minutes and move through the
underwriting stages, scored by the frozen models at each stage.

Most arrivals are ordinary files. Some reuse the links of an existing ring case (its broker,
employer, down-payment account, phone or device) with inflated income, the way a ring keeps
submitting files. Whether a file is ring-like is recorded for the demo only; the models never see it.
"""
from __future__ import annotations

import logging
import random
import threading
from datetime import datetime, timedelta, timezone

import networkx as nx
import pandas as pd

from ringwatch.service import scoring

log = logging.getLogger("ringwatch")
STAGES = list(scoring.STAGES)
RING_SHARE = 0.15
LIVE_RELS = {"applicant_id": "person", "broker_id": "broker", "appraiser_id": "appraiser", "lawyer_id": "lawyer",
             "employer_id": "employer", "property_id": "property", "down_payment_account_id": "dp_account",
             "phone": "phone", "device_id": "device"}
# Weekly rings: new entities never seen in the book, so each must be found from the live files alone
TEMPLATES = [
    {"week": 1, "typology": "straw_buyer", "files": 9, "spread_hours": 24},
    {"week": 2, "typology": "employment_mill", "files": 9, "spread_hours": 72},
    {"week": 3, "typology": "appraisal_inflation", "files": 8, "spread_hours": 72},
    {"week": 4, "typology": "identity_reuse", "files": 8, "spread_hours": 72},
]
MIN_CASE = 3


class Intake:
    def __init__(self, state, seed: int | None = None):
        self.s = state
        self.rng = random.Random(seed)
        apps = state.tables["applications"].set_index("application_id")
        labels = state.labels.is_fraud.reindex(apps.index).fillna(False)
        self.honest = apps[~labels.astype(bool)]
        self.apps = apps
        self.people = state.tables["people"].set_index("person_id")
        self._stop = threading.Event()

    # ------------------------------------------------------------ making a new file
    def _new_ids(self) -> dict:
        n = self.rng.randint(10**6, 10**7 - 1)
        return {"application_id": f"LIVE-{n}", "applicant_id": f"PER-L{n}", "property_id": f"PRP-L{n}",
                "phone": f"+1-{self.rng.choice(['416', '647', '905', '289'])}-{self.rng.randint(200, 999)}-{self.rng.randint(1000, 9999)}",
                "device_id": f"DEV-L{n}", "down_payment_account_id": f"ACC-L{n}"}

    def _payload(self, t: pd.Series, ids: dict, *, income_mult: float, gifted: bool, deposit: int) -> dict:
        true_income = float(t.stated_income)
        price = float(t.comparable_value) * self.rng.uniform(0.96, 1.05)
        return {
            **ids, "stage": "application", "credit_score": int(self.people.credit_score.get(t.applicant_id, 720)),
            "occupation": t.occupation, "employer_id": t.employer_id,
            "stated_income": round(true_income * income_mult, -2), "true_income": true_income,
            "time_at_employer_months": int(self.rng.choice([6, 9, 14, 30, 60, 96])),
            "purchase_price": round(price, -3), "comparable_value": float(t.comparable_value),
            "loan_amount": round(price * self.rng.choice([0.8, 0.8, 0.9, 0.95]), -3),
            "down_payment_gifted": gifted, "down_payment_deposit_days_before_closing": deposit,
            "broker_id": t.broker_id, "appraiser_id": t.appraiser_id, "lawyer_id": t.lawyer_id,
            "channel": t.channel,
        }

    # ------------------------------------------------------------ weekly ring campaigns
    def campaign(self) -> dict:
        plan = self.s.store.get_setting("campaign")
        if plan:
            return plan
        start = datetime.now(timezone.utc)
        rng = random.Random(int(start.timestamp()))
        weeks = []
        for t in TEMPLATES:
            w0 = start + timedelta(days=7 * (t["week"] - 1))
            # first file within the hour, the rest spread across the window
            offs = sorted([0.2] + [rng.uniform(0.5, t["spread_hours"]) for _ in range(t["files"] - 1)])
            weeks.append({**t, "starts": w0.isoformat(),
                          "arrivals": [(w0 + timedelta(hours=h)).isoformat() for h in offs], "emitted": 0})
        plan = {"start": start.isoformat(), "ends": (start + timedelta(days=28)).isoformat(), "weeks": weeks}
        self.s.store.set_setting("campaign", plan)
        return plan

    def _campaign_payload(self, week: dict, i: int) -> dict:
        k, typ = week["week"], week["typology"]
        t = self.honest.iloc[self.rng.randrange(len(self.honest))]
        ids = self._new_ids()
        ids["application_id"] = f"LIVE-W{k}-{i + 1:02d}{self.rng.randint(100, 999)}"
        if typ == "straw_buyer":
            p = self._payload(t, ids, income_mult=self.rng.uniform(1.3, 1.45), gifted=True, deposit=self.rng.randint(3, 12))
            p.update(broker_id=f"BRK-W{k}", lawyer_id=f"LAW-W{k}", down_payment_account_id=f"ACC-W{k}-{i % 2 + 1}",
                     credit_score=self.rng.randint(640, 700))
            p["_altered"] = self.rng.random() < 0.5
        elif typ == "employment_mill":
            occ = self.rng.choice(["Truck driver", "Warehouse associate", "Logistics coordinator"])
            t = self.honest[self.honest.occupation == occ].iloc[self.rng.randrange((self.honest.occupation == occ).sum())]
            p = self._payload(t, ids, income_mult=self.rng.uniform(1.5, 1.8), gifted=False, deposit=self.rng.randint(40, 200))
            p.update(employer_id=f"EMP-W{k}", broker_id=f"BRK-W{k}-{i % 2 + 1}",
                     time_at_employer_months=self.rng.randint(6, 18))
            p["_altered"] = self.rng.random() < 0.8
        elif typ == "appraisal_inflation":
            p = self._payload(t, ids, income_mult=self.rng.uniform(1.0, 1.1), gifted=False, deposit=self.rng.randint(60, 300))
            p["purchase_price"] = round(p["comparable_value"] * self.rng.uniform(1.06, 1.12), -3)
            p["loan_amount"] = round(p["purchase_price"] * 0.8, -3)
            p.update(appraiser_id=f"APR-W{k}", broker_id=f"BRK-W{k}")
            p["_altered"] = False
            p["_appraisal_mult"] = self.rng.uniform(1.14, 1.22)
        else:  # identity_reuse
            p = self._payload(t, ids, income_mult=self.rng.uniform(1.2, 1.4), gifted=False, deposit=self.rng.randint(30, 200))
            # Two phones and two devices, mixed so every file links to the others through one or the other
            p.update(phone=f"+1-647-555-0{k}{i % 2}{i % 2}", device_id=f"DEV-W{k}-{(i // 2) % 2 + 1}",
                     credit_score=self.rng.randint(600, 680))
            p["_altered"] = self.rng.random() < 0.3
        p.setdefault("_appraisal_mult", self.rng.uniform(0.98, 1.04))
        p["_case_hint"] = None
        p["_campaign_week"] = k
        return p

    def emit_campaign_files(self) -> int:
        plan = self.campaign()
        nowt = datetime.now(timezone.utc)
        n = 0
        for w in plan["weeks"]:
            due = [a for a in w["arrivals"] if datetime.fromisoformat(a) <= nowt]
            while w["emitted"] < len(due):
                p = self._campaign_payload(w, w["emitted"])
                res = self._score(p)
                self.s.store.add_intake({"id": p["application_id"], "kind": "ring_like", "stage": "application",
                                         "payload": p, "result": res, "case_id": None, "history": [self._hist(res)]})
                w["emitted"] += 1
                n += 1
        if n:
            self.s.store.set_setting("campaign", plan)
        return n

    def campaign_status(self) -> dict:
        plan = self.campaign()
        nowt = datetime.now(timezone.utc)
        start, ends = datetime.fromisoformat(plan["start"]), datetime.fromisoformat(plan["ends"])
        week = min(4, max(1, (nowt - start).days // 7 + 1))
        live = self.s.store.list_live_cases()
        upcoming = [w["starts"] for w in plan["weeks"] if datetime.fromisoformat(w["starts"]) > nowt]
        return {"week": week if nowt < ends else None, "weeks_total": 4, "active": nowt < ends,
                "started": plan["start"], "ends": plan["ends"], "next_ring_starts": upcoming[0] if upcoming else None,
                "rings_started": sum(1 for w in plan["weeks"] if datetime.fromisoformat(w["starts"]) <= nowt),
                "cases_emerged": len(live)}

    # ------------------------------------------------------------ live graph and case formation
    def live_context(self, exclude: str | None = None) -> dict:
        rows = [r for r in self.s.store.list_intake(None, include_kind=True) if r["id"] != exclude]
        links, base, docs, dates = [], {}, {}, {}
        for r in rows:
            p = r["payload"]
            for col, rel in LIVE_RELS.items():
                if p.get(col):
                    links.append((r["id"], rel, p[col]))
            base[r["id"]] = r["result"]["scores"]["baseline"]
            docs[r["id"]] = len([x for x in r["result"]["reasons"] if "Pay" in x or "letter" in x or "Appraised" in x])
            dates[r["id"]] = (r["created_at"] or "")[:10]
        return {"links": pd.DataFrame(links, columns=["application_id", "rel", "entity"]),
                "base": pd.Series(base, dtype=float), "docs": pd.Series(docs, dtype=float),
                "dates": pd.Series(dates, dtype=str), "rows": rows}

    def form_cases(self) -> list[str]:
        """Group alerted live files that share specific links into new cases (CASE-L01, ...).
        Files already attached to a book case are left with it."""
        ctx = self.live_context()
        rows = {r["id"]: r for r in ctx["rows"]}
        alerted = {i for i, r in rows.items() if r["result"]["alert"]
                   and not (r.get("case_id") or "").startswith("CASE-0")}
        book_deg = self.s.run.links.groupby(["rel", "entity"]).application_id.nunique()
        L = ctx["links"]
        L = L[L.application_id.isin(alerted) & ~L.rel.isin(["person", "property"])]
        if L.empty:
            return []
        keep = pd.Series([book_deg.get((r, e), 0) <= 30 for r, e in zip(L.rel, L.entity)], index=L.index, dtype=bool)
        L = L[keep]  # skip common professionals shared by many book files
        G = nx.Graph()
        shared = {}
        for (rel, ent), grp in L.groupby(["rel", "entity"]):
            ids = sorted(set(grp.application_id))
            if len(ids) < 2:
                continue
            shared[(rel, ent)] = ids
            for a, b in zip(ids, ids[1:]):
                G.add_edge(a, b)
        existing = {c["case_id"]: set(c["applications"]) for c in self.s.store.list_live_cases()}
        created = []
        for comp in nx.connected_components(G):
            if len(comp) < MIN_CASE:
                continue
            cid = next((k for k, v in existing.items() if v & comp), None)
            if cid is None:
                cid = f"CASE-L{len(existing) + len(created) + 1:02d}"
            ents = sorted(({"rel": r, "entity": e, "applications": len(set(ids) & comp)}
                           for (r, e), ids in shared.items() if set(ids) & comp), key=lambda x: -x["applications"])
            risk = float(sum(rows[i]["result"]["scores"]["combined"] for i in comp) / len(comp))
            if self.s.store.upsert_live_case(cid, sorted(comp), ents[:8], risk):
                created.append(cid)
                self.s.store.init_cases([cid])
                self.s.store.log("system", "system", "case_emerged", cid,
                                 {"applications": len(comp), "top_link": ents[0] if ents else None}, self.s.model_version)
            for i in comp:
                if rows[i].get("case_id") != cid:
                    self.s.store.update_intake(i, case_id=cid)
        return created

    def new_file(self) -> dict:
        ids = self._new_ids()
        if self.rng.random() < RING_SHARE and self.s.rings:
            case = self.rng.choice(self.s.rings[:6])
            t = self.apps.loc[self.rng.choice(case["applications"])]
            p = self._payload(t, ids, income_mult=self.rng.uniform(1.3, 1.6), gifted=True,
                              deposit=self.rng.randint(3, 12))
            # Reuse the ring's strongest specific link where it is one a new file can carry
            for e in case["shared_entities"]:
                if e["rel"] == "dp_account":
                    p["down_payment_account_id"] = e["entity"]
                    break
                if e["rel"] in ("phone", "device"):
                    p["phone" if e["rel"] == "phone" else "device_id"] = e["entity"]
                    break
            kind, case_hint = "ring_like", case["case_id"]
        else:
            t = self.honest.iloc[self.rng.randrange(len(self.honest))]
            gifted = self.rng.random() < 0.2
            p = self._payload(t, ids, income_mult=self.rng.uniform(0.97, 1.05), gifted=gifted,
                              deposit=self.rng.randint(30, 300))
            kind, case_hint = "honest", None
        p["_case_hint"] = case_hint
        p["_altered"] = kind == "ring_like" and self.rng.random() < 0.6
        p["_appraisal_mult"] = self.rng.uniform(1.10, 1.2) if (kind == "ring_like" and self.rng.random() < 0.3) else self.rng.uniform(0.98, 1.04)
        res = self._score(p)
        self.s.store.add_intake({"id": ids["application_id"], "kind": kind, "stage": "application",
                                 "payload": p, "result": res, "case_id": self._case_for(res, case_hint),
                                 "history": [self._hist(res)]})
        return res

    # ------------------------------------------------------------ stages
    def _stage_payload(self, p: dict, stage: str) -> dict:
        q = {k: v for k, v in p.items() if not k.startswith("_") and k != "true_income"}
        q["application_date"] = datetime.now(timezone.utc).date()
        q["stage"] = stage
        if stage in ("documents", "appraisal", "pre_closing"):
            per = p["stated_income"] / 26
            periods = 10
            ytd = (p["true_income"] / 26 if p["_altered"] else per) * periods
            q["pay_stub"] = {"gross_per_period": round(per, -2) if p["_altered"] else round(per, 2),
                             "ytd_gross": round(ytd, 2), "periods_ytd": periods,
                             "producer": "Microsoft Word" if p["_altered"] else "PayrollPro 7.2"}
            q["employer_letter"] = {"template_fingerprint": f"LTR-{p['employer_id']}"}
        if stage in ("appraisal", "pre_closing"):
            q["appraised_value"] = round(p["comparable_value"] * p["_appraisal_mult"], -3)
        return q

    def _score(self, p: dict, stage: str = "application") -> dict:
        req = scoring.ScoreRequest(**self._stage_payload(p, stage))
        ctx = self.live_context(exclude=p["application_id"])
        return scoring.score(req, self.s.run, self.s.tables, self.s.threshold, self.s.model_version, extra=ctx)

    @staticmethod
    def _hist(res: dict) -> dict:
        return {"stage": res["stage"], "combined": res["scores"]["combined"], "alert": res["alert"],
                "recommendation": res["recommendation"]}

    def _case_for(self, res: dict, hint: str | None) -> str | None:
        # A file joins a case only when it is alerted and actually links to that case's applications
        if not res["alert"] or not hint:
            return None
        return hint if res["linked_applications"] > 0 else None

    def advance(self, max_items: int = 4) -> None:
        rows = [r for r in self.s.store.list_intake(200, include_kind=True) if r["stage"] != "pre_closing"]
        for r in sorted(rows, key=lambda x: x["updated_at"])[:max_items]:
            nxt = STAGES[STAGES.index(r["stage"]) + 1]
            res = self._score(r["payload"], nxt)
            hist = (r.get("history") or []) + [self._hist(res)]
            self.s.store.update_intake(r["id"], stage=nxt, result=res, history=hist,
                                       case_id=r.get("case_id") or self._case_for(res, r["payload"].get("_case_hint")))

    # ------------------------------------------------------------ loop
    def tick(self) -> None:
        self.advance()
        self.new_file()
        self.emit_campaign_files()
        self.form_cases()
        self.s.store.trim_intake(400)

    def run_forever(self, every_s: int) -> None:
        if self.s.store.intake_count() < 8:
            for _ in range(8):  # a few files so the desk isn't empty on first start
                self.new_file()
            for _ in range(3):
                self.advance(6)
        try:
            self.emit_campaign_files()
            self.form_cases()
        except Exception:  # noqa: BLE001
            log.exception("Campaign start failed")
        while not self._stop.wait(every_s):
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                log.exception("Intake tick failed")

    def stop(self) -> None:
        self._stop.set()
