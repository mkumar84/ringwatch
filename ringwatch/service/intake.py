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
import time

import pandas as pd

from ringwatch.service import scoring

log = logging.getLogger("ringwatch")
STAGES = list(scoring.STAGES)
RING_SHARE = 0.2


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
        return scoring.score(req, self.s.run, self.s.tables, self.s.threshold, self.s.model_version)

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
        self.s.store.trim_intake(300)

    def run_forever(self, every_s: int) -> None:
        if self.s.store.intake_count() < 8:
            for _ in range(8):  # a few files so the desk isn't empty after a reset
                self.new_file()
            for _ in range(3):
                self.advance(6)
        while not self._stop.wait(every_s):
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                log.exception("Intake tick failed")

    def stop(self) -> None:
        self._stop.set()
