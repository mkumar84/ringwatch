"""Evidence records and knowledge-base sections the assistant may cite.

Every record has a stable id. The assistant may only cite ids it was given,
and corrections or deletions apply the moment they are saved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ringwatch.data.generate import OCCUPATIONS

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge"

REL_LABEL = {"person": "applicant", "broker": "broker", "appraiser": "appraiser", "lawyer": "lawyer",
             "employer": "employer", "property": "property", "dp_account": "down-payment account",
             "phone": "phone number", "device": "device", "address": "home address", "seller": "seller",
             "appraiser_broker": "appraiser and broker pairing", "lawyer_broker": "lawyer and broker pairing"}


@dataclass
class Record:
    id: str
    title: str
    text: str
    kind: str  # application | document | link | sale | policy


def load_kb(overrides: dict | None = None) -> list[Record]:
    out = []
    for f in sorted(KB_DIR.glob("*.md")):
        doc_id = f.stem.split("-")[0] + "-" + f.stem.split("-")[1]
        body = f.read_text()
        title = body.splitlines()[0].lstrip("# ").strip()
        for m in re.finditer(r"^## (\d+)\. (.+?)\n(.*?)(?=^## |\Z)", body, flags=re.S | re.M):
            sid = f"{doc_id} §{m.group(1)}"
            text = m.group(3).strip()
            if overrides and sid in overrides:
                text = overrides[sid]
            out.append(Record(sid, f"{title} — {m.group(2)}", text, "policy"))
    return out


def case_records(case: dict, t: dict[str, pd.DataFrame], docs: pd.DataFrame, overrides: dict) -> list[Record]:
    apps = t["applications"].set_index("application_id")
    people = t["people"].set_index("person_id")
    emp = t["employers"].set_index("employer_id")
    pros = t["professionals"].set_index("professional_id")
    out: list[Record] = []
    for aid in case["applications"]:
        a = apps.loc[aid]
        p = people.loc[a.applicant_id]
        e = emp.loc[a.employer_id]
        typical = OCCUPATIONS[a.occupation]
        text = (
            f"Application {aid} dated {a.application_date}, funding scheduled {a.funding_date}. "
            f"Applicant {a.applicant_id} ({p.first_name} {p.last_name}), credit score {p.credit_score}. "
            f"Occupation {a.occupation} at {e['name']} ({a.employer_id}, {e.employee_count} employees on record), "
            f"{a.time_at_employer_months} months at employer. Stated income ${a.stated_income:,.0f}; "
            f"typical income for the occupation ${typical:,.0f}. "
            f"Property {a.property_id}: purchase price ${a.purchase_price:,.0f}, appraised ${a.appraised_value:,.0f}, "
            f"area comparable ${a.comparable_value:,.0f}. Loan ${a.loan_amount:,.0f}. "
            f"Down payment ${a.down_payment:,.0f}, {'gifted' if a.down_payment_gifted else 'own funds'}, "
            f"from account {a.down_payment_account_id}, deposited {a.down_payment_deposit_days_before_closing} days before closing. "
            f"Broker {a.broker_id} ({pros.loc[a.broker_id, 'name']}), appraiser {a.appraiser_id} ({pros.loc[a.appraiser_id, 'name']}), "
            f"lawyer {a.lawyer_id} ({pros.loc[a.lawyer_id, 'name']}). "
            f"Application phone {a.application_phone}, device {a.application_device_id}, channel {a.channel}."
        )
        out.append(Record(aid, f"Application {aid}", text, "application"))
        for d in docs[docs.application_id == aid].itertuples():
            if d.kind == "pay_stub":
                body = (f"Pay stub {d.document_id} for application {aid}, issued by {d.issuer_employer_id}: "
                        f"gross per period ${d.gross_per_period:,.2f}, year-to-date ${d.ytd_gross:,.2f} over "
                        f"{int(d.periods_ytd)} periods, produced by {d.metadata_producer}.")
            elif d.kind == "employer_letter":
                body = (f"Employer letter {d.document_id} for application {aid}, issuer {d.issuer_employer_id}, "
                        f"stated salary ${d.stated_salary:,.0f}, template {d.template_fingerprint}.")
            else:
                body = (f"Appraisal {d.document_id} for application {aid} by {d.appraiser_id}: "
                        f"appraised ${d.appraised_value:,.0f} against comparable ${d.comparable_value:,.0f}.")
            if d.reasons:
                body += " Document checks: " + "; ".join(d.reasons) + "."
            out.append(Record(d.document_id, f"{d.kind.replace('_', ' ').title()} {d.document_id}", body, "document"))
    for i, s in enumerate(case["shared_entities"], 1):
        rid = f"{case['case_id']}-LINK-{i}"
        out.append(Record(rid, f"Shared link {i}",
                          f"In case {case['case_id']}, {s['applications']} applications share the same "
                          f"{REL_LABEL.get(s['rel'], s['rel'])} {s['entity']}.", "link"))
    sales = t["sales"]
    case_people = set(apps.loc[case["applications"], "applicant_id"])
    for i, s in enumerate(sales[sales.buyer_person_id.isin(case_people) | sales.seller_person_id.isin(case_people)].itertuples(), 1):
        rid = f"{case['case_id']}-SALE-{i}"
        out.append(Record(rid, f"Sale record {i}",
                          f"Property {s.property_id} sold by {s.seller_person_id} to {s.buyer_person_id} on {s.sale_date} "
                          f"for ${s.price:,.0f}.", "sale"))
    # Apply corrections and deletions
    final = []
    for rec in out:
        o = overrides.get(rec.id)
        if o and o["state"] == "deleted":
            continue
        if o and o["state"] == "corrected":
            rec = Record(rec.id, rec.title, o["content"], rec.kind)
        final.append(rec)
    return final


def live_case_records(case: dict, rows: dict, overrides: dict) -> list[Record]:
    """Evidence for a case that formed from live files. rows: intake rows by id."""
    out: list[Record] = []
    for aid in case["applications"]:
        r = rows.get(aid)
        if not r:
            continue
        p, res = r["payload"], r["result"]
        typical = OCCUPATIONS.get(p["occupation"], 0)
        text = (
            f"Live application {aid} received {(r['created_at'] or '')[:10]}, now at the {r['stage'].replace('_', ' ')} stage. "
            f"Applicant {p['applicant_id']}, credit score {p['credit_score']}. Occupation {p['occupation']} at employer "
            f"{p['employer_id']}, {p['time_at_employer_months']} months. Stated income ${p['stated_income']:,.0f}; "
            f"typical income for the occupation ${typical:,.0f}. Purchase price ${p['purchase_price']:,.0f}, area comparable "
            f"${p['comparable_value']:,.0f}, loan ${p['loan_amount']:,.0f}. Down payment "
            f"{'gifted' if p['down_payment_gifted'] else 'own funds'} from account {p['down_payment_account_id']}, deposited "
            f"{p['down_payment_deposit_days_before_closing']} days before closing. Broker {p['broker_id']}, appraiser "
            f"{p['appraiser_id']}, lawyer {p['lawyer_id']}. Phone {p['phone']}, device {p['device_id']}. "
            f"Latest check: {res['recommendation']} (score {res['scores']['combined']:.2f})."
        )
        if res.get("reasons"):
            text += " Reasons: " + "; ".join(res["reasons"]) + "."
        out.append(Record(aid, f"Live application {aid}", text, "application"))
    for i, s in enumerate(case["shared_entities"], 1):
        rid = f"{case['case_id']}-LINK-{i}"
        out.append(Record(rid, f"Shared link {i}",
                          f"In case {case['case_id']}, {s['applications']} applications share the same "
                          f"{REL_LABEL.get(s['rel'], s['rel'])} {s['entity']}.", "link"))
    final = []
    for rec in out:
        o = overrides.get(rec.id)
        if o and o["state"] == "deleted":
            continue
        if o and o["state"] == "corrected":
            rec = Record(rec.id, rec.title, o["content"], rec.kind)
        final.append(rec)
    return final
