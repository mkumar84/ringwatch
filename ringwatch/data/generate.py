"""Synthetic data generator for Ringwatch.

Creates a fictional mortgage book for Northbridge Financial Group: about 8,000
applications over 24 months in the GTA and Hamilton, six planted fraud rings,
a set of solo misrepresentation cases, and four innocent look-alike patterns.

Everything is synthetic. Ground-truth labels are written to a separate
``answer_key`` folder that no model, feature or prompt may read.

Run:  python -m ringwatch.data.generate --out data/generated --seed 7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

START = date(2024, 12, 1)  # month 1 = Dec 2024, month 24 = Nov 2026
N_MONTHS = 24

CITIES = {
    # city: (benchmark $ per sqft, weight)
    "Mississauga": (720, 0.20),
    "Brampton": (610, 0.16),
    "Toronto": (930, 0.22),
    "Oakville": (840, 0.08),
    "Burlington": (700, 0.07),
    "Hamilton": (560, 0.12),
    "Milton": (640, 0.06),
    "Vaughan": (800, 0.09),
}
STREETS = ["Maple", "Cedar", "Lakeshore", "Dundas", "Queen", "King", "Elm", "Birch", "Hurontario",
           "Erin Mills", "Winston Churchill", "Main", "Barton", "Upper James", "Bronte", "Trafalgar",
           "Derry", "Steeles", "Bovaird", "Britannia", "Eglinton", "Burnhamthorpe", "Mavis", "Creditview"]
FIRST = ["Aarav", "Priya", "Liam", "Olivia", "Noah", "Emma", "Mohammed", "Fatima", "Wei", "Mei", "Jacob",
         "Sophia", "Arjun", "Ananya", "Lucas", "Chloe", "Daniel", "Grace", "Omar", "Layla", "Ethan", "Ava",
         "Ravi", "Simran", "Mateo", "Isabella", "Kwame", "Ama", "Hiroshi", "Yuki", "Diego", "Camila",
         "Nathan", "Zoe", "Vikram", "Neha", "Samuel", "Hannah", "Tariq", "Sara", "Ivan", "Elena"]
LAST = ["Singh", "Patel", "Smith", "Brown", "Nguyen", "Chen", "Wang", "Khan", "Ali", "Martin", "Tremblay",
        "Roy", "Gagnon", "Wilson", "Taylor", "Kumar", "Sharma", "Li", "Zhang", "Garcia", "Rodriguez",
        "Lee", "Kim", "Park", "Hussain", "Ahmed", "MacDonald", "Campbell", "Anderson", "Thompson",
        "Silva", "Costa", "Okafor", "Mensah", "Ivanov", "Novak", "Fernandes", "Gill", "Dhillon", "Sidhu"]
OCCUPATIONS = {
    # occupation: median annual income
    "Registered nurse": 98000, "Software developer": 112000, "Retail supervisor": 52000,
    "Truck driver": 68000, "Accountant": 85000, "Teacher": 92000, "Electrician": 88000,
    "Warehouse associate": 46000, "Sales representative": 64000, "Pharmacist": 128000,
    "Project manager": 104000, "Administrative assistant": 51000, "Mechanic": 66000,
    "Customer service agent": 44000, "Engineer": 110000, "Physician": 260000,
    "Logistics coordinator": 58000, "Dental hygienist": 86000,
}


@dataclass
class World:
    rng: random.Random
    np_rng: np.random.Generator
    people: list = field(default_factory=list)
    employers: list = field(default_factory=list)
    professionals: list = field(default_factory=list)
    properties: list = field(default_factory=list)
    accounts: list = field(default_factory=list)
    applications: list = field(default_factory=list)
    documents: list = field(default_factory=list)
    sales: list = field(default_factory=list)
    labels: list = field(default_factory=list)  # answer key only
    counters: dict = field(default_factory=dict)

    def nid(self, prefix: str) -> str:
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}-{self.counters[prefix]:05d}"


# ---------------------------------------------------------------- helpers

def month_date(w: World, month: int) -> date:
    base = START + timedelta(days=30 * (month - 1))
    return base + timedelta(days=w.rng.randint(0, 27))


def phone(w: World) -> str:
    return f"+1-{w.rng.choice(['416','647','905','289','437','365'])}-{w.rng.randint(200,999)}-{w.rng.randint(1000,9999)}"


def address(w: World, city: str | None = None) -> dict:
    city = city or w.rng.choices(list(CITIES), weights=[v[1] for v in CITIES.values()])[0]
    return {"id": w.nid("ADR"), "street": f"{w.rng.randint(1, 4999)} {w.rng.choice(STREETS)} {w.rng.choice(['St','Ave','Rd','Dr','Cres','Blvd'])}",
            "city": city, "province": "ON"}


_addresses: dict[str, dict] = {}


def new_address(w: World, city: str | None = None) -> str:
    a = address(w, city)
    _addresses[a["id"]] = a
    return a["id"]


def new_person(w: World, *, age=None, credit=None, newcomer=None, student=None, last=None, addr=None,
               ph=None, dev=None, email=None) -> dict:
    first = w.rng.choice(FIRST)
    last = last or w.rng.choice(LAST)
    age = age or int(np.clip(w.np_rng.normal(38, 9), 22, 70))
    newcomer = w.rng.random() < 0.12 if newcomer is None else newcomer
    student = (age < 27 and w.rng.random() < 0.25) if student is None else student
    credit = credit or int(np.clip(w.np_rng.normal(720 if not newcomer else 680, 55), 540, 900))
    p = {
        "person_id": w.nid("PER"), "first_name": first, "last_name": last, "age": age,
        "credit_score": credit, "credit_history_months": int(max(3, (age - 18) * 12 * w.rng.uniform(0.3, 0.9))) if not newcomer else w.rng.randint(4, 36),
        "newcomer": newcomer, "student": student,
        "phone": ph or phone(w), "email": email or f"{first.lower()}.{last.lower()}{w.rng.randint(1,999)}@{w.rng.choice(['gmail.com','outlook.com','yahoo.ca','icloud.com'])}",
        "address_id": addr or new_address(w), "device_id": dev or f"DEV-{hashlib.md5(str(w.rng.random()).encode()).hexdigest()[:10]}",
    }
    w.people.append(p)
    return p


def new_employer(w: World, name: str, size: int, *, template=None) -> dict:
    e = {"employer_id": w.nid("EMP"), "name": name, "employee_count": size, "phone": phone(w),
         "address_id": new_address(w), "paystub_template": template or f"TPL-{w.nid('T')}"}
    w.employers.append(e)
    return e


def new_pro(w: World, kind: str, name: str | None = None) -> dict:
    p = {"professional_id": w.nid({"broker": "BRK", "appraiser": "APR", "lawyer": "LAW"}[kind]), "kind": kind,
         "name": name or f"{w.rng.choice(FIRST)} {w.rng.choice(LAST)}",
         "firm": f"{w.rng.choice(LAST)} {w.rng.choice(['Mortgage Group','Appraisals','Law Professional Corp.','Financial','Realty Services'])}",
         "licence": f"{kind[:1].upper()}{w.rng.randint(10000, 99999)}"}
    w.professionals.append(p)
    return p


def new_property(w: World, city=None, kind=None, building=None, addr=None) -> dict:
    city = city or w.rng.choices(list(CITIES), weights=[v[1] for v in CITIES.values()])[0]
    kind = kind or w.rng.choices(["detached", "semi", "townhouse", "condo"], weights=[0.35, 0.15, 0.2, 0.3])[0]
    sqft = {"detached": (1800, 3200), "semi": (1300, 2000), "townhouse": (1200, 1900), "condo": (550, 1100)}[kind]
    pr = {"property_id": w.nid("PRP"), "city": city, "kind": kind, "sqft": w.rng.randint(*sqft),
          "address_id": addr or new_address(w, city), "building_id": building}
    w.properties.append(pr)
    return pr


def new_account(w: World, holder: str | None, institution=None) -> dict:
    a = {"account_id": w.nid("ACC"), "holder_person_id": holder,
         "institution": institution or w.rng.choice(["Northbridge", "Big Five Bank A", "Big Five Bank B", "Credit Union C", "Online Bank D"])}
    w.accounts.append(a)
    return a


def comparable_value(prop: dict, month: int) -> float:
    psf = CITIES[prop["city"]][0] * {"detached": 1.0, "semi": 0.95, "townhouse": 0.92, "condo": 1.12}[prop["kind"]]
    drift = 1 + 0.002 * (month - 12)  # gentle market drift
    return psf * prop["sqft"] * drift


# ---------------------------------------------------------------- applications

def make_application(w: World, *, month: int, applicant: dict, prop: dict, broker: dict, appraiser: dict,
                     lawyer: dict, employer: dict, occupation: str, income_mult=1.0, appraisal_mult=None,
                     price_mult=None, gift=None, dp_account=None, co_applicant=None, paystub_template=None,
                     letter_template=None, altered_docs=False, label=None, ring_id=None, typology=None,
                     time_at_employer=None, device=None, ph=None, email=None, dp_deposit_days=None,
                     channel=None, lookalike=None) -> dict:
    true_income = OCCUPATIONS[occupation] * w.np_rng.lognormal(0, 0.18)
    stated_income = round(true_income * income_mult, -2)
    comp = comparable_value(prop, month)
    price = comp * (price_mult if price_mult else w.np_rng.normal(1.0, 0.05))
    appraised = price * (appraisal_mult if appraisal_mult else w.np_rng.normal(1.01, 0.025))
    gift = (w.rng.random() < 0.22) if gift is None else gift
    dp_pct = w.rng.choice([0.05, 0.1, 0.2, 0.2, 0.25]) if not gift else w.rng.choice([0.05, 0.1, 0.2])
    loan = price * (1 - dp_pct)
    app_date = month_date(w, month)
    app = {
        "application_id": w.nid("APP"), "month": month, "application_date": app_date.isoformat(),
        "funding_date": (app_date + timedelta(days=w.rng.randint(30, 75))).isoformat(),
        "applicant_id": applicant["person_id"], "co_applicant_id": co_applicant["person_id"] if co_applicant else None,
        "property_id": prop["property_id"], "broker_id": broker["professional_id"],
        "appraiser_id": appraiser["professional_id"], "lawyer_id": lawyer["professional_id"],
        "employer_id": employer["employer_id"], "occupation": occupation,
        "stated_income": stated_income, "time_at_employer_months": time_at_employer if time_at_employer is not None else int(max(1, w.np_rng.gamma(2.2, 26))),
        "purchase_price": round(price, -3), "appraised_value": round(appraised, -3),
        "comparable_value": round(comp, -3), "loan_amount": round(loan, -3),
        "down_payment": round(price * dp_pct, -2), "down_payment_gifted": gift,
        "down_payment_account_id": (dp_account or new_account(w, None if gift else applicant["person_id"]))["account_id"],
        "down_payment_deposit_days_before_closing": dp_deposit_days if dp_deposit_days is not None else int(w.np_rng.integers(20, 400)),
        "application_phone": ph or applicant["phone"], "application_email": email or applicant["email"],
        "application_device_id": device or applicant["device_id"],
        "channel": channel or w.rng.choice(["broker", "broker", "broker", "branch", "online"]),
    }
    w.applications.append(app)
    # documents: one pay stub, one employer letter, one appraisal
    tpl = paystub_template or employer["paystub_template"]
    period_pay = stated_income / 26
    ytd_periods = w.rng.randint(4, 24)
    ytd = period_pay * ytd_periods
    if altered_docs:
        # altered income: YTD often inconsistent, round numbers, template mismatch
        if w.rng.random() < 0.7:
            ytd = (true_income / 26) * ytd_periods
        if w.rng.random() < 0.6:
            period_pay = round(period_pay, -2)
    w.documents.append({"document_id": w.nid("DOC"), "application_id": app["application_id"], "kind": "pay_stub",
                        "template_fingerprint": tpl, "issuer_employer_id": employer["employer_id"],
                        "gross_per_period": round(period_pay, 2), "ytd_gross": round(ytd, 2),
                        "periods_ytd": ytd_periods, "font_signature": "Helvetica" if not altered_docs else w.rng.choice(["Helvetica", "Arial", "Calibri"]),
                        "metadata_producer": "PayrollPro 7.2" if not altered_docs else w.rng.choice(["PayrollPro 7.2", "Microsoft Word", "iLovePDF"])})
    w.documents.append({"document_id": w.nid("DOC"), "application_id": app["application_id"], "kind": "employer_letter",
                        "template_fingerprint": letter_template or f"LTR-{employer['employer_id']}",
                        "issuer_employer_id": employer["employer_id"], "stated_salary": stated_income,
                        "signatory_phone": employer["phone"], "metadata_producer": "Microsoft Word"})
    w.documents.append({"document_id": w.nid("DOC"), "application_id": app["application_id"], "kind": "appraisal",
                        "template_fingerprint": f"APR-{appraiser['professional_id']}", "appraiser_id": appraiser["professional_id"],
                        "appraised_value": app["appraised_value"], "comparable_value": app["comparable_value"]})
    w.labels.append({"application_id": app["application_id"], "is_fraud": bool(label), "ring_id": ring_id,
                     "typology": typology, "altered_documents": altered_docs,
                     "lookalike": lookalike})
    return app


# ---------------------------------------------------------------- world build

def build(seed: int = 7, n_background: int = 7430) -> World:
    _addresses.clear()
    w = World(random.Random(seed), np.random.default_rng(seed))
    rng = w.rng

    # Professionals: a long tail of normal ones, plus high-volume legitimate ones (look-alike 1)
    brokers = [new_pro(w, "broker") for _ in range(140)]
    appraisers = [new_pro(w, "appraiser") for _ in range(70)]
    lawyers = [new_pro(w, "lawyer") for _ in range(110)]
    big_broker = new_pro(w, "broker", "Dana Whitfield")
    big_appraiser = new_pro(w, "appraiser", "Gordon Pryce")
    big_lawyer = new_pro(w, "lawyer", "Okoye & Lam LLP")  # also the condo tower's closing lawyer
    for p in (big_broker, big_appraiser, big_lawyer):
        p["high_volume"] = True

    # Employers: many real ones, one large hospital (look-alike 3)
    employers = [new_employer(w, f"{rng.choice(LAST)} {rng.choice(['Logistics','Foods','Health','Tech','Manufacturing','Retail','Construction','Dental','Pharmacy','Services'])} {rng.choice(['Inc.','Ltd.','Corp.','Group'])}",
                              int(w.np_rng.lognormal(4, 1.3)) + 5) for _ in range(420)]
    hospital = new_employer(w, "Lakeshore General Hospital", 6200)
    # Applicants come from employers roughly in proportion to their headcount
    emp_weights = [e["employee_count"] for e in employers]

    occ_list = list(OCCUPATIONS)

    def background_app(month, applicant=None, prop=None, employer=None, broker=None, appraiser=None, lawyer=None,
                       occupation=None, **kw):
        applicant = applicant or new_person(w)
        occupation = occupation or rng.choice(occ_list)
        return make_application(
            w, month=month, applicant=applicant, prop=prop or new_property(w),
            broker=broker or (big_broker if rng.random() < 0.05 else rng.choice(brokers)),
            appraiser=appraiser or (big_appraiser if rng.random() < 0.06 else rng.choice(appraisers)),
            lawyer=lawyer or (big_lawyer if rng.random() < 0.03 else rng.choice(lawyers)),
            employer=employer or rng.choices(employers, weights=emp_weights)[0], occupation=occupation, **kw)

    # --- background book
    for _ in range(n_background):
        background_app(rng.randint(1, N_MONTHS))

    # --- look-alike 2: families buying near each other with real gifts from parents
    for f in range(18):
        surname = rng.choice(LAST)
        parent = new_person(w, last=surname, age=rng.randint(55, 72))
        gift_acct = new_account(w, parent["person_id"])
        city = rng.choice(list(CITIES))
        for _k in range(rng.randint(2, 4)):
            child = new_person(w, last=surname, age=rng.randint(26, 36))
            background_app(rng.randint(1, N_MONTHS), applicant=child, prop=new_property(w, city=city),
                           gift=True, dp_account=gift_acct, lookalike="LA2_family_gifts")

    # --- look-alike 3: large hospital, many applicants (nurses, pharmacists, physicians)
    for _ in range(240):
        background_app(rng.randint(1, N_MONTHS), employer=hospital,
                       occupation=rng.choice(["Registered nurse", "Registered nurse", "Pharmacist", "Physician", "Administrative assistant"]),
                       lookalike="LA3_large_employer")

    # --- look-alike 4: new-build condo tower, shared building and closing lawyer
    tower_addr = new_address(w, "Mississauga")
    _addresses[tower_addr]["street"] = "88 Harbourview Blvd"
    for _ in range(120):
        background_app(rng.randint(14, 20), prop=new_property(w, city="Mississauga", kind="condo", building="BLD-HARBOURVIEW", addr=tower_addr),
                       lawyer=big_lawyer, lookalike="LA4_condo_tower")

    # ------------------------------------------------------------ planted rings
    # R1 straw-buyer network
    r1_broker, r1_lawyer = rng.choice(brokers), rng.choice(lawyers)
    r1_accounts = [new_account(w, None, "Online Bank D") for _ in range(2)]
    r1_employer = rng.choice(employers)
    for i in range(18):
        buyer = new_person(w, age=rng.randint(21, 29), credit=rng.randint(640, 700), student=rng.random() < 0.4)
        background_app(rng.randint(6, 22), applicant=buyer, broker=r1_broker, lawyer=r1_lawyer,
                       employer=r1_employer, occupation=rng.choice(["Logistics coordinator", "Sales representative"]),
                       income_mult=rng.uniform(1.25, 1.45), gift=True, dp_account=rng.choice(r1_accounts),
                       letter_template="LTR-STRAW-01", altered_docs=True, dp_deposit_days=rng.randint(3, 20),
                       label=True, ring_id="R1", typology="straw_buyer")

    # R2 appraisal inflation: one appraiser with one broker; appraiser also does honest work
    r2_appr, r2_broker = rng.choice(appraisers), rng.choice(brokers)
    for i in range(20):
        background_app(rng.randint(3, 24), appraiser=r2_appr, broker=r2_broker,
                       appraisal_mult=rng.uniform(1.12, 1.22), price_mult=rng.uniform(1.06, 1.14),
                       label=True, ring_id="R2", typology="appraisal_inflation")
    for i in range(14):  # honest work by the same appraiser with other brokers
        background_app(rng.randint(1, 24), appraiser=r2_appr)

    # R3 property flip chain: related parties resell at rising prices, same lawyer
    r3_lawyer = rng.choice(lawyers)
    r3_broker = rng.choice(brokers)
    r3_people = [new_person(w) for _ in range(9)]
    for k in range(7):
        prop = new_property(w, city=rng.choice(["Hamilton", "Brampton"]))
        m = rng.randint(2, 10)
        mult = 1.0
        prev_owner = None
        for step in range(rng.randint(2, 3)):
            mult *= rng.uniform(1.14, 1.24)
            buyer = rng.choice([p for p in r3_people if p is not prev_owner])
            app = background_app(m, applicant=buyer, prop=prop, lawyer=r3_lawyer, broker=r3_broker,
                                 price_mult=mult, appraisal_mult=rng.uniform(1.0, 1.04),
                                 label=True, ring_id="R3", typology="flip_chain")
            if prev_owner:
                w.sales.append({"property_id": prop["property_id"], "seller_person_id": prev_owner["person_id"],
                                "buyer_person_id": buyer["person_id"], "sale_date": app["application_date"],
                                "price": app["purchase_price"]})
            prev_owner = buyer
            m = min(N_MONTHS, m + rng.randint(3, 6))

    # R4 employment mill: tiny shell employer issuing pay stubs for many applicants
    mill = new_employer(w, "Maple Crest Logistics Inc.", 4, template="TPL-MILL")
    mill_brokers = rng.sample(brokers, 3)
    for i in range(22):
        background_app(rng.randint(8, 24), employer=mill, broker=rng.choice(mill_brokers),
                       occupation=rng.choice(["Logistics coordinator", "Truck driver", "Warehouse associate"]),
                       income_mult=rng.uniform(1.5, 1.8), time_at_employer=rng.randint(6, 20),
                       altered_docs=True, label=True, ring_id="R4", typology="employment_mill")

    # R5 down-payment loop: the same funds pass through several buyers
    loop_accounts = [new_account(w, None, "Credit Union C") for _ in range(3)]
    r5_brokers = rng.sample(brokers, 2)
    for i in range(12):
        background_app(rng.randint(5, 23), broker=rng.choice(r5_brokers), gift=True,
                       dp_account=loop_accounts[i % 3], dp_deposit_days=rng.randint(2, 12),
                       income_mult=rng.uniform(1.05, 1.15),
                       label=True, ring_id="R5", typology="down_payment_loop")

    # R6 identity reuse: "different" people sharing phones and devices
    shared_phones = [phone(w) for _ in range(2)]
    shared_devices = ["DEV-ring6aaaa1", "DEV-ring6bbbb2"]
    for i in range(10):
        person = new_person(w, credit=rng.randint(600, 690), newcomer=True,
                            ph=shared_phones[i % 2], dev=shared_devices[i % 2])
        background_app(rng.randint(10, 24), applicant=person, income_mult=rng.uniform(1.2, 1.4),
                       label=True, ring_id="R6", typology="identity_reuse")

    # Solo misrepresentation (fraud for shelter): no links to anyone
    for i in range(45):
        background_app(rng.randint(1, N_MONTHS), income_mult=rng.uniform(1.3, 1.7), altered_docs=rng.random() < 0.5,
                       label=True, ring_id=None, typology="solo_income_misrepresentation")

    # Background labels default to not fraud (labels appended in make_application)
    return w


def write(w: World, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    key = out / "answer_key"
    key.mkdir(exist_ok=True)
    tables = {
        "applications": w.applications, "people": w.people, "employers": w.employers,
        "professionals": w.professionals, "properties": w.properties, "accounts": w.accounts,
        "documents": w.documents, "sales": w.sales, "addresses": list(_addresses.values()),
    }
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    big = {p["professional_id"] for p in w.professionals if p.get("high_volume")}
    apps = {a["application_id"]: a for a in w.applications}
    for l in w.labels:
        a = apps[l["application_id"]]
        if l["lookalike"] is None and not l["is_fraud"] and (a["broker_id"] in big or a["appraiser_id"] in big):
            l["lookalike"] = "LA1_high_volume_professional"
    pd.DataFrame(w.labels).to_csv(key / "labels.csv", index=False)
    summary = {
        "applications": len(w.applications),
        "fraud_applications": sum(l["is_fraud"] for l in w.labels),
        "rings": pd.DataFrame(w.labels).dropna(subset=["ring_id"]).groupby("ring_id").size().to_dict(),
        "documents": len(w.documents),
        "note": "Synthetic data. Fraud rate is deliberately higher than real-world rates so rings are measurable.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/generated")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(json.dumps(write(build(a.seed), Path(a.out)), indent=2))


if __name__ == "__main__":
    main()
