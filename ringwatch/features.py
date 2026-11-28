"""Application-level features (the baseline the graph must beat).

Protected-characteristic proxies (newcomer, student) and names are deliberately
excluded from every model. Length of credit history was removed in tuning round 1
because it acted as a newcomer proxy. Applicant age was removed in round 2: age is a
protected ground under the Ontario Human Rights Code and acted as a student proxy. They are used only by the fairness check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ringwatch.data.generate import OCCUPATIONS

APP_FEATURES = [
    "ltv", "loan_to_income", "income_vs_occupation", "time_at_employer_months", "credit_score",
    "down_payment_gifted", "dp_deposit_days", "appraisal_to_price",
    "price_to_comparable", "appraisal_to_comparable", "log_employer_size",
    "channel_broker", "channel_online", "has_co_applicant",
]


def load(data_dir) -> dict[str, pd.DataFrame]:
    from pathlib import Path
    d = Path(data_dir)
    names = ["applications", "people", "employers", "professionals", "properties", "accounts",
             "documents", "sales", "addresses"]
    return {n: pd.read_csv(d / f"{n}.csv") for n in names}


def application_features(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a = t["applications"].copy()
    p = t["people"].set_index("person_id")
    e = t["employers"].set_index("employer_id")
    a["ltv"] = a.loan_amount / a.appraised_value
    a["loan_to_income"] = a.loan_amount / a.stated_income
    a["income_vs_occupation"] = a.stated_income / a.occupation.map(OCCUPATIONS)
    a["credit_score"] = a.applicant_id.map(p.credit_score)
    a["credit_history_months"] = a.applicant_id.map(p.credit_history_months)
    a["applicant_age"] = a.applicant_id.map(p.age)
    a["down_payment_gifted"] = a.down_payment_gifted.astype(int)
    a["dp_deposit_days"] = a.down_payment_deposit_days_before_closing
    a["appraisal_to_price"] = a.appraised_value / a.purchase_price
    a["price_to_comparable"] = a.purchase_price / a.comparable_value
    a["appraisal_to_comparable"] = a.appraised_value / a.comparable_value
    a["log_employer_size"] = np.log1p(a.employer_id.map(e.employee_count))
    a["channel_broker"] = (a.channel == "broker").astype(int)
    a["channel_online"] = (a.channel == "online").astype(int)
    a["has_co_applicant"] = a.co_applicant_id.notna().astype(int)
    return a.set_index("application_id")
