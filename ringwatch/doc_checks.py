"""Document checks: altered pay stubs, reused letter templates, inflated appraisals.

Each check returns plain-language reasons so an underwriter can see why a
document was flagged. Checks use only the documents themselves and other
documents in the book, never fraud labels.
"""
from __future__ import annotations

import pandas as pd

PAYROLL_PRODUCERS = {"PayrollPro 7.2"}


def check_documents(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    d = t["documents"].copy()
    emp = t["employers"].set_index("employer_id")
    apps = t["applications"].set_index("application_id")
    d["reasons"] = [[] for _ in range(len(d))]

    def add(mask, reason):
        for i in d.index[mask]:
            d.at[i, "reasons"].append(reason)

    ps = d.kind == "pay_stub"
    implied = d.gross_per_period * d.periods_ytd
    add(ps & ((d.ytd_gross - implied).abs() / implied > 0.08),
        "Year-to-date pay doesn't match pay per period")
    add(ps & ((d.gross_per_period % 100) == 0), "Pay per period is a suspiciously round number")
    add(ps & ~d.metadata_producer.isin(PAYROLL_PRODUCERS) & d.metadata_producer.notna(),
        "Pay stub was produced by a word processor or PDF editor, not payroll software")
    add(ps & (d.font_signature.fillna("Helvetica") != "Helvetica"),
        "Pay stub font differs from this payroll system's standard")

    # Employer letters: a template shared by several applicants that isn't the employer's usual one
    # The employer's own letterhead is registered when the employer is verified (LTR-<employer id>).
    lt = d[d.kind == "employer_letter"]
    shared = lt.template_fingerprint.map(lt.template_fingerprint.value_counts())
    foreign = lt.template_fingerprint != ("LTR-" + lt.issuer_employer_id)
    add(d.index.isin(lt.index[foreign & (shared >= 3)]),
        "Employer letter doesn't use the employer's letterhead and the same template appears on other applications")

    # Small employers verifying many applicants
    per_emp = apps.groupby("employer_id").size()
    ratio = (per_emp / emp.employee_count).reindex(emp.index).fillna(0)
    heavy = ratio[(ratio > 1.0) & (per_emp.reindex(ratio.index).fillna(0) >= 5)].index
    add((d.kind == "employer_letter") & d.issuer_employer_id.isin(heavy),
        "Employer has more mortgage applicants than employees on record")

    ap = d.kind == "appraisal"
    add(ap & (d.appraised_value / d.comparable_value > 1.10),
        "Appraised value is more than 10% above area comparables")

    d["flagged"] = d["reasons"].map(bool)
    return d


def application_doc_signals(docs: pd.DataFrame) -> pd.DataFrame:
    g = docs.groupby("application_id")
    out = pd.DataFrame({
        "doc_flag_count": g["reasons"].agg(lambda s: sum(len(x) for x in s)),
        "doc_income_flag": docs[docs.kind.isin(["pay_stub", "employer_letter"])].groupby("application_id").flagged.max(),
        "doc_appraisal_flag": docs[docs.kind == "appraisal"].groupby("application_id").flagged.max(),
    }).fillna(0).astype(int)
    return out
