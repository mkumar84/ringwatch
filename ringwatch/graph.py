"""Relational graph model.

Follows the idea in Uber's collusion work: give each type of connection its own
weight, and feed the resulting graph score into the existing application model
as a feature rather than using it as a separate verdict.

Implementation: a decoupled relational model (SIGN-style). For each relation
type we aggregate neighbour signals over one and two hops, then a gradient-
boosted classifier learns how much each relation and hop matters. This trains
in seconds on a CPU at this data size and needs no GPU or deep-learning stack.

Leakage rules:
- Fraud labels only flow from applications in the training window that are
  dated before the application being scored ("known_fraud").
- Neighbour application-model scores are out-of-fold for training rows.

Super nodes: an entity shared by more than SUPER_NODE_DEGREE applications (a
large hospital, a condo tower, a high-volume appraiser) is removed as a link
and kept only as a count, as Uber did with high-degree shared entities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SUPER_NODE_DEGREE = 80
# Relations the graph model learns from (frozen at tuning round 2)
RELATIONS = ["person", "broker", "appraiser", "lawyer", "employer", "property", "dp_account",
             "phone", "device", "address", "seller"]
# Extra links used only to group flagged files into cases. Adding them to the model lowered
# precision in testing, so they stay out of it.
CASE_ONLY_RELATIONS = ["appraiser_broker", "lawyer_broker"]


def build_links(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a = t["applications"]
    people = t["people"].set_index("person_id")
    parts = []

    def rel(name, col_values):
        parts.append(pd.DataFrame({"application_id": a.application_id, "rel": name, "entity": col_values}))

    rel("person", a.applicant_id)
    co = a[a.co_applicant_id.notna()]
    parts.append(pd.DataFrame({"application_id": co.application_id, "rel": "person", "entity": co.co_applicant_id}))
    rel("broker", a.broker_id)
    rel("appraiser", a.appraiser_id)
    rel("lawyer", a.lawyer_id)
    rel("employer", a.employer_id)
    rel("property", a.property_id)
    rel("dp_account", a.down_payment_account_id)
    rel("phone", a.application_phone)
    rel("device", a.application_device_id)
    rel("address", a.applicant_id.map(people.address_id))
    # Professional pairings: a busy appraiser is normal; the same appraiser on most of one broker's
    # files is the concentration POL-003 §2 asks the collateral team to review.
    rel("appraiser_broker", a.appraiser_id + "|" + a.broker_id)
    rel("lawyer_broker", a.lawyer_id + "|" + a.broker_id)
    # Seller links: the applicant bought from someone who is also an applicant elsewhere
    s = t["sales"]
    if len(s):
        buyer_apps = a[["application_id", "applicant_id", "property_id"]].merge(
            s, left_on=["applicant_id", "property_id"], right_on=["buyer_person_id", "property_id"])
        parts.append(pd.DataFrame({"application_id": buyer_apps.application_id, "rel": "seller",
                                   "entity": buyer_apps.seller_person_id}))
        seller_apps = a.merge(s[["seller_person_id"]].drop_duplicates(), left_on="applicant_id",
                              right_on="seller_person_id")
        parts.append(pd.DataFrame({"application_id": seller_apps.application_id, "rel": "seller",
                                   "entity": seller_apps.seller_person_id}))
    links = pd.concat(parts, ignore_index=True).dropna().drop_duplicates()
    links["degree"] = links.groupby(["rel", "entity"]).application_id.transform("nunique")
    links["super_node"] = links.degree > SUPER_NODE_DEGREE
    return links


def neighbour_pairs(links: pd.DataFrame) -> pd.DataFrame:
    l = links[~links.super_node][["application_id", "rel", "entity"]]
    pairs = l.merge(l, on=["rel", "entity"], suffixes=("", "_nb"))
    pairs = pairs[pairs.application_id != pairs.application_id_nb]
    return pairs[["application_id", "rel", "entity", "application_id_nb"]].drop_duplicates(
        ["application_id", "rel", "application_id_nb"])


def graph_features(apps: pd.DataFrame, links: pd.DataFrame, pairs: pd.DataFrame, base_score: pd.Series,
                   doc_flags: pd.Series, known_fraud: pd.Series) -> pd.DataFrame:
    """apps: indexed by application_id with application_date.
    base_score: out-of-fold application-model score per application.
    known_fraud: 1 if the application is a confirmed fraud whose label is available, else 0.
    """
    date = pd.to_datetime(apps.application_date)
    p = pairs[pairs.rel.isin(RELATIONS)].copy()
    p["nb_score"] = p.application_id_nb.map(base_score).fillna(0)
    p["nb_doc"] = p.application_id_nb.map(doc_flags).fillna(0)
    prior = p.application_id_nb.map(date) < p.application_id.map(date)
    p["nb_known_fraud"] = p.application_id_nb.map(known_fraud).fillna(0) * prior

    g = p.groupby(["application_id", "rel"])
    agg = pd.DataFrame({
        "n": g.application_id_nb.nunique(),
        "known_fraud": g.nb_known_fraud.sum(),
        "mean_score": g.nb_score.mean(),
        "max_score": g.nb_score.max(),
        "mean_doc": g.nb_doc.mean(),
    }).unstack("rel").fillna(0)
    agg.columns = [f"{rel}__{stat}" for stat, rel in agg.columns]
    feats = agg.reindex(apps.index).fillna(0)
    for r in RELATIONS:
        for stat in ["n", "known_fraud", "mean_score", "max_score", "mean_doc"]:
            c = f"{r}__{stat}"
            if c not in feats:
                feats[c] = 0.0

    # Two-hop: neighbours' own one-hop suspicion
    hop1 = p.groupby("application_id").nb_score.mean().reindex(apps.index).fillna(0)
    p["nb_hop1"] = p.application_id_nb.map(hop1).fillna(0)
    feats["hop2_mean_score"] = p.groupby("application_id").nb_hop1.mean().reindex(apps.index).fillna(0)
    feats["hop1_mean_score"] = hop1
    feats["distinct_neighbours"] = p.groupby("application_id").application_id_nb.nunique().reindex(apps.index).fillna(0)
    feats["shared_entity_types"] = p.groupby("application_id").rel.nunique().reindex(apps.index).fillna(0)
    # Super-node counts kept as plain features
    sn = links[links.super_node & links.rel.isin(RELATIONS)].groupby("application_id").size()
    feats["super_node_links"] = sn.reindex(apps.index).fillna(0)
    return feats.sort_index(axis=1)


def explain_links(app_id: str, pairs: pd.DataFrame, known_fraud: pd.Series, apps: pd.DataFrame,
                  max_reasons: int = 3) -> list[str]:
    """Plain-language reasons from the specific shared links."""
    labels = {"person": "applicant", "broker": "broker", "appraiser": "appraiser", "lawyer": "lawyer",
              "employer": "employer", "property": "property", "dp_account": "down-payment account",
              "phone": "phone number", "device": "device", "address": "home address",
              "seller": "related seller", "appraiser_broker": "appraiser and broker pairing",
              "lawyer_broker": "lawyer and broker pairing"}
    p = pairs[pairs.application_id == app_id]
    if p.empty:
        return []
    p = p.assign(kf=p.application_id_nb.map(known_fraud).fillna(0))
    g = p.groupby(["rel", "entity"]).agg(n=("application_id_nb", "nunique"), kf=("kf", "sum")).reset_index()
    g = g.sort_values(["kf", "n"], ascending=False)
    out = []
    for _, r in g.head(max_reasons).iterrows():
        msg = f"Shares {labels[r.rel]} {r.entity} with {int(r.n)} other application{'s' if r.n != 1 else ''}"
        if r.kf:
            msg += f", {int(r.kf)} confirmed fraud"
        out.append(msg)
    return out
