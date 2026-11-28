"""Training, scoring and ring assembly.

Three models:
1. Baseline: application features + document checks (today's per-application view).
2. Graph model: relational features only -> ring-risk score.
3. Combined: baseline features + graph score (Uber's pattern: graph score as a feature).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from ringwatch import doc_checks, features, graph

TRAIN_MONTHS = 18
MODEL_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                    class_weight="balanced", random_state=7)
DOC_COLS = ["doc_flag_count", "doc_income_flag", "doc_appraisal_flag"]


def _model():
    return HistGradientBoostingClassifier(**MODEL_PARAMS)


def _oof(X: pd.DataFrame, y: pd.Series, folds: int = 5) -> pd.Series:
    out = pd.Series(0.0, index=X.index)
    skf = StratifiedKFold(folds, shuffle=True, random_state=7)
    for tr, va in skf.split(X, y):
        m = _model().fit(X.iloc[tr], y.iloc[tr])
        out.iloc[va] = m.predict_proba(X.iloc[va])[:, 1]
    return out


@dataclass
class Run:
    apps: pd.DataFrame
    docs: pd.DataFrame
    links: pd.DataFrame
    pairs: pd.DataFrame
    scores: pd.DataFrame          # baseline, graph, combined per application
    graph_feats: pd.DataFrame
    known_fraud: pd.Series
    models: dict
    feature_cols: dict


def run(data_dir: str | Path, labels: pd.Series, train_months: int = TRAIN_MONTHS) -> Run:
    """labels: is_fraud indexed by application_id. Only training-window labels are used."""
    t = features.load(data_dir)
    apps = features.application_features(t)
    docs = doc_checks.check_documents(t)
    dsig = doc_checks.application_doc_signals(docs).reindex(apps.index).fillna(0)
    apps = apps.join(dsig)

    train = apps.month <= train_months
    y = labels.reindex(apps.index).fillna(0).astype(int)
    known_fraud = (y * train).astype(int)  # labels outside the training window are hidden

    base_cols = features.APP_FEATURES + DOC_COLS
    Xb = apps[base_cols]

    # 1. Baseline: out-of-fold on train, fitted model on test
    base = pd.Series(0.0, index=apps.index)
    base[train] = _oof(Xb[train], y[train])
    m_base = _model().fit(Xb[train], y[train])
    base[~train] = m_base.predict_proba(Xb[~train])[:, 1]

    # 2. Graph model
    links = graph.build_links(t)
    pairs = graph.neighbour_pairs(links)
    gf = graph.graph_features(apps, links, pairs, base, apps.doc_flag_count, known_fraud)
    gscore = pd.Series(0.0, index=apps.index)
    gscore[train] = _oof(gf[train], y[train])
    m_graph = _model().fit(gf[train], y[train])
    gscore[~train] = m_graph.predict_proba(gf[~train])[:, 1]

    # 3. Combined
    Xc = Xb.assign(graph_score=gscore)
    comb = pd.Series(0.0, index=apps.index)
    comb[train] = _oof(Xc[train], y[train])
    m_comb = _model().fit(Xc[train], y[train])
    comb[~train] = m_comb.predict_proba(Xc[~train])[:, 1]

    scores = pd.DataFrame({"baseline": base, "graph": gscore, "combined": comb})
    return Run(apps, docs, links, pairs, scores, gf, known_fraud,
               {"baseline": m_base, "graph": m_graph, "combined": m_comb},
               {"baseline": base_cols, "graph": list(gf.columns), "combined": base_cols + ["graph_score"]})


def alert_threshold(scores: pd.Series, budget: int) -> float:
    return float(scores.sort_values(ascending=False).iloc[budget - 1]) if len(scores) >= budget else 0.0


def assemble_rings(r: Run, flagged: pd.Index, min_size: int = 3, min_strength: float = 0.33) -> list[dict]:
    """Group flagged applications that share specific entities into ring cases.

    Each shared entity adds max(1/log2(1 + degree), half the share of its files already flagged) to the
    link between two applications, so a shared
    down-payment account used by 4 files counts far more than a broker with 60 files. Links below
    min_strength are ignored; this stops common professionals from chaining unrelated files into one
    giant case. Confirmed-fraud applications join as context so new alerts attach to known rings."""
    nodes = set(flagged) | set(r.known_fraud[r.known_fraud == 1].index)
    p = r.pairs[r.pairs.application_id.isin(nodes) & r.pairs.application_id_nb.isin(nodes)]
    p = p[p.application_id < p.application_id_nb]
    deg = r.links.groupby(["rel", "entity"]).degree.first()
    # Concentration: share of an entity's applications that are already flagged or confirmed
    ln = r.links[~r.links.super_node]
    conc = ln.assign(f=ln.application_id.isin(nodes)).groupby(["rel", "entity"]).f.mean()
    p = p.assign(w=[max(1 / np.log2(1 + deg[(a, b)]), 0.5 * conc[(a, b)] if deg[(a, b)] >= 3 else 0)
                    for a, b in zip(p.rel, p.entity)])
    strength = p.groupby(["application_id", "application_id_nb"]).agg(w=("w", "sum"), rels=("rel", lambda x: set(x)))
    G = nx.Graph()
    G.add_nodes_from(flagged)
    for (a, b), row in strength.iterrows():
        if row.w >= min_strength:
            G.add_edge(a, b, weight=row.w, rels=row.rels)
    rings = []
    for comp in nx.connected_components(G):
        comp = sorted(comp)
        if len(comp) < min_size or not (set(comp) & set(flagged)):
            continue
        sub = r.pairs[r.pairs.application_id.isin(comp) & r.pairs.application_id_nb.isin(comp)]
        shared = (sub.groupby(["rel", "entity"]).application_id.nunique().sort_values(ascending=False))
        rings.append({
            "applications": comp,
            "new_alerts": sorted(set(comp) & set(flagged)),
            "shared_entities": [{"rel": k[0], "entity": k[1], "applications": int(v)} for k, v in shared.head(8).items()],
            "risk": float(r.scores.combined.reindex(comp).mean()),
        })
    rings.sort(key=lambda x: -x["risk"])
    for i, ring in enumerate(rings, 1):
        ring["case_id"] = f"CASE-{i:04d}"
    return rings


def feature_reasons(r: Run, app_id: str, top: int = 3) -> list[str]:
    """Plain-language reasons: features that most raise this application's combined score
    when compared with the book median (simple counterfactual attribution)."""
    names = {
        "ltv": "Loan-to-value", "loan_to_income": "Loan-to-income", "income_vs_occupation": "Stated income vs. typical for occupation",
        "time_at_employer_months": "Time at employer", "credit_score": "Credit score", "credit_history_months": "Length of credit history",
        "down_payment_gifted": "Gifted down payment", "dp_deposit_days": "Down payment deposited shortly before closing",
        "appraisal_to_price": "Appraisal vs. price", "price_to_comparable": "Price vs. area comparables",
        "appraisal_to_comparable": "Appraisal vs. area comparables", "log_employer_size": "Employer size",
        "applicant_age": "Applicant age", "channel_broker": "Broker channel", "channel_online": "Online channel",
        "has_co_applicant": "Co-applicant", "doc_flag_count": "Document check findings",
        "doc_income_flag": "Income document flagged", "doc_appraisal_flag": "Appraisal flagged",
        "graph_score": "Connections to suspicious applications",
    }
    cols = r.feature_cols["combined"]
    X = r.apps[features.APP_FEATURES + DOC_COLS].assign(graph_score=r.scores.graph)[cols]
    row = X.loc[[app_id]]
    base_p = r.models["combined"].predict_proba(row)[:, 1][0]
    med = X.median()
    trials = pd.concat([row] * len(cols), ignore_index=True)
    for i, c in enumerate(cols):
        trials.loc[i, c] = med[c]
    drops = base_p - r.models["combined"].predict_proba(trials)[:, 1]
    order = np.argsort(-drops)[:top]
    out = []
    for i in order:
        if drops[i] <= 0.01:
            continue
        c = cols[i]
        v = row.iloc[0][c]
        val = f"{v:.2f}" if isinstance(v, float) and v < 10 else f"{v:,.0f}"
        out.append(f"{names.get(c, c)}: {val} (book median {med[c]:.2f})" if c != "graph_score"
                   else names[c])
    return out


def save_outputs(r: Run, out_dir: Path, budget: int, rings: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    r.scores.to_csv(out_dir / "scores.csv")
    (out_dir / "rings.json").write_text(json.dumps(rings, indent=2))
