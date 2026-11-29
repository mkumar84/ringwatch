# Ringwatch engineering notes

For the product view, start at [product/README.md](../product/README.md).

## What it does

| Layer | What it does |
| --- | --- |
| Synthetic book | 8,001 applications over 24 months in the GTA and Hamilton, 6 planted rings, 45 solo misrepresentation cases, 4 innocent look-alike patterns. Labels live in a separate answer key no model or prompt reads. |
| Application model | Gradient-boosted trees on application features plus document checks. The baseline the graph must beat. |
| Graph model | Typed-relation propagation over 11 link types (one and two hops), learned by gradient-boosted trees. Its score feeds the application model as a feature, following [Uber's collusion work](https://www.uber.com/ca/en/blog/fraud-detection/). Super nodes (more than 80 files) become counts, not links. |
| Document checks | Altered pay stubs, foreign letter templates, employers with more applicants than staff, appraisals more than 10% above comparables. |
| Ring assembly | Groups flagged files into one case per ring. Links are weighted by how specific the shared entity is, so a busy broker doesn't chain unrelated files together. |
| Live stage checks | `POST /score` at application, documents, appraisal and pre-closing. Uses stored party scores, so it runs in about 100 ms. |
| Investigator assistant | Answers questions about one case with a citation for every claim. Answers that cite nothing, or cite sources it wasn't given, are withheld. |
| Memory Gate v1 | Compares RAG and long context on a fixed test set with four hard rules. The MeMo-style memory model and hybrid are deferred to v2. |
| Case workflow | Roles, approvals (a requester can't approve their own decline), reason codes, full audit log, dismissals exported as labels. |
| Governance | Model inventory, pass marks, fairness, drift (PSI), tuning log. Mapped to OSFI E-23. |

## Run it

```bash
pip install -r requirements-dev.txt
python -m ringwatch.build --out artifacts     # data, models, rings, evaluation (~80 s on a laptop CPU)
pytest -q
uvicorn ringwatch.service.api:app --reload   # http://localhost:8000/docs
```

Environment: `DATABASE_URL` (Postgres; SQLite by default), `ANTHROPIC_API_KEY` (assistant and Memory Gate),
`RINGWATCH_MODEL` (default `claude-haiku-5-5`), `ADMIN_TOKEN` (admin actions).
On Postgres, Ringwatch tries the Apache AGE extension for graph queries and falls back to recursive SQL.

## Hidden-ring test

The product owner plants rings the builder never sees, after the models are frozen:

```bash
mkdir -p ~/ringwatch-hidden
cp docs/hidden_rings.example.json ~/ringwatch-hidden/hidden_rings.json   # then replace the example groups
python -m ringwatch.hidden --spec ~/ringwatch-hidden/hidden_rings.json --artifacts artifacts \
    --out ~/ringwatch-hidden/hidden_report.json
```

The tool rebuilds the same book, adds the hidden groups in months 19-24 and scores them with the frozen models
(no retraining). Only the report is shared. Spec files are ignored by git.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/summary`, `/cases`, `/cases/{id}` | Case queue, ring view with network |
| GET | `/applications/{id}` | Scores, reasons, documents, neighbours |
| POST | `/score` | Live stage check |
| POST | `/cases/{id}/decisions`, `/decisions/{id}/approve` | Decisions with role checks and approvals |
| POST | `/cases/{id}/ask`, `/cases/{id}/str-draft` | Cited answers and report drafts |
| POST | `/records/{id}/correction` | Delete or correct a record, effective immediately |
| GET | `/memory-gate`, `/governance`, `/audit`, `/feedback/labels` | Gate results, model governance, audit trail |

Demo authentication uses `X-Role` and `X-User` headers; a real deployment takes both from single sign-on.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/me` | The caller's role, landing page, permissions (with the reason when an action isn't allowed) and assistant questions left |
| GET | `/inbox` | The work waiting for the caller's role |
| GET | `/intake`, `/intake/{id}`, `/intake-stats` | Live files arriving every few minutes, with stage-by-stage scores |

### Public demo protection

- **Read-only by default.** Decisions, approvals and record corrections need the `X-Demo-Passcode` header (`DEMO_PASSCODE`).
- **Assistant limits.** 15 questions per visitor per day, 300 in total (`ASK_LIMIT_PER_VISITOR`, `ASK_LIMIT_TOTAL`). Visitors are counted by a hash of their IP address; raw addresses are never stored.
- **Nightly reset** at 3 a.m. Toronto time clears visitors' actions: decisions, corrections, case statuses and the audit log. Live files, the cases that formed from them and Memory Gate history are kept.
- **Live intake.** A new synthetic application arrives every `INTAKE_SECONDS` (600) and moves through the four underwriting stages. About 1 in 7 reuses an existing ring's links; the models never know which.
- **Weekly rings (4 weeks, then stop).** Each week a new ring starts submitting files with entities never seen before: straw buyers (week 1, over 24 hours), an employment mill, appraisal inflation and identity reuse (over 72 hours each). Live files link to each other as they arrive, and when 3 or more flagged files share a specific link a new case forms (`CASE-L01`, ...). In a simulated 4 weeks, 30 of 34 ring files were flagged and all 30 joined a live case; no honest file did.

## Not in v1

MeMo-style memory model and hybrid assistant (first enhancement, US$150 GPU cap); identity document forensics; real-time
payment blocking; automatic declines or filings. Hidden rings planted by the product owner after the models were
frozen are scored separately.
