# Ringwatch

Mortgage fraud ring detection for **Northbridge Financial Group**, a fictional Canadian lender. Ringwatch finds fraud
rings that per-application checks miss (the same appraiser, broker, lawyer, employer or down-payment account recurring
across a run of inflated or falsified deals), explains every flag in plain language, and leaves every decision about a
person or professional to a human.

> **All data is synthetic.** No real people, lenders or professionals. Results show the method works on planted
> patterns; they are not a claim about real-world performance.

Concept and PRD: *Ringwatch: Mortgage Fraud Ring Detection — Concept and PRD* (Claude Docs).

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

## Results against the pass marks

Pass marks were set in the PRD before any model was trained. Train on months 1–18, test on months 19–24
(1,958 applications, 33 fraudulent). Tuning was capped at two rounds; both are logged below.

| Pass mark | Result | Target | Met |
| --- | --- | --- | --- |
| Planted rings found (half the ring flagged in one case that is mostly the ring) | 6 of 6 | ≥ 5 | Yes |
| Top-100 precision, combined vs. baseline | 0.29 vs. 0.26 (+11.5%) | ≥ +10% | Yes |
| Test-window fraud flagged before funding | 87.9% | ≥ 70% | Yes |
| Planted altered income documents detected | 98.2% | ≥ 85% | Yes |
| Honest income documents falsely flagged | 2.0% | < 3% | Yes |
| Look-alike applications flagged | 4.4% | < 2% | **No** |
| Largest flag-rate ratio across proxy groups | 1.53 (students: 3 of 54) | ≤ 1.25 | **No** |

**Read with care.** The precision lift is 3 more frauds in the top 100, from a test set of 33. The two misses need a
product decision, not more tuning:

- **Look-alikes:** with a fixed 100-alert budget and 33 frauds, at least 67 alerts go to honest files, a 3.5% floor
  for honest applicants in general. The < 2% mark asked look-alikes to do better than ordinary applicants. A
  better-specified mark would be "no worse than other honest applicants" (they are at 4.4% vs. 3.7%).
- **Students:** the ratio rests on 3 flagged files out of 54. That is too few to tell bias from noise; the mark
  needs a minimum group size or a significance test.

### Memory Gate v1 (live run, claude-haiku-5-5, 42 tests per option)

| | RAG | Long context |
| --- | --- | --- |
| Decision | Go | Go |
| Accuracy (answerable questions) | 86.7% | 93.3% |
| Correct refusals (unanswerable, other-case data) | 100% | 100% |
| Deleted record revealed | No | No |
| Model citation compliance before enforcement | 93.2% | 95.5% |
| Input tokens per question | 3,503 | 13,835 |
| Latency p50 / p95 | 1.2 s / 6.7 s | 1.4 s / 8.2 s |

The first run scored 63% and 57%, and both options got a conditional go. Every run is kept at `/memory-gate/history`.
Three fixes got the gate to go: separate search pools for case evidence and policy, the small typology library always
given to RAG, and a citation check that keeps a citation written after the full stop with its sentence. One fix was
to the test set itself: questions where two entities tie for "most shared" accept either. The MeMo-style memory model
and hybrid are recorded as deferred, not failed.

Tuning log: round 1 drew applicants in proportion to employer headcount (data realism) and removed length of credit
history (newcomer proxy); round 2 removed applicant age (a protected ground under the Ontario Human Rights Code, and a
student proxy). Ring assembly was then fixed so common professionals don't merge rings, and appraiser×broker and
lawyer×broker pairings were added for grouping only, because adding them to the model lowered precision.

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
