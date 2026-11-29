# Ringwatch PRD: mortgage fraud ring detection

Product owner: Mahesh Kumar. Version 1.1, exported from the working PRD on November 29, 2026.
Setting: fictional Northbridge Financial Group, a federally regulated Canadian lender, with fully synthetic Ontario
data.

## Summary

Ringwatch helps a mortgage lender catch fraud rings that per-application checks miss: the same appraiser, broker,
lawyer, employer or address recurring across a run of inflated or falsified deals. It combines three things. A
relational graph model scores every party by the company it keeps, following Uber's published collusion work. Document
checks flag reused or altered income and appraisal documents. An investigator assistant explains each ring with cited
evidence and drafts the case notes.

The assistant's knowledge design is chosen by a built-in evaluation gate (Memory Gate). Version 1 compares standard
retrieval (RAG) and long context against pass marks set before testing. A MeMo-style trained memory model and a hybrid
are the first enhancement after launch. Citation and deletion rules can fail an option outright, however accurate it
is.

Status: version 1 built and running in shadow mode, with a public read-only demo.

## Version 1 results

Detection met 5 of 7 pass marks, and both assistant designs passed Memory Gate.

| Pass mark | Result | Target | Met |
| --- | --- | --- | --- |
| Planted rings found | 6 of 6 (case purity 71% to 100%) | 5 of 6 | Yes |
| Top-100 precision, graph added vs. baseline | 0.29 vs. 0.26 (+11.5%) | +10% | Yes |
| Fraud flagged before funding | 87.9% | 70% | Yes |
| Altered income documents detected | 98.2% | 85% | Yes |
| Honest documents falsely flagged | 2.0% | Under 3% | Yes |
| Look-alike applications flagged | 4.4% | Under 2% | No |
| Flag-rate gap across proxy groups | 1.53x (students: 3 of 54) | 1.25x | No |
| Assistant accuracy, RAG / long context | 86.7% / 93.3% | 80% | Yes |
| Correct refusals; deleted or other-case data revealed | 100%; none | 90%; none | Yes |
| Live check response time | About 100 ms | Under 2 s | Yes |

### Decisions taken by the product owner

- **Look-alike pass mark.** With a 100-alert budget and 33 test frauds, at least 67 alerts go to honest files, so
  about 3.5% of honest applicants are flagged by design. The original bar was unreachable. Proposed revision:
  look-alikes flagged no more often than other honest applicants (currently 4.4% vs. 3.7%).
- **Fairness pass mark.** 3 of 54 students flagged is too few to tell bias from noise. Proposed revision: a minimum
  group size of 100, or a significance test.
- **Assistant design.** Both passed. Long context answered 2 more questions of 30 correctly but uses about 4 times
  the input tokens. Decision: retrieval by default, long context for report drafts.

Tuning log: round 1 drew applicants in proportion to employer headcount and removed length of credit history (a
newcomer proxy). Round 2 removed applicant age (a protected ground). Ring assembly was fixed so busy professionals
don't merge rings. Memory Gate took five runs to reach go; all are kept in the run history.

## Hidden-ring test (round 1)

Ringwatch caught nearly every hidden fraud application but grouped only 3 of 4 rings as one case, and it flagged honest
look-alikes more often than ordinary applicants. The product owner planted the groups on November 28, 2026, after the
models were frozen. The builder never saw the spec. Models were scored as frozen, with no retraining.

| Group | Type | Size | Flagged | Grouped in one case | Result |
| --- | --- | --- | --- | --- | --- |
| H1 | Ring | 15 | 15 (100%) | 15, purity 100% | Found |
| H2 | Ring | 8 | 8 (100%) | 8, purity 100% | Found |
| H3 | Ring | 6 | 4 (67%) | 4, purity 100% | Found |
| H4 | Ring | 9 | 9 (100%) | 3 | Not found as one ring |
| H5 | Look-alike | 20 | 1 (5.0%) | n/a | Slightly above honest rate (4.4%) |
| H6 | Look-alike | 5 | 3 (60%) | n/a | Well above honest rate (4.4%) |

What this shows:

- **Detection held up.** 36 of 38 hidden fraud applications were flagged (95%), including the subtler rings.
- **Grouping is the weak point.** All of H4's files were flagged, but the largest case held only 3 of the 9, because
  too little in the data links the rest together. An investigator would see fragments instead of one ring.
- **Shared gift accounts look like fraud.** An honest family group sharing a down-payment account was flagged 60% of
  the time. The model can't tell a parent's gift from a recycled down payment without the donor's relationship.

Proposed fixes for version 2 (not applied to version 1; any change needs a new freeze and a new hidden round):

- Add the gift letter's donor relationship, which policy POL-001 section 1 already requires, as a model input.
- Add account-to-account fund transfers as a link type, so rings that rotate several accounts join into one case.
- Until then, route shared-gift-account flags to a quick donor check rather than a full investigation.

## Problem and users

Underwriting reviews one application at a time, so a ring that spreads its fraud thinly across many files looks clean
in each one. A single inflated appraisal is within tolerance; the same appraiser inflating twelve related deals is a
pattern. Today that pattern surfaces late, usually after defaults or a tip, and investigators rebuild it by hand from
scattered systems.

| User | Job to be done | What they need from Ringwatch |
| --- | --- | --- |
| Mortgage fraud investigator (primary) | Decide whether a flagged cluster is a ring and build the case | Ring view, evidence with sources, drafted case notes, a clear next action |
| Underwriter | Approve, condition or decline an application | A short, explained risk flag at each stage, not a black-box score |
| Fraud and AML manager | Set thresholds, staff the queue, report to FINTRAC when required | Alert volumes, precision trends, report drafts with citations |
| Model risk reviewer | Approve the models for use and monitor them | Model inventory entry, test results against pass marks, drift reports |
| Broker channel manager | Act on brokers, appraisers and lawyers linked to rings | Party-level risk history and the evidence behind it |

Core insight to test: a party's risk depends heavily on who they transact with, so graph scores should raise precision
when added to the existing application model, as Uber found for collusion.

## Why now

Fraud is moving from outsiders to applicants and their facilitators, and the regulator's model rules arrive in May 2027.

- **Fraud is shifting to misrepresentation.** Equifax Canada reported first-party fraud up 31% from Q4 2024 to Q4
  2025, while mortgage application fraud fell 12.5%
  ([Equifax, April 2026](https://www.equifax.ca/about-equifax/newsroom/-/intlpress/first-party-fraud-rises-amidst-economic-pressures/)).
- **Rings run through documents and professionals.** FINTRAC's 2024 alert describes straw buyers giving brokers and
  banks altered T4 slips or pay stubs, and family-run networks of brokers, accountants, lawyers and notaries
  ([FINTRAC-2024-OA001](https://fintrac-canafe.canada.ca/intel/operation/tax-fiscale-eng)).
- **Underwriting expects it.** OSFI B-20 says verifying income helps detect and deter fraud and misrepresentation
  ([OSFI B-20](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/final-revised-guideline-b-20-residential-mortgage-underwriting-practices-procedures)).
- **AI models need governance by May 1, 2027.** OSFI's revised E-23 covers all models at federally regulated
  institutions, including AI and machine learning
  ([OSFI E-23 letter](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027-letter)).
- **The graph method has evidence.** In Uber's collusion study, adding two graph-based scores to the production model
  gave about 15% better precision with minimal extra false positives. It was batch only and not deployed
  ([Uber Engineering, 2021](https://www.uber.com/ca/en/blog/fraud-detection/)).
- **A new knowledge option exists, untested in this setting.** MeMo trains a separate memory model on a document
  collection instead of retrieving passages. The authors say it may obscure provenance
  ([arXiv 2605.15156](https://arxiv.org/abs/2605.15156)).

## Goals and non-goals

Goals:

1. Find planted rings that application-level checks miss, and prove the graph adds precision.
2. Cut investigator time per case with a ring view and cited case notes in one place.
3. Make every flag explainable to an underwriter in two or three plain reasons.
4. Choose the assistant's knowledge design with evidence, and record the decision.
5. Ship it the way a bank would: tested, monitored, rolled out in shadow mode and documented for model risk.

Non-goals:

- Automatically declining applications or reporting to FINTRAC. People decide; Ringwatch recommends and drafts.
- Real-time payment blocking. Mortgage fraud unfolds over weeks, so checks run at each underwriting stage.
- Identity document forensics, such as detecting fake driver's licences.
- Using any real personal data.
- Training a memory model in version 1. It needs rented GPUs and is the first enhancement after launch.

## Solution overview

Data flows through detection to a single case per ring. The graph model's scores feed the live application check, and
every action on a person or professional waits for a human. Investigator dismissals become labels for the next
retrain.

| Layer | What it does |
| --- | --- |
| Synthetic book | 8,001 applications over 24 months in the GTA and Hamilton, 6 planted rings, 45 solo misrepresentation cases, 4 innocent look-alike patterns. Labels sit in a separate answer key no model reads. |
| Application model | Gradient-boosted trees on application features plus document checks. The baseline the graph must beat. |
| Graph model | Scores each file by its links across 11 types. Its score feeds the application model as an input. Very common shared entities (more than 80 files) become counts, not links. |
| Document checks | Altered pay stubs, foreign letter templates, employers with more applicants than staff, appraisals more than 10% above comparables. |
| Ring assembly | Groups flagged files into one case per ring, weighting links by how specific the shared entity is. |
| Case workspace | Ring network view, cited assistant, role-based decisions with approvals, audit log, governance page. |
| Live desk | A new synthetic application every 10 minutes through four stages, and a new ring each week for four weeks. |

### Fraud typologies in the synthetic data

| Ring | Pattern | Signals that should give it away |
| --- | --- | --- |
| Straw-buyer network | Recruited buyers with thin files purchase for one hidden beneficiary | Shared down-payment source, same employer letter template, same broker and lawyer |
| Appraisal inflation | One appraiser values related properties well above comparables | Appraiser concentration with one broker, values far above area comparables |
| Property flip chain | Related parties resell a property quickly at rising prices | Repeat sales within months, linked buyers and sellers, same lawyer |
| Employment mill | A shell employer issues pay stubs and verification letters | Many applicants, one small employer, matching templates, one phone number |
| Down-payment loop | The same funds move through several buyers' accounts | Gifted funds from the same sources just before each closing |
| Identity reuse | Synthetic or borrowed identities across applications | Shared phone, email pattern, address or device across "different" people |

Innocent look-alikes, to measure false positives honestly: a busy legitimate appraiser and broker, families buying
near each other with real gifted down payments, a large hospital employer, and a new condo tower where many buyers
share a developer, lawyer and address.

### Detection by underwriting stage

| Stage | Trigger | What runs | Response target |
| --- | --- | --- | --- |
| Application received | New application or co-applicant | Rules, application model, graph lookup of every linked party | Under 2 s at p95 |
| Documents uploaded | Pay stub, letter, statement or appraisal | Template match, field consistency, cross-file reuse | Under 60 s per document |
| Appraisal received | Appraisal report filed | Value against comparables, appraiser and broker concentration | Under 60 s |
| Pre-closing | Five days before funding | Full re-score with the latest graph, down-payment trace | Nightly batch |

Graph scores are precomputed and stored per party, closing the real-time gap in Uber's study: the live check reads them
in milliseconds. Every flag shows its top reasons in plain words, such as "same employer letter template as 9 other
applications". Reasons come from the specific shared links and inputs, never from generated text alone.

### Investigator assistant and Memory Gate

Questions it must handle: cross-document ("which other applications used this employer letter template?"), typology
match, policy lookup, and drafting a ring summary with evidence.

| Option | How it works | Expected strength | Expected weakness |
| --- | --- | --- | --- |
| RAG | Search case files and policies, answer from the passages found | Citations; changes and deletions take effect at once | Misses links spread across many documents |
| Long context | Load the ring's files into one prompt | Simple, strong on small rings | Cost and limits on large rings |
| Memory model | A small model trained on the documents (MeMo-style), queried by the main model | Links facts across documents | No sources; retraining for changes; deletion unproven |
| Hybrid | Memory model proposes leads; RAG must source every claim before it is shown | Cross-document reach plus citations | More moving parts, slower |

Version 1 tests RAG and long context. Hard rules (an option that breaks one fails, whatever its accuracy):

1. Every factual claim links to a source document or record.
2. A deleted or corrected record stops being used within 24 hours.
3. When the evidence isn't there, the assistant says so instead of guessing.
4. No answer reveals data from a case the user isn't allowed to see.

## Human decisions and actions

Ringwatch never declines a mortgage or files a report on its own. See
[roles-and-decision-rights.md](roles-and-decision-rights.md) for the full matrix. Every score, flag, assistant answer,
note edit and decision is stored with the model version, inputs, user and time, so a reviewer can replay any decision
as it looked on the day.

Fairness: flag rates are compared across groups that could be proxies for protected characteristics, such as newcomer
status or neighbourhood. FINTRAC lists students and non-residents among typical straw buyers, so the product must show
it flags behaviour, not demographics.

## Success metrics and pass marks

Set before any model was trained and fixed for the release decision. Train on months 1 to 18, test on months 19 to 24.

| Area | Metric | Pass mark |
| --- | --- | --- |
| Detection | Planted rings found (at least half their members flagged) | 5 of 6 |
| Detection | Top-100 precision, graph added vs. baseline | At least 10% relative lift |
| Detection | Look-alike applications flagged | Under 2% (revision proposed) |
| Detection | Fraud caught before funding | At least 70% |
| Documents | Altered planted documents detected | At least 85%, under 3% false matches |
| Assistant | Claims with a valid source | 100% (hard rule) |
| Assistant | Correct answers on the investigator test set | At least 80% |
| Assistant | Correct refusals on unanswerable questions | At least 90% |
| Assistant | Deleted records revealed after 24 hours | 0 (hard rule) |
| Operations | Application check response time, p95 | Under 2 s |
| Operations | Investigator minutes per ring case (timed walkthrough) | 40% less than manual baseline |
| Fairness | Flag-rate gap across proxy groups, at matched behaviour | No unexplained gap above 1.25x (revision proposed) |

North star: confirmed fraud dollars stopped before funding, per investigator hour. In a synthetic setting it is
reported as planted-loss value caught.

## Production-grade requirements

"Production grade" means the build would pass a bank's engineering and model risk review if the data were real.

| Area | Requirement |
| --- | --- |
| Service | Versioned scoring API; if a model fails, fall back to rules and mark the result as degraded |
| Data | Schema contracts per source; late or missing data flagged, never silently filled |
| Models | Registry with version, training window, test results and approver |
| Rollout | Shadow mode first, then a limited queue, then full; each step needs its gate |
| Monitoring | Score and feature drift, alert volume, precision on resolved cases, latency, cost per assistant question |
| Testing | Automated tests in CI, including a regression suite of planted rings on every model change |
| Security | Role-based access by case; personal fields masked in logs; every case read logged |
| Privacy | Retention per data type; deletion tracked through every store, including any trained model |

## Risks and stop rules

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Synthetic data is too easy | Self-built rings may be trivially findable | Plant look-alikes; product owner plants hidden rings after the freeze; report separately |
| Graph adds nothing | The core insight fails | A valid result; publish it and keep the other layers |
| Flags track demographics | Unfair treatment of newcomers or students | Fairness check at every model change; remove proxy features |
| Memory model deferred | The comparison that inspired the idea is missing from v1 | Ship the gate with it marked deferred; add it under a US$150 GPU cap |
| Scope creep | A large build that never ships | Each phase ships something usable |

Stop rules:

- If the graph misses the 10% precision lift after two tuning rounds, stop graph work and report the finding.
- If no assistant option passes the hard rules, ship without the assistant and show the decision record.
- If the GPU cap is reached before the memory model trains, record it as no-go for cost.

## Sources

- [Fraud detection: using relational graph learning to detect collusion](https://www.uber.com/ca/en/blog/fraud-detection/), Uber Engineering, May 2021
- [MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156), arXiv 2605.15156, May 2026
- [First-party fraud rises amidst economic pressures](https://www.equifax.ca/about-equifax/newsroom/-/intlpress/first-party-fraud-rises-amidst-economic-pressures/), Equifax Canada, April 2026
- [Laundering the proceeds of tax evasion in real estate](https://fintrac-canafe.canada.ca/intel/operation/tax-fiscale-eng), FINTRAC-2024-OA001, August 2024
- [Mortgage sector training: suspicious transactions](https://fintrac-canafe.canada.ca/training-formation/mortgage-hypotheque/video2-eng), FINTRAC
- [Guideline E-23, Model Risk Management (2027) letter](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027-letter), OSFI
- [Final revised Guideline B-20](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/final-revised-guideline-b-20-residential-mortgage-underwriting-practices-procedures), OSFI
