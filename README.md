# Ringwatch: mortgage fraud ring detection

An AI product management case study. Ringwatch finds mortgage fraud rings that one-file-at-a-time underwriting misses,
explains every flag in plain language, and leaves every decision about a person or professional to a human. It also
contains an evaluation gate that decides whether a new LLM technique is ready for a regulated lender.

> All data is synthetic. Northbridge Financial Group is a fictional Canadian lender. This is a personal portfolio
> project and does not reflect any employer's systems or views.

**Live demo:** [ringwatch-loan.lovable.app](https://ringwatch-loan.lovable.app) (read-only; switch roles in the top right)

## Start here: the product folder

| | |
| --- | --- |
| [Product overview](product/README.md) | The product in one page, with results |
| [PRD](product/prd.md) | Problem, users, why now, solution, pass marks, risks and stop rules |
| [Frameworks](product/frameworks.md) | Frame-Prove-Earn, autonomy by consequence, decision gates with hard rules |
| [Decision log](product/decision-log.md) | Twelve product calls: options, choice, reasoning, what would reverse it |
| [Evaluation](product/evaluation.md) | Pass marks, the hidden-ring test and the Memory Gate runs, misses included |
| [Roles and decision rights](product/roles-and-decision-rights.md) | Five users and who may do what |
| [Governance](product/governance.md) | Model inventory, OSFI E-23 mapping, fairness, demo safeguards |
| [Roadmap](product/roadmap.md) | Now, next and later |

## The problem

A fraud ring spreads its fraud thinly across many files, so each application passes on its own. One appraisal 15% above
comparables is a judgment call; the same appraiser doing it on twenty files for one broker is a pattern. Today that
pattern usually surfaces after the defaults, when investigators rebuild it by hand.

## Results against pass marks set before training

| Pass mark | Result | Target | Met |
| --- | --- | --- | --- |
| Planted rings found, each as one case | 6 of 6 | 5 of 6 | Yes |
| Top-100 precision, graph added vs. baseline | 0.29 vs. 0.26 (+11.5%) | +10% | Yes |
| Fraud flagged before funding | 87.9% | 70% | Yes |
| Altered income documents detected | 98.2% | 85% | Yes |
| Honest documents falsely flagged | 2.0% | Under 3% | Yes |
| Look-alike applications flagged | 4.4% | Under 2% | No |
| Largest flag-rate ratio across proxy groups | 1.53x (students: 3 of 54) | 1.25x | No |

Both misses are published with proposed new bars rather than quietly moved. A hidden-ring test planted by the product
owner after the models were frozen flagged 36 of 38 fraud files and grouped 3 of 4 rings; both gaps it exposed are
version 2 requirements.

## How it works

Graph signals across 11 link types (shared brokers, appraisers, lawyers, employers, down-payment accounts, phones,
devices) feed an application risk model at four underwriting stages. Document checks catch altered pay stubs and
inflated appraisals. Flagged files are grouped into one case per ring. An investigator assistant answers questions with
a citation for every claim; Memory Gate chose retrieval (RAG) over long context as its default.

Engineering details, API and how to run it: [docs/engineering.md](docs/engineering.md).

## Built with

Python, scikit-learn, FastAPI, Postgres with Apache AGE, Claude (Anthropic API), Railway, Lovable.
