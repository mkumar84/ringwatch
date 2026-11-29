# Ringwatch product folder

This folder is the product manager's view of Ringwatch: why it exists, who it serves, what was decided and why, how
success was judged, and what comes next. The code is the evidence; this folder is the reasoning.

> All data is synthetic. Northbridge Financial Group is a fictional federally regulated Canadian lender. This is a
> personal portfolio project and does not reflect any employer's systems or views.

## The product in one paragraph

Mortgage fraud rings spread their fraud thinly across many files, so each application passes underwriting on its own.
Ringwatch looks across files instead. It scores every application with a graph of who shares what (brokers,
appraisers, lawyers, employers, down-payment accounts, phones, devices), groups flagged files into one case per ring,
explains every flag in plain words, and leaves every decision about a person or a professional to a human. An
investigator assistant answers questions about a case with a citation for every claim, and a built-in evaluation gate
decides which knowledge design the assistant may use.

## Results at a glance (as of November 29, 2026)

| Measure | Result |
| --- | --- |
| Pass marks set before training | 7, of which 5 met and 2 missed (both published with proposed fixes) |
| Planted rings found | 6 of 6, each grouped into one case |
| Precision in the top 100 alerts | 0.26 to 0.29 when the graph score is added (11.5% lift, small sample) |
| Fraud flagged before funding | 87.9% |
| Hidden rings planted by the product owner after the models were frozen | 36 of 38 fraud files flagged, 3 of 4 rings grouped |
| Investigator assistant | Retrieval (RAG) and long context both passed every hard rule; retrieval chosen as default |

## Read in this order

| File | Answers |
| --- | --- |
| [prd.md](prd.md) | What problem, for whom, why now, what we built, how we judge it |
| [frameworks.md](frameworks.md) | The three AI product frameworks behind the decisions |
| [decision-log.md](decision-log.md) | Each major call: options, choice, reasoning, what would reverse it |
| [evaluation.md](evaluation.md) | Pass marks, the hidden-ring test and the Memory Gate runs, misses included |
| [roles-and-decision-rights.md](roles-and-decision-rights.md) | The five people Ringwatch serves and who may do what |
| [governance.md](governance.md) | Model inventory, OSFI E-23 mapping, fairness work, demo safeguards |
| [roadmap.md](roadmap.md) | Now, next and later |
| [launch/](launch/README.md) | The LinkedIn article and post, with screenshots |

## Try it

- Live demo (read-only): [ringwatch-loan.lovable.app](https://ringwatch-loan.lovable.app). Switch roles in the top
  right to see each person's work queue.
- Engineering details, API and how to run it: [docs/engineering.md](../docs/engineering.md).

Product owner: Mahesh Kumar. The working copies of these documents live in Claude Docs; each file here notes the date
it was exported.
