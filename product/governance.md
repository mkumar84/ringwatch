# Governance

Ringwatch contains four models that would each go on Northbridge's model inventory. This page shows what the product
provides for model risk, fairness and privacy. It is a design aid, not legal advice.

## Model inventory

| Model | Type | Risk rating | Training window | Notes |
| --- | --- | --- | --- | --- |
| Application model | Gradient-boosted trees | High | Months 1 to 18 | Excludes applicant age and length of credit history; newcomer and student status used only for fairness testing |
| Graph model | Typed-link propagation with gradient-boosted trees | High | Months 1 to 18 | 11 link types; entities shared by more than 80 files become counts, not links |
| Document checks | Rules | Medium | n/a | 6 checks |
| Investigator assistant | LLM with retrieval and citation enforcement | Medium | n/a | Design chosen by Memory Gate; answers without valid citations are withheld |

Rollout stage: shadow mode (scores logged, no customer impact). Drift is measured with the population stability
index; above 0.25 triggers a model review.

## Mapping to Canadian expectations

| Expectation | Source | What Ringwatch provides |
| --- | --- | --- |
| Identify, rate and govern every model across its lifecycle, including AI and machine learning | OSFI E-23, effective May 1, 2027 | Inventory entries, risk ratings, test results against pass marks, drift monitoring, versioned decisions |
| Verify income and manage fraud and misrepresentation risk in underwriting | OSFI B-20 | Document checks at upload, suggested conditions, pre-closing re-score |
| Report where there are reasonable grounds to suspect money laundering | FINTRAC | Cited report drafts for an AML officer to review and file |
| Use known indicators such as straw buyers and altered income documents | FINTRAC-2024-OA001 | Typologies built into the planted rings, rules and assistant knowledge base |
| Protect personal information; honour retention and deletion | Federal privacy law (confirm with counsel) | Access by case, masked logs, deletion tracked through every store, Memory Gate hard rule 2 |

## Fairness

- Flag rates are compared across groups that could stand in for protected characteristics (newcomers, students,
  neighbourhood) at matched behaviour.
- Two proxy features were removed: length of credit history (newcomer proxy) and applicant age (a protected ground
  under the Ontario Human Rights Code).
- The student flag-rate gap (1.53x) missed its bar but rests on 3 of 54 files; the proposed bar adds a minimum group
  size. See [evaluation.md](evaluation.md).

## Why the assistant's design is a model risk question

A trained memory model holds case information in its weights. That makes it a model holding personal data, which
raises the bar for deletion, access and change control. This is why Memory Gate treats citation and deletion as hard
rules, and why the memory model must pass them before it is used.

## Public demo safeguards

- Read-only by default; decisions and corrections need a passcode held by the product owner.
- Assistant limits: 15 questions per visitor per day and 300 in total. Visitors are counted by a hash of their IP
  address; raw addresses are never stored.
- Nightly reset at 3 a.m. Toronto time clears visitor actions. Live cases and Memory Gate history are kept.
- No real personal data anywhere. The hidden-ring spec is kept outside the repository.
