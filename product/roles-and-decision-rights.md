# Roles and decision rights

Ringwatch is designed for five people. Each gets a different landing page and work queue in the app, and the API
enforces what each may do. In a real deployment, roles come from single sign-on; the demo lets visitors switch roles.

## Who it serves

| Role | Decides | Lands on | Sees first |
| --- | --- | --- | --- |
| Fraud investigator | Whether a cluster is a ring, and what to do next | Case queue | New and live cases, ranked by risk, with reasons |
| Underwriter | Approve, add conditions or request a decline | Their applications | Flags at each underwriting stage, suggested conditions |
| Fraud manager | Approve declines and restrictions; set thresholds | Approvals inbox | Requests waiting for sign-off, alert volumes |
| AML officer | Whether to file a suspicious transaction report | Report drafts | Cited narrative drafts to review |
| Model risk reviewer | Whether the models may be used | Governance | Model inventory, pass marks, drift, Memory Gate runs |

## Decision rights matrix

S = system does it, P = proposes or requests, A = approves, D = decides alone, R = reads.

| Action | System | Investigator | Underwriter | Fraud manager | AML officer | Model risk |
| --- | --- | --- | --- | --- | --- | --- |
| Score, flag, group into a case | S | R | R | R | R | R |
| Ask the assistant about a case | | D | D | D | D | |
| Add a condition | P | | D | | | |
| Hold funding | | D | | | | |
| Decline for suspected fraud | | P | P | A | | |
| Restrict a broker, appraiser or lawyer | | P | | A (with legal) | | |
| Draft a suspicious transaction report | S (draft only) | R | | R | R | |
| File a suspicious transaction report | | | | | D | |
| Correct or delete a record | | D | | D | | |
| Approve models for use | | | | | | D |

Rules enforced in code:

- A requester can't approve their own decline.
- Every decision needs a reason code and records the model version, so it can be replayed as it looked on the day.
- The assistant has no path to submit anything.
- Dismissals with a reason become labels for the next retrain.
