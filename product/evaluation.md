# Evaluation

How Ringwatch was judged, what passed, what missed and what changed as a result. All data is synthetic. Raw outputs are
in [reports/](../reports).

## Method

- Pass marks written into the PRD before any model was trained, then held fixed.
- Time split: train on months 1 to 18, test on months 19 to 24 (1,958 applications, 33 fraudulent).
- Tuning capped at two rounds, both logged.
- A separate hidden-ring round, planted by the product owner after the models were frozen.
- Memory Gate: the same 42 tests per assistant design, with four hard rules that fail an option outright.

## Detection pass marks

| Pass mark | Result | Target | Met |
| --- | --- | --- | --- |
| Planted rings found, each grouped into one case made up mostly of that ring | 6 of 6 | 5 of 6 | Yes |
| Top-100 precision, graph added vs. baseline | 0.29 vs. 0.26 (+11.5%) | +10% | Yes |
| Test-window fraud flagged before funding | 87.9% | 70% | Yes |
| Altered income documents detected | 98.2% | 85% | Yes |
| Honest documents falsely flagged | 2.0% | Under 3% | Yes |
| Look-alike applications flagged | 4.4% | Under 2% | No |
| Largest flag-rate ratio across proxy groups | 1.53x (students: 3 of 54) | 1.25x | No |

Read with care: the precision lift is 3 more frauds in the top 100, from 33. Treat it as a small sample.

### The two misses

- **Look-alikes.** At least 67 of 100 alerts must land on honest files, so about 3.5% of honest applicants are flagged
  by design. The bar asked look-alikes to beat ordinary applicants. Proposed bar: no worse than other honest applicants
  (4.4% vs. 3.7% today).
- **Students.** 3 flagged files out of 54 can't separate bias from noise. Proposed bar: minimum group size of 100, or
  a significance test.

## Hidden-ring test, round 1 (November 28)

Planted by the product owner after the freeze; the spec stays outside the repository. Scored once.

- 36 of 38 hidden fraud files flagged (95%).
- 3 of 4 rings grouped into one case. The fourth rotated several down-payment accounts: every file was flagged, but the
  largest case held 3 of 9.
- An honest family group sharing a gift account was flagged 3 times out of 5, because the model has no donor
  relationship input.

Both gaps are version 2 requirements. Per-group results are in [prd.md](prd.md#hidden-ring-test-round-1).

## Memory Gate: choosing the assistant's knowledge design

Four hard rules: every claim cites a source; deleted or corrected records stop being used within 24 hours; the assistant
says so when evidence is missing; no answer reveals another case's data.

### Run history

| Run | RAG accuracy | Long context accuracy |
| --- | --- | --- |
| 1 | 63.3% | 56.7% |
| 2 | 66.7% | 43.3% |
| 3 | 53.3% | 60.0% |
| 4 | 53.3% | 66.7% |
| 5 (gate 1.4) | 86.7% | 93.3% |

The first run gave both options a conditional go. Most failures came from the citation checker withholding correct
answers. The fixes across gate versions 1.1 to 1.4:

- Grouped citations, and a citation written after the full stop, are kept with their sentence.
- Separate search pools for case evidence and for policy.
- The small typology library is always given to retrieval.
- Long context returning empty answers was fixed.
- One fix was to the test set itself: questions where two entities tie for "most shared" accept either.

Lesson for the PM: most of the gains came from fixing the evaluation, not the assistant. The citation checker is
part of the product, and it was the first thing to get wrong.

### Final run (gate 1.4, claude-haiku-5-5)

| | RAG | Long context |
| --- | --- | --- |
| Decision | Go | Go |
| Accuracy on answerable questions | 86.7% | 93.3% |
| Correct refusals | 100% | 100% |
| Deleted record revealed | No | No |
| Input tokens per question | 3,503 | 13,835 |
| Latency p50 / p95 | 1.2 s / 6.7 s | 1.4 s / 8.2 s |

Decision: retrieval by default, long context for report drafts (see [decision-log.md](decision-log.md#d10-retrieval-as-the-assistant-default)).
The memory model and hybrid are recorded as deferred, not failed.

## Live desk check

In a simulated four weeks of the ring campaign, 30 of 34 new ring files were flagged and all 30 joined a live case. No
honest file did.
