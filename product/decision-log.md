# Decision log

Each entry records the options, the choice, why, and what would make us revisit it. All decisions were made in November 2026, before the public launch.

## D1. Problem space: mortgage and real estate fraud rings

- **Options:** card fraud in retail banking, insurance claims fraud, mortgage and real estate fraud rings.
- **Choice:** mortgage fraud rings.
- **Why:** rings are a graph problem by nature, so the Uber method fits. Canadian regulators have published typologies
  (FINTRAC) and model rules (OSFI E-23, effective May 2027). The product owner's real estate licence gives domain depth
  on how a deal moves from offer to appraisal to closing.
- **Revisit if:** a real lender partner offered data in another domain.

## D2. Graph store: Postgres with Apache AGE

- **Options:** a dedicated graph database, Postgres with the AGE extension, plain edge tables.
- **Choice:** Postgres with AGE for investigator graph queries, with plain edge tables and recursive SQL as a fallback.
- **Why:** one database to run and secure; graph queries where they help; the models train on exported edge tables, so
  the database is not on the scoring path.
- **Revisit if:** graph queries become the bottleneck at real volumes.

## D3. A lighter graph model instead of deep learning

- **Options:** a graph neural network, a typed-link propagation model on CPU.
- **Choice:** typed-link propagation learned by gradient-boosted trees, 11 link types.
- **Why:** the deep-learning library wasn't available in the build environment, and at 8,000 applications a CPU model
  trains in seconds and is easier for model risk to explain. It still met the precision pass mark.
- **Revisit if:** a larger book or the v2 link types show the simpler model has hit a ceiling.

## D4. Defer the memory model and GPU spend

- **Options:** build the MeMo-style memory model in v1, defer it with the gate ready.
- **Choice:** defer. Memory Gate ships with the memory model and hybrid marked deferred, not failed, with tests and pass
  marks already written. US$150 GPU cap when it runs.
- **Why:** the product question was whether to adopt the technique, and that needs the gate more than the model. The
  paper's own caveats (provenance, no deletion method, about 350 GPU-hours per corpus) suggested it would struggle
  with the hard rules anyway.
- **Revisit if:** a version appears that can cite sources and unlearn records.

## D5. Pass marks before training, and hidden rings planted by the product owner

- **Choice:** seven pass marks fixed in the PRD before any model was trained. The product owner plants hidden rings
  after the freeze, in a spec the builder never sees, scored once.
- **Why:** a builder who plants the rings and tunes the model can always win. The hidden round is the closest a solo
  project gets to an independent test.

## D6. Pair links for grouping only, not in the model

- **Options:** add appraiser-and-broker and lawyer-and-broker pairings to the model, use them only to group cases.
- **Choice:** grouping only.
- **Why:** in the model they lowered precision; in grouping they fixed one ring's case. The data decided.

## D7. Weight links by specificity in ring assembly

- **Problem:** busy brokers and lawyers chained unrelated files into one giant case, and the first "rings found"
  metric counted that as success.
- **Choice:** fix the metric first (a case must be mostly one ring), then weight each link by how specific the shared
  entity is. A down-payment account shared by four files counts far more than a broker with sixty.

## D8. Remove proxy features

- **Choice:** removed length of credit history (newcomer proxy) in round 1 and applicant age (a protected ground under
  the Ontario Human Rights Code, and a student proxy) in round 2. Tuning closed after two rounds.
- **Why:** the fairness check showed both drove flag-rate gaps. Age should not have been an input in the first place.

## D9. Report the missed pass marks instead of moving them

- **Choice:** publish the look-alike and student misses as misses, with proposed new bars for v2.
- **Why:** the look-alike bar was unreachable by arithmetic (a 100-alert budget with 33 frauds flags about 3.5% of
  honest applicants by design), and the student gap rests on 3 of 54 files. Changing the bar after seeing results
  would undo the point of setting it first.

## D10. Retrieval as the assistant default

- **Options:** RAG, long context. Both passed every hard rule.
- **Choice:** RAG by default; long context for report drafts.
- **Why:** long context answered 2 more questions of 30 correctly but used about 4 times the input tokens (13,835 vs.
  3,503 per question) and has limits on large rings. Retrieval also makes deletion immediate.
- **Revisit if:** token prices fall far enough that the accuracy gain outweighs cost at ring sizes we expect.

## D11. Public demo safeguards

- **Choice:** read-only by default, a passcode for decisions, assistant limits (15 per visitor, 300 per day in total),
  visitors counted by a hashed IP address, a nightly reset at 3 a.m. Toronto time that keeps live cases.
- **Why:** a public AI demo has a cost and abuse surface. These are product decisions, not just engineering.

## D12. Live desk with a four-week ring campaign

- **Choice:** a new synthetic application every 10 minutes, and one new ring per week for four weeks (straw buyers,
  employment mill, appraisal inflation, identity reuse) using entities the models have never seen. Cases form on
  their own once three flagged files link. The campaign stops after four weeks.
- **Why:** a static demo shows the past; a live desk shows the product working on new fraud, and gives returning
  visitors something new.
