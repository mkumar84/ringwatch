# Three AI product frameworks behind Ringwatch

The models were the smaller part of this project. Most of the work was deciding what to build, what to leave out and
what would count as success. Three frameworks shaped those calls. Each section says what the framework is and where it
changed a decision.

## 1. The Frame-Prove-Earn loop

My loop for any AI product, in four steps:

1. **Frame** the problem before picking a tool.
2. **Design autonomy around risk**, not ambition.
3. **Set the quality bar before building**, and keep testing after.
4. **Earn the right to scale** from evidence instead of pitching a platform up front.

Where it changed Ringwatch:

| Step | Decision it drove |
| --- | --- |
| Frame | The trigger was a viral "RAG is dead" post. Instead of building a memory model demo, I framed a product question: would a regulated lender let this technique near a fraud investigation tool, and how would it decide? That turned a technology demo into a fraud product with an evaluation gate inside it. |
| Design autonomy | The model never declines anyone. That was settled before any code (see framework 2). |
| Set the bar | Seven pass marks and four hard rules were written into the PRD before training, then held fixed. Two were missed and published. |
| Earn scale | The memory model and GPU spend were deferred. Version 1 ships in shadow mode, and the memory model must pass the same gate before it earns a place. |

## 2. Autonomy by consequence

The more an action affects a person, and the harder it is to undo, the more human sign-off it needs. The system's
autonomy is set per action, not per product.

| Consequence | Action | Who |
| --- | --- | --- |
| None to the customer, fully logged | Score, flag, group files into a case | System |
| Low, easy to reverse | Add a condition such as an employment verification call | System suggests, underwriter accepts |
| Medium, delays a deal | Hold funding | Investigator, with a reason code |
| High, affects a person | Decline for suspected fraud | Investigator or underwriter requests; fraud manager approves; no self-approval |
| High, affects a professional's livelihood | Restrict a broker, appraiser or lawyer | Fraud manager and legal |
| Regulatory | File a suspicious transaction report with FINTRAC | AML officer only; Ringwatch drafts, never files |

Where it changed Ringwatch: the app enforces these rights in code, not just in the interface. The demo is read-only by
default, decisions need a passcode, and the approval endpoint rejects a requester approving their own decline. The
same thinking set the assistant's limits: it drafts report narratives but has no path to submit them.

## 3. Decision gates with hard rules and stop rules

In a regulated setting, averages hide the failures that matter. Each gate has:

- **Pass marks**: the bar an option must clear, set before results exist.
- **Hard rules**: conditions that fail an option outright, whatever its average score.
- **Stop rules**: conditions that end a line of work before it drifts.

Where it changed Ringwatch:

| Gate | Hard or stop rule | Effect |
| --- | --- | --- |
| Memory Gate (assistant design) | Every claim cites a source; deleted records gone within 24 hours; says so when evidence is missing; no cross-case data | Answers that cite nothing are withheld, so accuracy is measured after enforcement. A memory-only design is expected to fail the citation rule, but the test decides. |
| Graph model | Stop if precision lift is under 10% after two tuning rounds | Capped tuning effort; the lift landed at 11.5% inside the cap |
| Memory model enhancement | US$150 GPU cap with a review at US$75 | Spend has a ceiling before it starts |
| Release | Hidden rings scored once with frozen models | Prevents tuning to the test |

A success measure is part of the gate too. I chose precision in the top 100 alerts over six months because a fraud
team can only review so many alerts, so the useful question is how many of those reviews find real fraud.

## Five questions for the next "X is dead" technique

1. Where does an answer come from? If you can't trace it to a source, you can't defend it to a regulator or a customer.
2. How do you delete or correct what it learned?
3. What does an update cost, and how often does your content change?
4. What would it have to fail? Write the pass marks and hard rules before you see results.
5. Who decides, and where is that written down? Keep a decision record that model risk signs, including what you deferred and why.
