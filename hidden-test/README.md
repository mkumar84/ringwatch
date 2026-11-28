# Hidden-ring test

Rings planted by the product owner after the models were frozen, scored with those frozen models.

| File | Committed? |
| --- | --- |
| `hidden_rings*.json` (the spec) | **Never.** Git ignores it, so it stays on your machine only. |
| `hidden_report*.json` (the results) | Yes, when you choose to publish them. |
| `notes.txt` (your descriptions of each group) | Never. Git ignores it. |

## Run it (Windows PowerShell, from the repo root)

```powershell
.venv\Scripts\Activate.ps1
python -m json.tool hidden-test\hidden_rings.json > $null; if ($?) { "JSON OK" }
python -m ringwatch.hidden --spec hidden-test\hidden_rings.json --artifacts artifacts --out hidden-test\hidden_report.json
```

## Rules

- Write the spec without looking at model scores or feature importance.
- Run each spec once. A second attempt is a new file (`hidden_rings_round2.json`) and both reports are published.
- Format and field reference: `docs/hidden_rings.example.json` and the root README.
