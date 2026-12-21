# Running the experiments

Every command runs from the project folder with the virtual environment active.

**Free option: a local model with Ollama.** Install Ollama from https://ollama.com, then `ollama pull qwen2.5:7b`. Use `configs/local-qwen.json` (or `local-llama.json`) in any command below. It costs nothing, and nothing leaves your laptop, which is ideal for private leases. Expect a few seconds per question.

**Cloud option:** set `$env:ANTHROPIC_API_KEY="..."` in PowerShell and use `configs/baseline.json`. A full run of the 40 public questions costs a few cents.

## 1. Baseline on the public set

```
python -m leaselab eval --set data/public/sample-lease.qa.jsonl --docs data/public --config configs/baseline.json --cache cache/public --out baselines/public-full.json
```

Commit `baselines/public-full.json` and the `cache/public/` folder. CI then replays those exact replies on every push, for free, and fails if answer quality drops.

## 2. Experiments

Run each config against the same set, then compare it with the baseline:

```
python -m leaselab eval --set data/public/sample-lease.qa.jsonl --docs data/public --config configs/minimal-prompt.json --cache cache/public --out runs/minimal-prompt.json
python -m leaselab compare baselines/public-full.json runs/minimal-prompt.json
```

Do the same with `configs/no-synonyms.json` and `configs/small-chunks.json`. Retrieval-only experiments are free:

```
python -m leaselab sweep --set data/public/sample-lease.qa.jsonl --docs data/public
```

## 3. Your private leases

1. Put the PDFs in `data/private/` (git ignores the folder).
2. List names to redact, one per line, in `data/private/redact-names.txt`: yourself, roommates, landlords, property managers.
3. Check each lease splits well: `python -m leaselab clauses data/private/lease1.pdf`
4. Write `data/private/questions.jsonl` using `docs/question-set-template.jsonl`. Aim for 25–35 questions per lease, about a quarter of them unanswerable by that lease.
5. Run it, keeping everything inside the private folder:

```
python -m leaselab eval --set data/private/questions.jsonl --docs data/private --config configs/baseline.json --cache data/private/cache --out data/private/runs/baseline.json
```

Report only the totals from private runs, never the questions or answers.

## 4. Calibrating the AI judge (optional)

Fact matching scores most answers. To check an AI judge for the rest, label 30–50 answers yourself in a file of
`{"id": "s01", "correct": true}` lines, then compare the judge's verdicts with yours using `leaselab.judge.calibrate`.
Trust the judge only if its agreement with you (Cohen's kappa) is about 0.8 or higher.
