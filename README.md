# Lease Lab

Ask questions about a lease and get answers that cite the exact clause, with every quote checked against the document. Around it, a regression lab that measures how well the system works, and fails the build when it gets worse.

## Why

Leases are long, and the clauses that cost people money (auto-renewal, early termination fees, notice periods) are easy to miss. An AI model can explain them, but only if you can trust the answer. Most demos stop at "it answers." This project measures how often it answers correctly, cites the right clause, and admits when the lease doesn't say, and it catches regressions when anything changes.

## How an answer is made

1. **Read** the PDF, keeping page numbers.
2. **Split** it into clauses using the lease's own structure: numbered sections, "Section 12" or ALL CAPS headings, and common unnumbered ones like "Signatures."
3. **Retrieve** the most relevant clauses with BM25, locally and for free.
4. **Redact** emails, phone numbers, account numbers and listed names before anything is sent to a model.
5. **Answer** only from those clauses, quoting the exact words relied on, or reply "not stated."
6. **Verify** every quote against the cited clause in code. A failed check gets one retry. If it fails again, the user sees "couldn't verify" rather than a confident wrong answer.

## The regression lab

**Test sets.** `data/public/sample-lease.qa.jsonl` has 40 questions about a synthetic lease: 30 the lease answers and 10 it doesn't. Each answerable question names the section that answers it and the facts a correct answer must contain. Private sets built from real leases use the same format and stay out of git.

**Scores.** Each question gets one label: `pass`, or the first thing that went wrong.

| Label | Meaning |
| --- | --- |
| retrieval miss | The right section was never retrieved |
| over-refusal | Said "not stated" for something the lease answers |
| unverified | Quotes failed verification twice |
| missing fact | Answered, but a required fact is missing |
| wrong citation | Correct answer, but cited the wrong section |
| hallucination | Answered a question the lease doesn't answer |

From those labels: retrieval recall, answer accuracy, citation accuracy, correct refusals, hallucination rate and unverified rate, each with a 95% confidence interval (Wilson), plus tokens, cost and latency.

**Comparing runs.** `compare` lists exactly which questions started or stopped passing, and fails if a key score drops by more than 5 points or more questions newly fail than newly pass.

**Free, repeatable CI.** Model replies are cached on disk by prompt. CI replays the committed replies in cache-only mode, so every push re-checks answer quality without an API key, and any prompt change shows up as a cache miss instead of silently passing. Retrieval is re-scored from scratch on every push.

**A judge you can trust.** For answers that fact matching can't score, an optional AI judge is first compared with human labels (agreement and Cohen's kappa) before its verdicts count.

## Results so far: retrieval (30 answerable questions)

| Setup | Retrieval recall (95% interval) |
| --- | --- |
| 1 clause retrieved, small chunks, no synonyms | 87% (70–95%) |
| 4 clauses retrieved, no synonyms | 93% (79–98%) |
| 4 clauses retrieved, lease-specific synonyms (baseline) | 97% (83–99%) |

- Lease-specific synonyms ("dog" → "pets", "break the lease" → "early termination") gave the largest gain.
- The one remaining miss, "How do I send an official notice to the landlord?", retrieves *Entry by Landlord* instead of *Notices*: "notice" appears in several sections. Boosting section headings didn't fix it at 4 clauses.
- **The confidence intervals overlap.** With 30 questions, 93% and 97% are not reliably different. That is the main reason for adding questions from real leases: more questions make real differences measurable.
- For 5 of the 10 unanswerable questions, retrieval finds nothing relevant, so the app refuses without calling the model at all.

Answer-quality results (accuracy, citations, refusals, hallucinations and cost) come from model runs; see [EXPERIMENTS.md](EXPERIMENTS.md).

## Try it

```
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests   # 25 tests

python -m leaselab clauses data/public/sample-lease.pdf
python -m leaselab sweep --set data/public/sample-lease.qa.jsonl --docs data/public

ollama pull qwen2.5:7b                 # free local model (https://ollama.com)
python -m leaselab ask data/public/sample-lease.pdf "Can I sublet my apartment?" --model ollama:qwen2.5:7b
```

## Privacy

Real leases go in `data/private/`, which git ignores entirely: the leases, their question sets, cached replies and results. Names to redact go in `data/private/redact-names.txt`. Only totals from private runs are ever reported.

`data/public/sample-lease.pdf` is a synthetic lease with fictional parties, written for this project (`scripts/make_sample_lease.py`). Nothing here is legal advice.

## Design decisions

- **Verification in code, not in the prompt.** The prompt asks for exact quotes, but only a string check proves them. The model can be wrong; the app can't show an unverified quote.
- **Deterministic scoring first.** Required facts and expected sections score most answers without a second model. An AI judge is a calibrated add-on, not the foundation.
- **Labels over a single score.** "Answer accuracy fell 7%" is a symptom; "three retrieval misses on early-termination questions" is a diagnosis.
- **Plain Python.** One runtime dependency (`pypdf`); retrieval, statistics and the model clients are a few hundred readable lines.
- **Local or cloud models.** Any run can use a local model through Ollama (free, and leases never leave the machine) or a cloud model, so the lab can compare them on the same questions.

## Limitations

- Text PDFs only. Scanned leases would need OCR first.
- Retrieval is keyword-based (BM25 with a small synonym list). Embeddings are a natural next experiment, measured with the same sets.
- Name redaction relies on the names you list; patterns can't find names reliably.

## License

MIT
