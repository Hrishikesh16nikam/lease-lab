"""Command line.

Ask questions:
    python -m leaselab clauses LEASE.pdf                show how a lease was split
    python -m leaselab ask LEASE.pdf "question"         answer with verified citations

Regression lab:
    python -m leaselab eval --set SET.jsonl --docs DIR --out runs/NAME.json [--retrieval-only] [--cache-only]
    python -m leaselab report runs/NAME.json            readable summary of one run
    python -m leaselab compare BASE.json NEW.json       exits 1 if NEW regressed
    python -m leaselab sweep --set SET.jsonl --docs DIR retrieval experiments (free, no API key)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="leaselab")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clauses")
    c.add_argument("pdf")
    a = sub.add_parser("ask")
    a.add_argument("pdf")
    a.add_argument("question")
    a.add_argument("--model", default="claude-haiku-5-5", help='e.g. "ollama:qwen2.5:7b" to run locally for free')
    a.add_argument("--names", default="data/private/redact-names.txt", help="names to redact, one per line")

    e = sub.add_parser("eval")
    e.add_argument("--set", required=True)
    e.add_argument("--docs", required=True, help="folder holding the PDFs the set refers to")
    e.add_argument("--config", help="JSON config file (see configs/)")
    e.add_argument("--name", help="override the run name")
    e.add_argument("--out", required=True)
    e.add_argument("--retrieval-only", action="store_true", help="score retrieval only: free, no API key")
    e.add_argument("--cache", default=None, help="folder for saved model replies (default: next to --out)")
    e.add_argument("--cache-only", action="store_true", help="never call the model; fail on any uncached prompt (for CI)")
    e.add_argument("--names", default="data/private/redact-names.txt")

    r = sub.add_parser("report")
    r.add_argument("run")
    cp = sub.add_parser("compare")
    cp.add_argument("base")
    cp.add_argument("new")
    cp.add_argument("--tolerance", type=float, default=0.05)
    cp.add_argument("--max-new-failures", type=int, default=1)
    sw = sub.add_parser("sweep")
    sw.add_argument("--set", required=True)
    sw.add_argument("--docs", required=True)

    args = p.parse_args(argv)

    if args.cmd in ("clauses", "ask"):
        from .extract import read_pdf
        from .segment import segment
        clauses = segment(read_pdf(args.pdf))
        if args.cmd == "clauses":
            for cl in clauses:
                print(f"{cl.id:>4}  p{cl.page_start}  {cl.heading[:50]:<50}  {len(cl.text):>5} chars")
            return 0
        from .answer import ask
        from .llm import make_model
        from .redact import load_names
        res = ask(args.question, clauses, make_model(args.model), names=load_names(args.names))
        print(f"\n{res.answer}\n")
        for ci in res.citations:
            print(f'  [{ci.clause}, page {ci.page}] "{ci.quote}"')
        if res.status == "unverified":
            print("  (citations failed verification:", "; ".join(res.problems), ")", file=sys.stderr)
        return 0

    from .evals import Config, compare, compare_report, report, run
    if args.cmd == "eval":
        cfg = Config.load(args.config) if args.config else Config()
        if args.name:
            cfg = replace(cfg, name=args.name)
        model = None
        if not args.retrieval_only:
            from .llm import CachedModel, make_model
            inner = None if args.cache_only else make_model(cfg.model)
            model = CachedModel(inner, args.cache or Path(args.out).parent / "cache", mode="only" if args.cache_only else "use", name=cfg.model)
        result = run(args.set, args.docs, cfg, model, names_file=args.names)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(report(result))
        if model is not None:
            print(f"\nCache: {model.hits} hits, {model.misses} misses")
        return 0
    if args.cmd == "report":
        print(report(json.loads(Path(args.run).read_text(encoding="utf-8"))))
        return 0
    if args.cmd == "compare":
        base, new = (json.loads(Path(x).read_text(encoding="utf-8")) for x in (args.base, args.new))
        cmp = compare(base, new, args.tolerance, args.max_new_failures)
        print(compare_report(cmp, base["config"]["name"], new["config"]["name"]))
        return 1 if cmp["regressed"] else 0
    if args.cmd == "sweep":
        print("| k | Chunk size | Synonyms | Heading boost | Retrieval recall (95% interval) |\n| --- | --- | --- | --- | --- |")
        for k, chunk, syn, hb in itertools.product([1, 2, 4], [300, 2500], [False, True], [0, 2]):
            s = run(args.set, args.docs, Config(name="sweep", k=k, max_chars=chunk, synonyms=syn, heading_boost=hb))["summary"]["retrieval_recall"]
            print(f"| {k} | {chunk} | {'on' if syn else 'off'} | {hb} | {s['value']:.0%} ({s['ci'][0]:.0%}–{s['ci'][1]:.0%}) |")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
