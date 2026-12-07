"""Draft test queries with Mistral from random abstracts.

    python eval/make_queries.py --n 30     # -> eval/queries_draft.json
Then keep the ones you want (we kept 10 keyword + 10 natural) in eval/queries.json.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import db  # noqa: E402
import llm  # noqa: E402

HERE = Path(__file__).resolve().parent

PROMPTS = {
    "keyword": "Read this paper abstract and write a short keyword search query "
               "(3-6 words) that a researcher could type to find it. "
               "Return the query only.\n\nAbstract: {abstract}\nQuery:",
    "natural": "Read this paper abstract and write one natural-language question "
               "that a student could ask and that this paper would help answer. "
               "Do not copy its title. Return the question only.\n\nAbstract: {abstract}\nQuestion:",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    papers = db.all_papers(db.connect())
    random.seed(args.seed)
    sample = random.sample(papers, min(args.n, len(papers)))
    drafts = []
    for i, p in enumerate(sample):
        kind = "keyword" if i % 2 == 0 else "natural"
        q = llm.generate(PROMPTS[kind].format(abstract=p["abstract"])).splitlines()[0].strip().strip('"')
        drafts.append({"id": f"q{i + 1:02d}", "type": kind, "query": q, "source": p["id"]})
        print(f"{kind:8} {q}")
    out = HERE / "queries_draft.json"
    out.write_text(json.dumps(drafts, indent=2, ensure_ascii=False))
    print(f"\n{len(drafts)} drafts -> {out}  (copy the ones you keep to eval/queries.json)")


if __name__ == "__main__":
    main()
