"""Run every configuration on every test query, then grade each (query, paper) pair
with Mistral as a judge: 0 = not relevant, 1 = partially, 2 = highly relevant.

    python eval/judge.py          # -> eval/runs.json, eval/qrels.json, eval/human_check.csv
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llm  # noqa: E402
from search import Engine  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIGS = {
    "BM25 (baseline)":   ("bm25", False),
    "BM25 + rewrite":    ("bm25", True),
    "Semantic (bge-m3)": ("semantic", False),
    "Hybrid (RRF)":      ("hybrid", False),
    "Hybrid + rewrite":  ("hybrid", True),
}

JUDGE_PROMPT = """You are judging a search engine for an academic digital library.
Query: {query}

Paper title: {title}
Paper abstract: {abstract}

How relevant is this paper to the query?
0 = not relevant, 1 = partially relevant, 2 = highly relevant.
Answer with a single digit."""


def grade(query, paper):
    out = llm.generate(JUDGE_PROMPT.format(query=query, title=paper["title"],
                                           abstract=paper["abstract"]), temperature=0)
    m = re.search(r"[012]", out)
    return int(m.group()) if m else 0


def main():
    queries = json.loads((HERE / "queries.json").read_text())
    engine = Engine()
    runs, papers = {}, {}
    rewrites = {}
    for q in queries:
        runs[q["id"]] = {}
        for name, (mode, rw) in CONFIGS.items():
            if rw:  # rewrite once per query, reused by every "+ rewrite" config
                rewrites.setdefault(q["id"], llm.rewrite_query(q["query"]))
                res = engine.search(rewrites[q["id"]], mode=mode, k=10)
            else:
                res = engine.search(q["query"], mode=mode, k=10)
            runs[q["id"]][name] = [p["id"] for p in res["results"]]
            for p in res["results"]:
                papers[p["id"]] = p
        print(f"{q['id']} done")

    qrels_path = HERE / "qrels.json"
    qrels = json.loads(qrels_path.read_text()) if qrels_path.exists() else {}
    pairs = sorted({(qid, pid) for qid, r in runs.items() for ids in r.values() for pid in ids})
    print(f"{len(pairs)} unique (query, paper) pairs to grade")
    text = {q["id"]: q["query"] for q in queries}
    for n, (qid, pid) in enumerate(pairs, 1):
        if pid in qrels.get(qid, {}):
            continue
        qrels.setdefault(qid, {})[pid] = grade(text[qid], papers[pid])
        if n % 25 == 0:
            print(f"  graded {n}/{len(pairs)}")
            qrels_path.write_text(json.dumps(qrels, indent=1))
    qrels_path.write_text(json.dumps(qrels, indent=1))
    (HERE / "runs.json").write_text(json.dumps({"runs": runs, "rewrites": rewrites}, indent=1, ensure_ascii=False))

    # 20 % sample for a human check
    random.seed(0)
    sample = random.sample(pairs, max(1, len(pairs) // 5))
    with open(HERE / "human_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query", "paper_id", "title", "llm_grade", "human_grade"])
        for qid, pid in sample:
            w.writerow([qid, text[qid], pid, papers[pid]["title"], qrels[qid][pid], ""])
    dist = [g for r in qrels.values() for g in r.values()]
    print("grades:", {g: f"{dist.count(g) / len(dist):.0%}" for g in (0, 1, 2)})


if __name__ == "__main__":
    main()
