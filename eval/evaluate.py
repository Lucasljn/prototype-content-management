"""Compute P@10, MRR and nDCG@10 per configuration and per query type.

    python eval/evaluate.py      # reads eval/runs.json + eval/qrels.json
"""
import json
from pathlib import Path
from statistics import mean

from metrics import ndcg_at_k, precision_at_k, reciprocal_rank

HERE = Path(__file__).resolve().parent


def main():
    queries = {q["id"]: q for q in json.loads((HERE / "queries.json").read_text())}
    runs = json.loads((HERE / "runs.json").read_text())["runs"]
    qrels = json.loads((HERE / "qrels.json").read_text())
    configs = list(next(iter(runs.values())).keys())

    header = f"{'Configuration':20} {'P@10':>6} {'MRR':>6} {'nDCG@10':>8} {'Keyword q.':>11} {'Natural q.':>11}"
    print(header + "\n" + "-" * len(header))
    for c in configs:
        rows = {qid: (precision_at_k(r[c], qrels.get(qid, {})),
                      reciprocal_rank(r[c], qrels.get(qid, {})),
                      ndcg_at_k(r[c], qrels.get(qid, {})))
                for qid, r in runs.items()}
        by_type = lambda t: mean([rows[q][2] for q in rows if queries[q]["type"] == t] or [0])
        print(f"{c:20} {mean(v[0] for v in rows.values()):6.3f} {mean(v[1] for v in rows.values()):6.3f} "
              f"{mean(v[2] for v in rows.values()):8.3f} {by_type('keyword'):11.3f} {by_type('natural'):11.3f}")


if __name__ == "__main__":
    main()
