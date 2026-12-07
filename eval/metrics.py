"""IR metrics. `ranked` = list of paper ids (best first), `grades` = {id: 0|1|2}."""
import math

RELEVANT = 1  # "relevant" = grade >= 1


def precision_at_k(ranked, grades, k=10):
    return sum(1 for pid in ranked[:k] if grades.get(pid, 0) >= RELEVANT) / k


def reciprocal_rank(ranked, grades):
    for i, pid in enumerate(ranked, 1):
        if grades.get(pid, 0) >= RELEVANT:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, grades, k=10):
    dcg = sum((2 ** grades.get(pid, 0) - 1) / math.log2(i + 1)
              for i, pid in enumerate(ranked[:k], 1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0
