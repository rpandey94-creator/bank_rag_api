"""Compare retrievers, and optionally test refusals.
python evaluate.py --keyword-only | python evaluate.py | python evaluate.py --refusals"""
import json, sys
from src.retrieval import hybrid_search, keyword_search, reranked_search, vector_search

def score(search, questions, k=5):
    ranks = []
    for q in questions:
        pages = [c["page"] for c in search(q["question"], k)]
        ranks.append(next((i for i, p in enumerate(pages, 1) if p in q["pages"]), 0))
    n = len(ranks)
    return (sum(r == 1 for r in ranks) / n, sum(r > 0 for r in ranks) / n,
            sum(1 / r for r in ranks if r) / n)

def main():
    if "--refusals" in sys.argv:
        from src.generator import REFUSAL, generate_answer
        questions = json.load(open("eval/unanswerable.json"))
        declined = sum(REFUSAL.rstrip(".") in generate_answer(q)[0] for q in questions)
        print(f"Declined {declined} of {len(questions)} unanswerable questions")
        return
    questions = json.load(open("eval/questions.json"))
    methods = {"Keyword (BM25)": keyword_search}
    if "--keyword-only" not in sys.argv:
        methods.update({"Vector": vector_search, "Hybrid (RRF)": hybrid_search,
                        "Hybrid + rerank": reranked_search})
    for name, search in methods.items():
        h1, h5, mrr = score(search, questions)
        print(f"{name:16} hit@1={h1:.2f}  hit@5={h5:.2f}  MRR@5={mrr:.2f}")

if __name__ == "__main__":
    main()
