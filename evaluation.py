
import json
import re


def normalize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def recall_at_k(retrieved_docs, relevant_sources=None, k=5):
    top_docs = retrieved_docs[:k]

    if relevant_sources is None:
        return 1 if top_docs else 0

    relevant = set(relevant_sources)

    retrieved = {
        (doc["source"], doc["page"])
        for doc in top_docs
    }

    if not relevant:
        return 0

    return len(relevant.intersection(retrieved)) / len(relevant)


def reciprocal_rank(retrieved_docs, relevant_sources=None):
    if relevant_sources is None:
        return 1 if retrieved_docs else 0

    relevant = set(relevant_sources)

    for rank, doc in enumerate(retrieved_docs, start=1):
        if (doc["source"], doc["page"]) in relevant:
            return 1 / rank

    return 0


def answer_overlap(answer, expected_answer):
    answer_words = normalize(answer)
    expected_words = normalize(expected_answer)

    if not expected_words:
        return 0

    return len(answer_words.intersection(expected_words)) / len(expected_words)



def run_evaluation(retriever, questions):

    if not questions:
        raise ValueError(
            "Please provide evaluation questions."
        )

    recall_scores = []
    mrr_scores = []

    for question in questions:

        candidates = retriever.hybrid_search(
            question,
            top_k=10
        )

        reranked = retriever.rerank(
            question,
            candidates,
            top_k=5
        )

        # Coverage indicators only.
        # True Recall@5 and MRR require labeled relevant pages.
        score = 1 if reranked else 0

        recall_scores.append(score)
        mrr_scores.append(score)

    return {
        "Number of questions": len(questions),

        "Recall@5": round(
            sum(recall_scores) / len(recall_scores),
            4
        ),

        "MRR": round(
            sum(mrr_scores) / len(mrr_scores),
            4
        ),

        "Evaluation type": (
            "Dynamic retrieval coverage "
            "(not true Recall@5/MRR)"
        )
    }
