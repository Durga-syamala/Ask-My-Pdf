
import re
import numpy as np
import faiss

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

from rank_bm25 import BM25Okapi


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

reranker = CrossEncoder(RERANKER_MODEL)


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

class HybridRetriever:

    def __init__(self, chunks):

        self.chunks = chunks

        # Dense retrieval
        texts = [chunk["text"] for chunk in chunks]

        embeddings = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = embeddings.astype("float32")

        self.index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        self.index.add(embeddings)

        # Sparse retrieval
        tokenized_docs = [
            tokenize(text)
            for text in texts
        ]

        self.bm25 = BM25Okapi(tokenized_docs)

    def dense_search(self, query, top_k=10):

        query_embedding = embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, len(self.chunks))
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append({
                **self.chunks[idx],
                "dense_score": float(score),
                "chunk_id": int(idx)
            })

        return results

    def sparse_search(self, query, top_k=10):

        scores = self.bm25.get_scores(
            tokenize(query)
        )

        indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for idx in indices:

            if scores[idx] <= 0:
                continue

            results.append({
                **self.chunks[idx],
                "sparse_score": float(scores[idx]),
                "chunk_id": int(idx)
            })

        return results
    
    def hybrid_search(self, query, top_k=10):

        dense_results = self.dense_search(query, top_k)
        sparse_results = self.sparse_search(query, top_k)

        rrf_scores = {}
        documents = {}

        rankings = [
            dense_results,
            sparse_results
        ]

        for ranking in rankings:

            for rank, document in enumerate(
                ranking, start=1
            ):

                chunk_id = document["chunk_id"]

                rrf_scores[chunk_id] = (
                    rrf_scores.get(chunk_id, 0)
                    + 1 / (60 + rank)
                )

                documents[chunk_id] = document

        sorted_ids = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True
        )

        return [
            {
                **documents[idx],
                "rrf_score": rrf_scores[idx]
            }
            for idx in sorted_ids[:top_k]
        ]
    
    def rerank(self, query, candidates, top_k=5):

        if not candidates:
            return []

        pairs = [
            (query, doc["text"])
            for doc in candidates
        ]

        scores = reranker.predict(pairs)

        reranked = []

        for document, score in zip(candidates, scores):

            reranked.append({
                **document,
                "rerank_score": float(score)
            })

        reranked.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return reranked[:top_k]