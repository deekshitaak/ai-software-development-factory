"""Search version-controlled engineering guidelines for the local fixture."""

import re
from collections import Counter
from contextlib import closing
from pathlib import Path
from zlib import crc32

GUIDELINES = Path(__file__).with_name("guidelines")
DENSE_DIMENSIONS = 64
COLLECTION = "engineering_guidelines"


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def dense_vector(words: list[str]) -> list[float]:
    # Character trigram counts make this tiny demo independent of embedding models.
    buckets = [0.0] * DENSE_DIMENSIONS
    for word in words:
        padded = f"^{word}$"
        for offset in range(len(padded) - 2):
            trigram = padded[offset : offset + 3]
            buckets[crc32(trigram.encode()) % DENSE_DIMENSIONS] += 1.0
    return buckets


def hybrid_search(documents: dict[str, str], query: str, limit: int) -> list[str]:
    from qdrant_client import QdrantClient, models

    def sparse_vector(words: list[str]) -> models.SparseVector:
        counts = Counter(crc32(word.encode()) for word in words)
        return models.SparseVector(indices=list(counts), values=[float(count) for count in counts.values()])

    candidates = min(limit * 2, len(documents))
    words = terms(query)
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={
                "character_trigrams": models.VectorParams(
                    size=DENSE_DIMENSIONS, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={"terms": models.SparseVectorParams()},
        )
        points = []
        for point_id, (name, content) in enumerate(documents.items()):
            document_words = terms(content)
            points.append(
                models.PointStruct(
                    id=point_id,
                    payload={"name": name},
                    vector={
                        "character_trigrams": dense_vector(document_words),
                        "terms": sparse_vector(document_words),
                    },
                )
            )
        client.upsert(collection_name=COLLECTION, points=points)
        result = client.query_points(
            collection_name=COLLECTION,
            prefetch=[
                models.Prefetch(query=dense_vector(words), using="character_trigrams", limit=candidates),
                models.Prefetch(query=sparse_vector(words), using="terms", limit=candidates),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [point.payload["name"] for point in result.points]


def retrieve(query: str, limit: int = 5, *, use_qdrant: bool = False) -> list[str]:
    documents = {path.name: path.read_text() for path in sorted(GUIDELINES.glob("*.md"))}
    query_terms = set(terms(query))
    if limit <= 0 or not query_terms or not documents:
        return []
    if use_qdrant:
        return hybrid_search(documents, query, limit)

    scores = [(len(query_terms.intersection(terms(content))), name) for name, content in documents.items()]
    return [name for score, name in sorted(scores, key=lambda item: (-item[0], item[1])) if score][:limit]
