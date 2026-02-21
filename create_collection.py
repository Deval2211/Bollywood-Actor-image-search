"""
create_collection.py
--------------------
Creates the "Actors_data" Qdrant collection configured for
CLIP image embeddings (openai/clip-vit-base-patch32 → 512 dims).
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# ── CONFIG ────────────────────────────────────────────────────────
QDRANT_HOST     = "localhost"
QDRANT_PORT     = 6333
COLLECTION_NAME = "Actors_data"
VECTOR_SIZE     = 512      # CLIP ViT-B/32 image embedding dimension
# ─────────────────────────────────────────────────────────────────


def create_collection() -> QdrantClient:
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    existing = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME in existing:
        print(f"[INFO] Collection '{COLLECTION_NAME}' already exists — skipping.")
        return client

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE,  # cosine works best for CLIP embeddings
        ),
    )
    print(f"[OK] Collection '{COLLECTION_NAME}' created  (dims={VECTOR_SIZE}, metric=Cosine).")
    return client


if __name__ == "__main__":
    create_collection()
