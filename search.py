"""
search.py
------------------
Given a query image, find the most visually similar actors in Qdrant.
"""

import sys
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from qdrant_client import QdrantClient

QDRANT_HOST     = "localhost"
QDRANT_PORT     = 6333
COLLECTION_NAME = "Actors_data"
CLIP_MODEL_ID   = "openai/clip-vit-base-patch32"


def get_image_tensor(model: CLIPModel, pixel_values: torch.Tensor) -> torch.Tensor:
    """
    Safely extract a plain tensor from CLIP's vision encoder.
    Same method as used in insert_images.py for consistency.
    """
    vision_outputs = model.vision_model(pixel_values=pixel_values)
    pooled         = vision_outputs.pooler_output
    projected      = model.visual_projection(pooled)
    return projected


def search_by_image(query_image_path: str, top_k: int = 5):
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    model     = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model.eval()

    # Embed the query image
    image  = Image.open(query_image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    pixel_values = inputs["pixel_values"]

    with torch.no_grad():
        features = get_image_tensor(model, pixel_values)
        features = features / features.norm(dim=-1, keepdim=True)

    query_vector = features.cpu().tolist()[0]

    # Search Qdrant
    client  = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    print(f"\nTop {top_k} visual matches for: '{query_image_path}'\n" + "─" * 55)
    for rank, hit in enumerate(results.points, 1):
        p = hit.payload
        fname = p.get("filename", "N/A")
        path  = p.get("relative_path", "N/A")
        ext   = p.get("extension", "N/A")
        # Extract actor name from relative path (first folder)
        actor_name = path.split("/")[0] if "/" in path else path.replace("\\", "/").split("/")[0]
        print(f"{rank}. Actor : {actor_name}")
        print(f"   File  : {fname}")
        print(f"   Path  : {path}")
        print(f"   Score : {hit.score:.4f}\n")


if __name__ == "__main__":
    image_path = "assets/Soham.png"
    query = sys.argv[1] if len(sys.argv) > 1 else image_path
    search_by_image(query)