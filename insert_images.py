# """
# insert_images.py
# ----------------
# Walks the `actors/` folder (and ALL subfolders), generates CLIP image
# embeddings for every image, and upserts them into the "Actors_data"
# Qdrant collection.

# Open-source model : openai/clip-vit-base-patch32  (MIT licence)
# Vector dimensions : 512
# Distance metric   : Cosine
# """

# import uuid
# import logging
# from pathlib import Path
# from typing import Optional

# import torch
# from PIL import Image, UnidentifiedImageError
# from transformers import CLIPProcessor, CLIPModel
# from qdrant_client import QdrantClient
# from qdrant_client.models import PointStruct
# from tqdm import tqdm

# # ── LOGGING ───────────────────────────────────────────────────────
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     datefmt="%H:%M:%S",
# )
# log = logging.getLogger(__name__)

# # ── CONFIG ────────────────────────────────────────────────────────
# QDRANT_HOST     = "localhost"
# QDRANT_PORT     = 6333
# COLLECTION_NAME = "Actors_data"


"""
insert_images.py
----------------
Walks the `actors/` folder (and ALL subfolders), generates CLIP image
embeddings for every image, and upserts them into the "Actors_data"
Qdrant collection.

Open-source model : openai/clip-vit-base-patch32  (MIT licence)
Vector dimensions : 512
Distance metric   : Cosine

FIX: Replaced model.get_image_features() with model.vision_model()
     and extracted .pooler_output to avoid the 'BaseModelOutputWithPooling
     has no attribute norm' AttributeError.
"""

import uuid
import logging
from pathlib import Path
from collections import Counter
from typing import Optional

import torch
from PIL import Image, UnidentifiedImageError
from transformers import CLIPProcessor, CLIPModel
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from tqdm import tqdm

# ── LOGGING ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── CONFIG ────────────────────────────────────────────────────────
QDRANT_HOST     = "localhost"
QDRANT_PORT     = 6333
COLLECTION_NAME = "Actors_data"
ACTORS_FOLDER   = "Bollywood Actor Images/Bollywood Actor Images"               # root folder — all subfolders scanned
CLIP_MODEL_ID   = "openai/clip-vit-base-patch32"
SUPPORTED_EXTS  = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".gif"}
EMBED_BATCH     = 16
UPSERT_BATCH    = 64
# ─────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────
# 1. IMAGE DISCOVERY
# ─────────────────────────────────────────────────────────────────
def discover_images(folder: str) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(
            f"Folder not found: '{folder}'. Update ACTORS_FOLDER in config."
        )

    paths = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )

    if not paths:
        log.warning(
            "No images found in '%s'. Supported: %s",
            folder, ", ".join(sorted(SUPPORTED_EXTS))
        )
    else:
        counts = Counter(p.parent.relative_to(root) for p in paths)
        log.info("Discovered %d image(s) across %d folder(s):", len(paths), len(counts))
        for sub, count in sorted(counts.items()):
            log.info(
                "  📁 %s  →  %d image(s)",
                sub if str(sub) != "." else "(root)", count
            )

    return paths


# ─────────────────────────────────────────────────────────────────
# 2. SAFE IMAGE LOADER
# ─────────────────────────────────────────────────────────────────
def safe_load_image(path: Path) -> Optional[Image.Image]:
    try:
        img = Image.open(path)
        img.verify()                            # catches truncated files
        return Image.open(path).convert("RGB")  # must re-open after verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        log.warning("Skipping '%s': %s", path.name, exc)
        return None


# ─────────────────────────────────────────────────────────────────
# 3. CLIP LOADING
# ─────────────────────────────────────────────────────────────────
def load_clip(device: str):
    log.info("Loading CLIP model '%s' on %s …", CLIP_MODEL_ID, device.upper())
    model     = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model.eval()
    log.info("CLIP model ready.")
    return model, processor


# ─────────────────────────────────────────────────────────────────
# 4. EMBEDDING  ← FIX IS HERE
# ─────────────────────────────────────────────────────────────────
def get_image_tensor(model: CLIPModel, pixel_values: torch.Tensor) -> torch.Tensor:
    """
    Safely extract a plain tensor from CLIP's vision encoder.

    WHY THIS FIX:
    - model.get_image_features() in some transformers versions returns a
      BaseModelOutputWithPooling object instead of a raw tensor, which
      causes: AttributeError: 'BaseModelOutputWithPooling' has no attr 'norm'
    - Fix: call model.vision_model() directly → always returns a
      BaseModelOutputWithPooling → extract .pooler_output (plain tensor)
    - Then project through model.visual_projection to get the correct
      512-dim CLIP embedding space.
    """
    vision_outputs = model.vision_model(pixel_values=pixel_values)
    pooled         = vision_outputs.pooler_output          # shape: (B, hidden_dim)
    projected      = model.visual_projection(pooled)       # shape: (B, 512)
    return projected                                        # always a plain tensor ✅


def embed_all_images(
    paths: list[Path],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
) -> list[Optional[list[float]]]:
    """
    Embed ALL images in EMBED_BATCH-sized forward passes.
    Returns a list aligned with `paths`; None where an image failed to load.
    """
    results: list[Optional[list[float]]] = [None] * len(paths)
    progress = tqdm(total=len(paths), desc="🔍 Embedding", unit="img")

    for start in range(0, len(paths), EMBED_BATCH):
        batch_paths = paths[start : start + EMBED_BATCH]

        # Load images — track which indices in the batch are valid
        loaded        = [(i, safe_load_image(p)) for i, p in enumerate(batch_paths)]
        valid         = [(i, img) for i, img in loaded if img is not None]
        valid_indices = [i   for i, _   in valid]
        valid_images  = [img for _, img in valid]

        if not valid_images:
            progress.update(len(batch_paths))
            continue

        try:
            # Preprocess images → pixel_values tensor
            inputs       = processor(
                images=valid_images, return_tensors="pt", padding=True
            ).to(device)
            pixel_values = inputs["pixel_values"]

            with torch.no_grad():
                features = get_image_tensor(model, pixel_values)  # always a tensor ✅
                features = features / features.norm(dim=-1, keepdim=True)  # L2-norm

            for local_idx, vec in zip(valid_indices, features.cpu().tolist()):
                results[start + local_idx] = vec

        except RuntimeError as exc:
            log.error(
                "Embedding failed for batch [%d:%d]: %s",
                start, start + EMBED_BATCH, exc
            )

        progress.update(len(batch_paths))

    progress.close()
    return results


# ─────────────────────────────────────────────────────────────────
# 5. QDRANT UPSERT
# ─────────────────────────────────────────────────────────────────
def upsert_to_qdrant(client: QdrantClient, points: list[PointStruct]):
    log.info("Upserting %d point(s) to '%s' …", len(points), COLLECTION_NAME)
    for i in tqdm(
        range(0, len(points), UPSERT_BATCH),
        desc="📤 Upserting", unit="batch"
    ):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i : i + UPSERT_BATCH],
        )


# ─────────────────────────────────────────────────────────────────
# 6. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────
def insert_images():
    root = Path(ACTORS_FOLDER)

    # Step 1 — find all images recursively
    image_paths = discover_images(ACTORS_FOLDER)
    if not image_paths:
        return

    # Step 2 — load CLIP model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_clip(device)

    # Step 3 — embed every image
    vectors = embed_all_images(image_paths, model, processor, device)

    # Step 4 — build PointStructs (payload = file info only)
    points:  list[PointStruct] = []
    skipped: int = 0

    for path, vector in zip(image_paths, vectors):
        if vector is None:
            skipped += 1
            continue
        points.append(
            PointStruct(
                id      = str(uuid.uuid4()),
                vector  = vector,
                payload = {
                    "filename":      path.name,
                    "relative_path": str(path.relative_to(root)),
                    "extension":     path.suffix.lower(),
                },
            )
        )

    log.info("Prepared %d point(s). Skipped (corrupt): %d.", len(points), skipped)

    if not points:
        log.error("Nothing to insert — aborting.")
        return

    # Step 5 — upsert to Qdrant
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    upsert_to_qdrant(client, points)

    # Step 6 — final summary
    total_in_db = client.get_collection(COLLECTION_NAME).points_count
    log.info(
        "\n✅  Done!\n"
        "    Collection         : %s\n"
        "    Total points in DB : %d\n"
        "    Inserted this run  : %d\n"
        "    Skipped this run   : %d",
        COLLECTION_NAME, total_in_db, len(points), skipped,
    )


if __name__ == "__main__":
    insert_images()
