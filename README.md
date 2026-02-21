# Bollywood Actor Image Search with Vector Database

A visual similarity search system for Bollywood actor images using CLIP embeddings and Qdrant vector database.

## Features

- **Image Embeddings**: Uses OpenAI's CLIP model (clip-vit-base-patch32) to generate 512-dimensional embeddings
- **Vector Search**: Powered by Qdrant for fast similarity search
- **Actor Recognition**: Search by image to find visually similar actors

## Project Structure

```
vectordb/
├── create_collection.py   # Creates Qdrant collection
├── insert_images.py        # Generates embeddings and uploads images
├── search.py               # Search for similar images
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Setup

### 1. Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start Qdrant

Using Docker:

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage:z \
  qdrant/qdrant
```

### 3. Create Collection

```bash
python create_collection.py
```

### 4. Upload Images

Place your actor images in organized folders and update the `ACTORS_FOLDER` path in `insert_images.py`, then run:

```bash
python insert_images.py
```

## Usage

### Search by Image

```bash
python search.py <path_to_image>
```

Example:
```bash
python search.py photo.jpg
```

The script will return the top 5 most visually similar actors from the database.

## Configuration

Edit the following constants in the scripts:

- `QDRANT_HOST`: Qdrant server host (default: "localhost")
- `QDRANT_PORT`: Qdrant server port (default: 6333)
- `COLLECTION_NAME`: Collection name (default: "Actors_data")
- `CLIP_MODEL_ID`: CLIP model to use (default: "openai/clip-vit-base-patch32")

## Technical Details

- **Embedding Model**: OpenAI CLIP ViT-B/32
- **Vector Dimensions**: 512
- **Distance Metric**: Cosine similarity
- **Batch Size**: 16 (embedding), 64 (upload)

## License

MIT License
