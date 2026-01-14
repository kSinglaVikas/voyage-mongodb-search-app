# MongoDB Atlas Search Demo

A simple Python application that demonstrates Vector Search, Keyword Search, and Hybrid Search using MongoDB Atlas and Voyage AI embeddings.

**Data Source:**
This demo uses the [Kaggle IMDB Movies Dataset](https://www.kaggle.com/datasets/ashirwadsangwan/imdb-dataset-of-50k-movie-reviews) as the primary data source. The dataset is loaded into a MongoDB collection for search and embedding operations. You can use your own dataset, but the provided scripts and examples assume the IMDB movies data from Kaggle.

## Features

- **Vector Search**: Semantic search using Voyage AI `voyage-3-large` embeddings
- **Keyword Search**: Full-text search on movie titles
- **Hybrid Search**: Combined vector and keyword search with configurable weights

## Prerequisites

- Python 3.8 or higher
- MongoDB Atlas cluster with:
  - Your own collection (e.g., IMDB movies from Kaggle) or the sample dataset `sample_mflix.movies`
  - Vector search index named `hybrid-vector-search` on the embedding field (e.g., `overview_embedding`)
  - Full-text search index named `hybrid-full-text-search` on the `title` field
- Voyage AI API key

## Setup Instructions

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Edit the `.env` file and add your MongoDB connection strings and collection info. Example:

```env
# Voyage AI
VOYAGE_API_KEY=your_voyage_api_key_here

# MongoDB Atlas (for demo/sample)
MONGODB_URI=your_mongodb_connection_string_here
DATABASE_NAME=sample_mflix
COLLECTION_NAME=movies

# IMDB Kaggle Movies (main data)
IMDB_MONGODB_URI=your_local_or_atlas_connection_string
IMDB_DATABASE_NAME=movies
IMDB_COLLECTION_NAME=imdb_movies

EMBEDDING_MODEL=voyage-3-large
RERANKING_MODEL=voyage-3-large-reranker
```

> **Note:**
> - The main scripts and embedding generation use the IMDB Kaggle dataset (`IMDB_DATABASE_NAME=movies`, `IMDB_COLLECTION_NAME=imdb_movies`).
> - The sample_mflix database/collection is only for quick demo/testing.

### 4. Run the Application

```bash
python search_app.py
```

## Usage


When you run the application, it will prompt you to enter a search query. For example:

```
Enter your search query: star wars
```

The application will then execute:
1. Vector search using semantic embeddings
2. Keyword search on movie titles
3. Hybrid search combining both approaches

## MongoDB Atlas Index Setup

### Vector Search Index (`hybrid-vector-search`)

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "overview_embedding",  // or your embedding field
      "numDimensions": 1024,
      "similarity": "cosine"
    }
  ]
}
```

### Full-Text Search Index (`hybrid-full-text-search`)

```json
{
  "mappings": {
    "dynamic": false,
    "fields": {
      "title": {
        "type": "string"
      }
    }
  }
}
```

## Customization

You can modify the search parameters in `search_app.py`:

- `numCandidates`: Number of candidates for vector search (default: 100)
- `limit`: Maximum number of results (default: 10)
- `vector_weight`: Weight for vector search in hybrid mode (default: 0.5)
- `text_weight`: Weight for keyword search in hybrid mode (default: 0.5)

## Example Output

```
================================================================================
VECTOR SEARCH Results (10 documents)
================================================================================

1. Title: Star Wars
   Plot: Luke Skywalker joins forces with a Jedi Knight...
   Score: 0.8542

2. Title: The Empire Strikes Back
   Plot: After the rebels have been brutally overpowered...
   Score: 0.8231
```

## License

MIT

## Implementation


This repository contains the following main files for the demo application:

- **search_app.py**: Main entry point. Handles user input, runs vector, keyword, and hybrid search, and prints results.
- **reranker.py**: Contains logic for reranking search results, especially for hybrid search scenarios.
- **search_overview.py**: Provides an overview and utility functions for search strategies and result formatting.
- **test_quantized_search.py**: Test script for quantized search functionality.

### Scripts

Located in the `scripts/` directory:

- **setup/generate_embeddings.py**: Generates vector embeddings for documents using Voyage AI.
- **setup/quantize_vector.py**: Quantizes vector embeddings for efficient storage and search.
- **utils/**: Utility scripts for data preparation and index management:
  - **cleanup_duplicate_fields.py**: Removes duplicate fields from documents.
  - **convert_embeddings_to_binary.py**: Converts embeddings to binary format.
  - **copy_quantized_embeddings.py**: Copies quantized embeddings between collections.
  - **create_vector_indexes.py**: Creates vector indexes in MongoDB Atlas.
  - **drop_indexes.py**: Drops indexes from collections.
  - **fix_int4_embeddings.py**: Fixes int4 embedding issues.

See the comments in each file for more details on usage and customization.
## Data Preparation

To use the Kaggle IMDB dataset, download it from Kaggle and use the provided scripts in `scripts/setup/` to import the data into your MongoDB instance and generate embeddings. See the script comments for details.
