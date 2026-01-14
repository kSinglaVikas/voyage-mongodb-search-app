# Scripts Directory

This directory contains utility and setup scripts for the MongoDB vector search project.

## Setup Scripts (`setup/`)

Run these scripts once to set up your data:

- **`generate_embeddings.py`** - Generate embeddings for documents in the collection
- **`quantize_vector.py`** - Create quantized versions of embeddings (Int8, Float16, Binary, Int4)

## Utility Scripts (`utils/`)

Helper scripts for index management and cleanup:

- **`create_vector_indexes.py`** - Create vector search indexes on all collections
- **`drop_indexes.py`** - Drop existing vector search indexes
- **`copy_quantized_embeddings.py`** - Copy quantized embeddings to overview_embedding field
- **`cleanup_duplicate_fields.py`** - Remove duplicate vector fields from collections

## Usage

To run any script:
```bash
source venv/bin/activate
python scripts/setup/<script_name>.py
# or
python scripts/utils/<script_name>.py
```
