# Vector Search Quantization Test

This tool tests and compares MongoDB Atlas vector search performance across different quantization methods. It demonstrates how various compression techniques affect search accuracy and speed.

## Overview

The script performs vector search across 6 different collections, each using a different quantization method:

- **Original (Float32)** - Baseline, full precision (1536 dimensions)
- **Binary Float32** - BSON Binary vector format (60% size reduction, same accuracy)
- **Scalar Int8** - 8-bit integer quantization (75% size reduction)
- **Float16** - Half-precision floating point (50% size reduction)
- **Binary** - 1-bit binary quantization (96.8% size reduction)
- **Scalar Int4** - 4-bit integer quantization (87.5% size reduction)

**Note:** Binary Float32 uses MongoDB's `Binary.from_vector()` format which is compatible with Atlas Vector Search.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Activate virtual environment
source venv/bin/activate
```

## Usage

```bash
python test_quantized_search.py
```

The script will prompt you for a search query. Enter any natural language description of what you're looking for.

## Example Queries

### Simple Queries

#### Example 1: Basic Movie Title Search
```
Query: Superman

Results: Finds Superman movies across all collections
- Original: Superman: Doomsday, Superman: Man of Tomorrow, Superman Returns
- Int8: Nearly identical results with minimal score difference
- Float16: Virtually identical to Float32
- Binary: Different results (uses dotProduct similarity)
- Int4: Good accuracy with extreme compression
```

#### Example 2: Genre Search
```
Query: sci-fi

Results: Science fiction movies
- Original: The Cloverfield Paradox, The Time Machine, Robot Overlords
- Performance: Binary is fastest (17ms vs 115-135ms)
```

#### Example 3: Single Word
```
Query: thriller

Results: Finds thriller movies efficiently
- All quantization methods work well for simple keywords
```

### Complex Queries

#### Example 1: Semantic Concept Search
```
Query: psychological thriller about memory loss and revenge with non-linear storytelling

Results: Finds Memento and similar amnesia-themed thrillers
- Original: गजनी (#1), Memento (#2), Before I Go to Sleep (#3)
- Int8: Same top 3 with ~0.001 score difference
- Float16: Nearly identical to Float32
- Int4: Memento ranked #1 - excellent semantic understanding!

Key Insight: Even with 87.5% compression, Int4 understands complex concepts
like "non-linear storytelling" and "memory loss"
```

#### Example 2: Multi-Attribute Search
```
Query: space adventure with aliens attacking earth and military battles

Results: Finds sci-fi action movies with specific themes
- Tests semantic understanding of multiple concepts
- Shows how quantization preserves meaning
```

#### Example 3: Emotional/Abstract Concepts
```
Query: heartwarming family drama about overcoming loss and finding hope

Results: Demonstrates semantic search beyond keywords
- Finds movies with emotional themes
- Quantized versions maintain semantic similarity
```

#### Example 4: Plot-Based Search
```
Query: heist movie with clever twists where thieves pull off impossible robbery

Results: Ocean's Eleven, The Italian Job, etc.
- Shows understanding of narrative structure
- Binary quantization may find different but related results
```

## Understanding the Output

### Individual Collection Results
Each collection shows:
- **Title**: Movie name
- **Genre**: Movie categories
- **Overview**: Plot summary (truncated)
- **Score**: Similarity score (higher is better)

### Comparison Table
Shows how the same movies rank across different quantization methods:
- **Rank**: Position in results (1-3)
- **Score**: Similarity score for that method
- **`-`**: Movie not in top 3 for that method

### Performance Summary
Compares search performance:
- **Search Time**: Milliseconds to complete search
- **Results Found**: Number of results returned
- **Status**: Success/failure indicator

### Use Cases

**Binary Float32**: Best storage efficiency, zero accuracy loss
```
Perfect for: Production deployments, 60% storage savings with full precision
Uses: MongoDB's Binary.from_vector() format, searchable with both regular and quantized indexes
```

**Float16**: Best for production - minimal loss, 50% smaller
```
Perfect for: Most applications, balanced speed/accuracy
```

**Int8**: Excellent compression with great accuracy
```
Perfect for: Large-scale deployments, cost optimization
```

**Int4**: Extreme compression, good quality
```
Perfect for: Mobile apps, edge devices, cost-critical scenarios
```

**Binary**: Ultra-fast, different results
```
Perfect for: Real-time search, recommendation systems
```

## Technical Details

### Embedding Model
- Model: `voyage-large-2`
- Dimensions: 1536
- Provider: Voyage AI

### Index Configuration
- **Float32/Int8/Float16/Int4**: Cosine similarity
- **Binary**: dotProduct similarity (192 dimensions packed)

### Database
- MongoDB Atlas with vector search
- Collections: `imdb_movies` and quantized variants

## Troubleshooting

### No Results Found
- Check if vector indexes are created: `python scripts/utils/create_vector_indexes.py`
- Verify embeddings exist in collections
- Ensure MongoDB Atlas connection is active

### Dimension Mismatch Errors
- Run: `python scripts/utils/drop_indexes.py`
- Then: `python scripts/utils/create_vector_indexes.py`

### Binary/Int4 Not Working
- Run: `python scripts/utils/fix_int4_embeddings.py`
- Ensure quantized embeddings are in correct format

## Related Scripts

- `scripts/setup/generate_embeddings.py` - Generate embeddings for documents
- `scripts/setup/quantize_vector.py` - Create quantized collections
- `scripts/utils/convert_embeddings_to_binary.py` - Convert embeddings to binary format
- `scripts/utils/create_vector_indexes.py` - Create vector search indexes
- `scripts/utils/drop_indexes.py` - Drop existing indexes

## Learn More

- [MongoDB Atlas Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/)
- [Vector Quantization Guide](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-quantization/)
- [Voyage AI Documentation](https://docs.voyageai.com/)
