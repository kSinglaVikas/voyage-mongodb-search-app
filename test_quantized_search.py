#!/usr/bin/env python3
"""
Test Vector Search Across All Quantized Collections
Compares search results and performance across different quantization methods
"""

import os
from dotenv import load_dotenv
from pymongo import MongoClient
import voyageai
import time
import numpy as np

# Load environment variables
load_dotenv()

# Configuration
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")
MONGODB_URI = os.getenv("IMDB_MONGODB_URI")
DATABASE_NAME = os.getenv("IMDB_DATABASE_NAME", "movies")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "voyage-large-2")

# Initialize Voyage AI client
voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY)

# Initialize MongoDB client
mongo_client = MongoClient(MONGODB_URI)
db = mongo_client[DATABASE_NAME]

# Collections to test
COLLECTIONS = [
    {"name": "imdb_movies", "label": "Original (Float32)"},
    {"name": "imdb_movies_binary", "label": "Binary Float32"},
    {"name": "imdb_movies_quantized_scalar_int8", "label": "Scalar Int8"},
    {"name": "imdb_movies_quantized_float16", "label": "Float16"},
    {"name": "imdb_movies_quantized_binary", "label": "Binary"},
    {"name": "imdb_movies_quantized_scalar_int4", "label": "Scalar Int4"}
]


def generate_embedding(text: str) -> list:
    """Generate embedding using Voyage AI (matching database embedding dimensions)"""
    # voyage-large-2 generates 1024 dimensions by default
    result = voyage_client.embed(
        texts=[text],
        model=EMBEDDING_MODEL,
        input_type="query"
    )
    return result.embeddings[0]


def quantize_query_binary(vector: list) -> list:
    """Convert float vector to binary packed format for binary quantized search"""
    binary = np.array([1 if x > 0 else 0 for x in vector], dtype=np.uint8)
    packed = np.packbits(binary)
    return packed.tolist()


def quantize_query_int4(vector: list) -> dict:
    """Convert float vector to 4-bit packed format for int4 quantized search"""
    normalized = np.array(vector)
    min_val, max_val = normalized.min(), normalized.max()
    scaled = ((normalized - min_val) / (max_val - min_val) * 15).astype(np.uint8)
    
    packed = []
    for i in range(0, len(scaled), 2):
        if i + 1 < len(scaled):
            byte = (scaled[i] << 4) | scaled[i + 1]
        else:
            byte = scaled[i] << 4
        packed.append(int(byte))
    
    return {
        'data': packed,
        'min': float(min_val),
        'max': float(max_val)
    }


def vector_search(collection_name: str, query_embedding: list, limit: int = 3):
    """Perform vector search on a specific collection"""
    collection = db[collection_name]
    
    # Adjust query embedding format based on collection type
    search_embedding = query_embedding
    if "quantized_binary" in collection_name:
        # Binary quantized (1-bit) - convert to packed binary
        search_embedding = quantize_query_binary(query_embedding)
    elif "int4" in collection_name:
        # For int4, we need just the packed data array, not the full dict
        quantized = quantize_query_int4(query_embedding)
        search_embedding = quantized['data']
    # Note: imdb_movies_binary uses binary-packed float32, but still needs full float array for search
    
    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "overview_embedding",
                "queryVector": search_embedding,
                "numCandidates": 100,
                "limit": limit
            }
        },
        {
            "$project": {
                "_id": 1,
                "orig_title": 1,
                "overview": 1,
                "genre": 1,
                "score": {"$meta": "vectorSearchScore"}
            }
        }
    ]
    
    start_time = time.time()
    try:
        results = list(collection.aggregate(pipeline))
        end_time = time.time()
        search_time = (end_time - start_time) * 1000  # Convert to ms
        return results, search_time, None
    except Exception as e:
        end_time = time.time()
        search_time = (end_time - start_time) * 1000
        return [], search_time, str(e)


def print_collection_results(collection_label: str, results: list, search_time: float, error: str = None):
    """Print results for a single collection"""
    print(f"\n{'─' * 100}")
    print(f"📊 {collection_label}")
    print(f"⏱️  Search Time: {search_time:.2f}ms")
    
    if error:
        print(f"❌ Error: {error}")
        return
    
    if not results:
        print("   No results found.")
        return
    
    print(f"{'─' * 100}")
    
    for idx, doc in enumerate(results, 1):
        title = doc.get('orig_title', 'N/A')
        overview = doc.get('overview', 'N/A')
        genre = doc.get('genre', 'N/A')
        score = doc.get('score', 0)
        
        # Truncate overview if too long
        if len(overview) > 120:
            overview = overview[:120] + "..."
        
        print(f"\n{idx}. {title}")
        print(f"   Genre: {genre}")
        print(f"   Overview: {overview}")
        print(f"   Score: {score:.6f}")


def print_comparison_table(all_results: dict):
    """Print a comparison table of all results"""
    total_width = 45 + (20 * len(COLLECTIONS))
    print("\n" + "=" * total_width)
    print("COMPARISON TABLE - Top Results Across All Collections")
    print("=" * total_width)
    
    # Collect all unique titles from all collections
    all_titles = {}
    
    for collection_info in COLLECTIONS:
        collection_name = collection_info['name']
        label = collection_info['label']
        
        if collection_name in all_results and all_results[collection_name]['results']:
            for idx, doc in enumerate(all_results[collection_name]['results'], 1):
                title = doc.get('orig_title', 'N/A')
                score = doc.get('score', 0)
                
                if title not in all_titles:
                    all_titles[title] = {}
                
                all_titles[title][label] = {
                    'rank': idx,
                    'score': score
                }
    
    if not all_titles:
        print("\nNo results to display.")
        total_width = 45 + (20 * len(COLLECTIONS))
        print("=" * total_width)
        return
    
    # Print header
    labels = [c['label'] for c in COLLECTIONS]
    col_width = 20
    print(f"\n{'Title':<45}", end="")
    for label in labels:
        print(f"{label:<{col_width}}", end="")
    print()
    
    print(f"{'':45}", end="")
    for _ in labels:
        print(f"{'Rank/Score':<{col_width}}", end="")
    print()
    print("-" * (45 + col_width * len(labels)))
    
    # Print rows - show more rows
    row_count = 0
    for title, scores in sorted(all_titles.items(), key=lambda x: min([s.get('rank', 999) for s in x[1].values()])):
        # Truncate title if too long
        display_title = title[:42] + "..." if len(title) > 45 else title
        print(f"{display_title:<45}", end="")
        
        for label in labels:
            if label in scores:
                rank = scores[label]['rank']
                score = scores[label]['score']
                # Format large scores differently
                if score > 1000:
                    cell = f"{rank} ({score:.0f})"
                else:
                    cell = f"{rank} ({score:.4f})"
                print(f"{cell:<{col_width}}", end="")
            else:
                print(f"{'-':<{col_width}}", end="")
        print()
        row_count += 1
        if row_count >= 20:  # Show up to 20 rows
            break
    
    print("=" * (45 + col_width * len(labels)))


def print_performance_summary(all_results: dict):
    """Print performance summary across all collections"""
    print("\n" + "=" * 100)
    print("PERFORMANCE SUMMARY")
    print("=" * 100)
    
    print(f"\n{'Collection':<30} {'Search Time (ms)':<20} {'Results Found':<15} {'Status':<15}")
    print("-" * 100)
    
    for collection_info in COLLECTIONS:
        collection_name = collection_info['name']
        label = collection_info['label']
        
        if collection_name in all_results:
            result_data = all_results[collection_name]
            search_time = result_data['search_time']
            result_count = len(result_data['results'])
            status = "✅ Success" if not result_data['error'] else "❌ Failed"
            
            print(f"{label:<30} {search_time:<20.2f} {result_count:<15} {status:<15}")
            
            if result_data['error']:
                print(f"   Error: {result_data['error']}")
    
    print("=" * 100)


def main():
    """Main function to run searches across all collections"""
    print("=" * 100)
    print("🎯 Vector Search Test - All Quantized Collections")
    print("=" * 100)
    
    # Get query from user
    query = input("\nEnter your search query: ").strip()
    
    if not query:
        print("❌ Query cannot be empty!")
        return
    
    try:
        # Generate embedding once
        print("\n🔄 Generating embedding...")
        query_embedding = generate_embedding(query)
        print(f"✅ Generated {len(query_embedding)}-dimensional embedding")
        
        # Store all results
        all_results = {}
        
        # Run search on each collection
        print("\n🔍 Running vector search across all collections...")
        
        for collection_info in COLLECTIONS:
            collection_name = collection_info['name']
            collection_label = collection_info['label']
            
            # Check if collection exists
            if collection_name not in db.list_collection_names():
                print(f"\n⚠️  Collection '{collection_name}' does not exist. Skipping...")
                continue
            
            # Run search
            results, search_time, error = vector_search(collection_name, query_embedding)
            
            # Store results
            all_results[collection_name] = {
                'label': collection_label,
                'results': results,
                'search_time': search_time,
                'error': error
            }
            
            # Print results
            print_collection_results(collection_label, results, search_time, error)
        
        # Print comparison table
        if all_results:
            print_comparison_table(all_results)
            print_performance_summary(all_results)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        mongo_client.close()
        print("\n🔌 MongoDB connection closed")


if __name__ == "__main__":
    main()
