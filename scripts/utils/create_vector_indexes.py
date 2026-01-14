#!/usr/bin/env python3
"""
Create Vector Search Indexes for Quantized Collections
Creates appropriate vector search indexes based on quantization type
"""

import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def create_vector_indexes():
    """Create vector search indexes for all quantized collections"""
    
    # MongoDB connection
    mongodb_url = os.getenv("IMDB_MONGODB_URI")
    database_name = os.getenv("IMDB_DATABASE_NAME", "movies")
    
    client = MongoClient(mongodb_url)
    db = client[database_name]
    
    print(f"🔌 Connected to MongoDB: {database_name}")
    print("=" * 80)
    
    # Define index configurations for each collection
    indexes = [
        {
            "collection": "imdb_movies",
            "index_name": "vector_index",
            "vector_field": "overview_embedding",
            "dimensions": 1536,
            "similarity": "cosine",
            "quantization": None
        },
        {
            "collection": "imdb_movies_binary",
            "index_name": "vector_index",
            "vector_field": "overview_embedding",
            "dimensions": 1536,
            "similarity": "cosine",
            "quantization": None
        },
        {
            "collection": "imdb_movies_binary",
            "index_name": "vector_index_quantized",
            "vector_field": "overview_embedding",
            "dimensions": 1536,
            "similarity": "cosine",
            "quantization": "scalar"
        },
        {
            "collection": "imdb_movies_quantized_scalar_int8",
            "index_name": "vector_index",
            "vector_field": "overview_embedding",
            "dimensions": 1536,
            "similarity": "cosine",
            "quantization": None
        },
        {
            "collection": "imdb_movies_quantized_float16",
            "index_name": "vector_index",
            "vector_field": "overview_embedding",
            "dimensions": 1536,
            "similarity": "cosine",
            "quantization": None
        },
        {
            "collection": "imdb_movies_quantized_binary",
            "index_name": "vector_index",
            "vector_field": "overview_embedding",
            "dimensions": 192,  # Binary packed: 1536 bits / 8 = 192 bytes
            "similarity": "dotProduct",  # Binary uses dotProduct
            "quantization": None
        },
        {
            "collection": "imdb_movies_quantized_scalar_int4",
            "index_name": "vector_index",
            "vector_field": "overview_embedding",
            "dimensions": 768,  # Int4 packed: 1536 values / 2 per byte = 768 bytes
            "similarity": "cosine",
            "quantization": None
        }
    ]
    
    # Create indexes
    for idx_config in indexes:
        collection_name = idx_config["collection"]
        index_name = idx_config["index_name"]
        
        try:
            # Check if collection exists
            if collection_name not in db.list_collection_names():
                print(f"⚠️  Collection '{collection_name}' does not exist. Skipping...")
                continue
            
            collection = db[collection_name]
            
            # Get document count
            doc_count = collection.count_documents({})
            if doc_count == 0:
                print(f"⚠️  Collection '{collection_name}' is empty. Skipping...")
                continue
            
            print(f"\n📊 Collection: {collection_name}")
            print(f"   Documents: {doc_count:,}")
            print(f"   Index: {index_name}")
            print(f"   Vector Field: {idx_config['vector_field']}")
            print(f"   Dimensions: {idx_config['dimensions']}")
            print(f"   Similarity: {idx_config['similarity']}")
            if idx_config['quantization']:
                print(f"   Quantization: {idx_config['quantization']}")
            
            # Create the search index definition
            index_model = {
                "name": index_name,
                "type": "vectorSearch",
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": idx_config["vector_field"],
                            "numDimensions": idx_config["dimensions"],
                            "similarity": idx_config["similarity"]
                        }
                    ]
                }
            }
            
            # Add quantization if specified
            if idx_config['quantization']:
                index_model["definition"]["fields"][0]["quantization"] = idx_config['quantization']
            
            # Try to create the search index
            try:
                # Use the createSearchIndex command
                result = collection.create_search_index(index_model)
                print(f"   ✅ Vector search index created successfully!")
                print(f"   Index ID: {result}")
            except AttributeError:
                # If create_search_index doesn't exist, try the command directly
                try:
                    result = db.command({
                        "createSearchIndexes": collection_name,
                        "indexes": [index_model]
                    })
                    print(f"   ✅ Vector search index created successfully!")
                    print(f"   Result: {result}")
                except Exception as cmd_error:
                    print(f"   ⚠️  Could not create index via command: {cmd_error}")
                    print(f"   📝 Index definition: {index_model}")
            except Exception as create_error:
                print(f"   ⚠️  Could not create index: {create_error}")
                print(f"   📝 Index definition: {index_model}")
        
        except Exception as e:
            print(f"❌ Error processing collection '{collection_name}': {e}")
    
    print("\n" + "=" * 80)
    print("✅ Vector search index creation completed!")
    print("\n📌 Note: If running on local MongoDB, vector search may not be fully supported.")
    print("   For production use, deploy to MongoDB Atlas (M10+) for full vector search capabilities.")
    
    client.close()
    print("\n🔌 MongoDB connection closed")


if __name__ == "__main__":
    print("🎯 MongoDB Vector Search Index Creator")
    print("=" * 80)
    create_vector_indexes()
