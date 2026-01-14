#!/usr/bin/env python3
"""
Drop and Recreate Vector Search Indexes with correct dimensions
"""

import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# MongoDB connection
mongodb_url = os.getenv("IMDB_MONGODB_URI")
database_name = os.getenv("IMDB_DATABASE_NAME", "movies")

client = MongoClient(mongodb_url)
db = client[database_name]

COLLECTIONS = [
    "imdb_movies",
    "imdb_movies_quantized_scalar_int8",
    "imdb_movies_quantized_float16",
    "imdb_movies_quantized_binary",
    "imdb_movies_quantized_scalar_int4"
]

print("🗑️  Dropping old vector indexes...")

for collection_name in COLLECTIONS:
    if collection_name in db.list_collection_names():
        collection = db[collection_name]
        try:
            # Drop the existing vector_index
            result = collection.drop_search_index("vector_index")
            print(f"✅ Dropped index 'vector_index' from {collection_name}")
        except AttributeError:
            try:
                result = db.command({
                    "dropSearchIndex": collection_name,
                    "name": "vector_index"
                })
                print(f"✅ Dropped index 'vector_index' from {collection_name}")
            except Exception as e:
                print(f"⚠️  Could not drop index from {collection_name}: {e}")
        except Exception as e:
            print(f"⚠️  Could not drop index from {collection_name}: {e}")

client.close()
print("\n✅ Done! Now run create_vector_indexes.py to recreate with correct dimensions.")
