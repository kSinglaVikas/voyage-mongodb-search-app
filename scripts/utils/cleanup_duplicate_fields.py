#!/usr/bin/env python3
"""
Remove the quantized_embedding field from quantized collections
Keeps only overview_embedding to avoid duplicate vector fields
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

QUANTIZED_COLLECTIONS = [
    "imdb_movies_quantized_scalar_int8",
    "imdb_movies_quantized_float16",
    "imdb_movies_quantized_binary",
    "imdb_movies_quantized_scalar_int4"
]

print("🗑️  Removing duplicate quantized_embedding field...")
print("=" * 80)

for collection_name in QUANTIZED_COLLECTIONS:
    if collection_name not in db.list_collection_names():
        print(f"⚠️  Collection '{collection_name}' does not exist. Skipping...")
        continue
    
    collection = db[collection_name]
    
    # Count documents with quantized_embedding
    count = collection.count_documents({"quantized_embedding": {"$exists": True}})
    print(f"\n📊 {collection_name}")
    print(f"   Documents with quantized_embedding field: {count:,}")
    
    if count == 0:
        print(f"   ✅ Field already removed")
        continue
    
    # Remove the quantized_embedding field
    result = collection.update_many(
        {"quantized_embedding": {"$exists": True}},
        {"$unset": {"quantized_embedding": ""}}
    )
    
    print(f"   ✅ Removed quantized_embedding field from {result.modified_count:,} documents")

print("\n" + "=" * 80)
print("✅ Cleanup complete! Each collection now has only overview_embedding field.")

client.close()
print("\n🔌 MongoDB connection closed")
