#!/usr/bin/env python3
"""
Copy quantized embeddings to overview_embedding field for vector search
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

print("📝 Copying quantized embeddings to overview_embedding field...")
print("=" * 80)

for collection_name in QUANTIZED_COLLECTIONS:
    if collection_name not in db.list_collection_names():
        print(f"⚠️  Collection '{collection_name}' does not exist. Skipping...")
        continue
    
    collection = db[collection_name]
    
    # Count documents with quantized_embedding
    count = collection.count_documents({"quantized_embedding": {"$exists": True}})
    print(f"\n📊 {collection_name}")
    print(f"   Documents with quantized_embedding: {count:,}")
    
    if count == 0:
        print(f"   ⚠️  No quantized embeddings found. Skipping...")
        continue
    
    # Update documents to copy quantized_embedding to overview_embedding
    result = collection.update_many(
        {"quantized_embedding": {"$exists": True}},
        [{"$set": {"overview_embedding": "$quantized_embedding"}}]
    )
    
    print(f"   ✅ Updated {result.modified_count:,} documents")
    print(f"   Matched: {result.matched_count:,}")

print("\n" + "=" * 80)
print("✅ Quantized embeddings copied to overview_embedding field!")

client.close()
print("\n🔌 MongoDB connection closed")
