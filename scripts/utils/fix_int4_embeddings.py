#!/usr/bin/env python3
"""
Fix int4 embeddings by extracting the data array to overview_embedding field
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

collection = db["imdb_movies_quantized_scalar_int4"]

print("🔧 Fixing int4 embeddings...")
print("=" * 80)

# Check current format
sample = collection.find_one()
if sample and "overview_embedding" in sample:
    emb = sample["overview_embedding"]
    if isinstance(emb, dict) and "data" in emb:
        print(f"✓ Found int4 embeddings in object format with 'data' field")
        print(f"  Sample data length: {len(emb['data'])}")
        
        # Update all documents to use just the data array
        result = collection.update_many(
            {"overview_embedding.data": {"$exists": True}},
            [{"$set": {"overview_embedding": "$overview_embedding.data"}}]
        )
        
        print(f"✅ Updated {result.modified_count:,} documents")
        print(f"   Extracted 'data' array to overview_embedding field")
    else:
        print("⚠️  Embeddings are already in array format")
else:
    print("❌ No embeddings found")

print("=" * 80)

client.close()
print("\n🔌 MongoDB connection closed")
