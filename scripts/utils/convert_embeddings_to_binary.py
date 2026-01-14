#!/usr/bin/env python3
"""
Convert float embeddings from imdb_movies to binary format
"""

import os
from pymongo import MongoClient
from bson.binary import Binary, BinaryVectorDtype
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# MongoDB connection
mongodb_url = os.getenv("IMDB_MONGODB_URI")
database_name = os.getenv("IMDB_DATABASE_NAME", "movies")

client = MongoClient(mongodb_url)
db = client[database_name]

SOURCE_COLLECTION = "imdb_movies"
DESTINATION_COLLECTION = "imdb_movies_binary"
EMBEDDING_FIELD = "overview_embedding"

print("📝 Converting float embeddings to binary format...")
print("=" * 80)

source_collection = db[SOURCE_COLLECTION]
dest_collection = db[DESTINATION_COLLECTION]

# Count documents with embeddings
count = source_collection.count_documents({EMBEDDING_FIELD: {"$exists": True}})
print(f"\n📊 Source: {SOURCE_COLLECTION}")
print(f"   Destination: {DESTINATION_COLLECTION}")
print(f"   Documents with {EMBEDDING_FIELD}: {count:,}")

if count == 0:
    print(f"   ⚠️  No embeddings found. Exiting...")
    client.close()
    exit(0)

# Process documents in batches
batch_size = 100
updated_count = 0
error_count = 0

cursor = source_collection.find({EMBEDDING_FIELD: {"$exists": True}})

print(f"\n🔄 Processing documents in batches of {batch_size}...")

for doc in cursor:
    try:
        embedding = doc.get(EMBEDDING_FIELD)
        
        if not embedding or not isinstance(embedding, list):
            error_count += 1
            continue
        
        # Convert float list to binary format using MongoDB's Binary.from_vector
        # This creates a proper BSON Binary object that's compatible with vector search
        binary_data = Binary.from_vector(embedding, BinaryVectorDtype.FLOAT32)
        
        # Create new document with binary embedding
        new_doc = doc.copy()
        new_doc[EMBEDDING_FIELD] = binary_data
        
        # Insert/update in destination collection
        dest_collection.replace_one(
            {"_id": doc["_id"]},
            new_doc,
            upsert=True
        )
        
        updated_count += 1
        
        if updated_count % batch_size == 0:
            print(f"   ✅ Processed {updated_count:,} documents...")
    
    except Exception as e:
        error_count += 1
        print(f"   ❌ Error processing document {doc.get('_id')}: {str(e)}")

print("\n" + "=" * 80)
print(f"✅ Conversion complete!")
print(f"   Successfully converted: {updated_count:,} documents")
if error_count > 0:
    print(f"   Errors encountered: {error_count:,} documents")

client.close()
print("\n🔌 MongoDB connection closed")
