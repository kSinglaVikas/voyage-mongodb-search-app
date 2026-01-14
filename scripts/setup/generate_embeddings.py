import os
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne
import voyageai

load_dotenv()

# Setup
voyage_client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
mongo_client = MongoClient(os.getenv("IMDB_MONGODB_URI"))
collection = mongo_client[os.getenv("IMDB_DATABASE_NAME")][os.getenv("IMDB_COLLECTION_NAME")]

# Find documents without embeddings
docs = list(collection.find({"overview": {"$exists": True}, "overview_embedding": {"$exists": False}}))
print(f"Found {len(docs)} documents to process")

if not docs:
    print("No documents to process")
else:
    batch_size = 1000
    total_processed = 0
    
    for i in range(0, len(docs), batch_size):
        batch_docs = docs[i:i + batch_size]
        batch_texts = [doc["overview"] for doc in batch_docs]
        
        # Generate embeddings for batch
        result = voyage_client.embed(texts=batch_texts, model=os.getenv("EMBEDDING_MODEL"), input_type="document")
        
        # Bulk update
        operations = [
            UpdateOne({"_id": doc["_id"]}, {"$set": {"overview_embedding": embedding}})
            for doc, embedding in zip(batch_docs, result.embeddings)
        ]
        
        collection.bulk_write(operations)
        total_processed += len(operations)
        print(f"Processed {total_processed}/{len(docs)} documents")
    
    print(f"Done! Processed {total_processed} documents")
