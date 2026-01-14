import os
from dotenv import load_dotenv
from pymongo import MongoClient
import voyageai

load_dotenv()

# Setup
voyage_client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
mongo_client = MongoClient(os.getenv("IMDB_MONGODB_URI"))
collection = mongo_client[os.getenv("IMDB_DATABASE_NAME")][os.getenv("IMDB_COLLECTION_NAME")]

def vector_search(query, limit=20):
    """Perform vector search on overview_embedding field"""
    # Generate query embedding
    result = voyage_client.embed(
        texts=[query], 
        model=os.getenv("EMBEDDING_MODEL"), 
        input_type="query"
    )
    query_embedding = result.embeddings[0]
    embed_tokens = result.total_tokens
    
    # Vector search pipeline
    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector",
                "path": "overview_embedding",
                "queryVector": query_embedding,
                "numCandidates": 50,
                "limit": limit
            }
        },
        {
            "$project": {
                "_id": 1,
                "names": 1,
                "overview": 1,
                "score": {"$meta": "vectorSearchScore"}
            }
        }
    ]
    
    results = list(collection.aggregate(pipeline))
    
    # Add original rank
    for i, doc in enumerate(results):
        doc['original_rank'] = i + 1
    
    return results, embed_tokens

def rerank_results(query, results, top_k=10):
    """Rerank results using Voyage AI rerank model"""
    if not results:
        return [], 0
    
    # Prepare documents for reranking
    documents = [doc.get('overview', '') for doc in results]
    
    # Rerank
    rerank_result = voyage_client.rerank(
        query=query,
        documents=documents,
        model="rerank-2",
        top_k=top_k
    )
    
    # Map reranked results back to original docs
    reranked = []
    for rr in rerank_result.results:
        doc = results[rr.index].copy()
        doc['rerank_score'] = rr.relevance_score
        doc['reranked_position'] = len(reranked) + 1
        reranked.append(doc)
    
    return reranked, rerank_result.total_tokens

def display_comparison(vector_results, reranked_results, embed_tokens, rerank_tokens):
    """Display side-by-side comparison of vector search and reranked results"""
    if not vector_results and not reranked_results:
        print("No results found")
        return
    
    print(f"\n{'='*120}")
    print(f"TOKEN USAGE: Vector Embedding = {embed_tokens} | Reranking = {rerank_tokens} | Total = {embed_tokens + rerank_tokens}")
    print(f"{'='*120}\n")
    
    # Display vector search results
    print(f"🔍 VECTOR SEARCH RESULTS (Top {len(vector_results)}):")
    print(f"{'-'*120}")
    for doc in vector_results:
        rank = doc['original_rank']
        print(f"{rank}. {doc.get('names', 'N/A')[:50]:<50} | Vector Score: {doc['score']:.4f}")
    
    print(f"\n{'='*120}\n")
    
    # Display reranked results
    print(f"🎯 RERANKED RESULTS (Top {len(reranked_results)}):")
    print(f"{'-'*120}")
    for doc in reranked_results:
        name = doc.get('names', 'N/A')[:50]
        original_rank = doc['original_rank']
        new_rank = doc['reranked_position']
        vector_score = doc['score']
        rerank_score = doc['rerank_score']
        
        # Calculate rank change
        rank_change = original_rank - new_rank
        if rank_change > 0:
            change_indicator = f"↑ +{rank_change}"
        elif rank_change < 0:
            change_indicator = f"↓ {rank_change}"
        else:
            change_indicator = "="
        
        print(f"{new_rank}. {name:<50} | Rerank: {rerank_score:.4f} | Vector: {vector_score:.4f} | Change: {change_indicator:>6} (was #{original_rank})")
    
    print(f"\n{'='*120}\n")
    
    # Display detailed view
    print(f"📋 DETAILED RERANKED RESULTS:")
    print(f"{'-'*120}")
    for doc in reranked_results:
        print(f"\n{doc['reranked_position']}. {doc.get('names', 'N/A')}")
        print(f"   Rerank Score: {doc['rerank_score']:.4f} | Vector Score: {doc['score']:.4f} | Original Rank: #{doc['original_rank']}")
        overview = doc.get('overview', 'N/A')
        print(f"   {overview[:250]}..." if len(overview) > 250 else f"   {overview}")
        print()

if __name__ == "__main__":
    # Example search
    query = input("Enter search query: ")
    
    # Vector search
    vector_results, embed_tokens = vector_search(query, limit=20)
    
    # Rerank
    reranked_results, rerank_tokens = rerank_results(query, vector_results, top_k=10)
    
    # Display comparison
    display_comparison(vector_results, reranked_results, embed_tokens, rerank_tokens)
