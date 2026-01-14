import os
from dotenv import load_dotenv
from pymongo import MongoClient
import voyageai
from time import sleep

# Load environment variables
load_dotenv()

# Configuration
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")
MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "sample_mflix")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "movies")

# Initialize Voyage AI client
voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY)

# Initialize MongoDB client
mongo_client = MongoClient(MONGODB_URI)
db = mongo_client[DATABASE_NAME]
collection = db[COLLECTION_NAME]


def generate_embedding(text: str) -> list:
    """Generate embedding using Voyage AI voyage-3-large model (2048 dimensions)"""
    result = voyage_client.embed(
        texts=[text],
        model="voyage-3-large",
        input_type="query",
        output_dimension=2048
    )
    return result.embeddings[0]


def vector_search(query: str, query_embedding: list, limit: int = 10):
    """Perform vector search"""
    print(f"\n🔍 Running Vector Search for: '{query}'")
    
    pipeline = [
        {
            "$vectorSearch": {
                "index": "hybrid-vector-search",
                "path": "plot_embedding_voyage_3_large",
                "queryVector": query_embedding,
                "numCandidates": 100,
                "limit": limit
            }
        },
        {
            "$project": {
                "_id": 1,
                "title": 1,
                "plot": 1,
                "score": {"$meta": "vectorSearchScore"}
            }
        }
    ]
    
    results = list(collection.aggregate(pipeline))
    return results


def keyword_search(query: str, limit: int = 10):
    """Perform full-text keyword search with fuzzy matching"""
    print(f"\n🔍 Running Keyword Search (with fuzzy) for: '{query}'")
    
    pipeline = [
        {
            "$search": {
                "index": "hybrid-full-text-search",
                "compound": {
                    "should": [
                        {
                            "text": {
                                "query": query,
                                "path": "title",
                                "fuzzy": {
                                    "maxEdits": 2
                                }
                            }
                        }
                    ]
                }
            }
        },
        {
            "$limit": limit
        },
        {
            "$project": {
                "_id": 1,
                "title": 1,
                "plot": 1,
                "score": {"$meta": "searchScore"}
            }
        }
    ]
    
    results = list(collection.aggregate(pipeline))
    return results


def hybrid_search(query: str, query_embedding: list, vector_weight: float = 0.5, text_weight: float = 0.5, limit: int = 10):
    """Perform hybrid search combining vector and full-text search"""
    print(f"\n🔍 Running Hybrid Search for: '{query}'")
    
    hybrid_pipeline = [
        {
            "$rankFusion": {
                "input": {
                    "pipelines": {
                        "vectorPipeline": [
                            {
                                "$vectorSearch": {
                                    "index": "hybrid-vector-search",
                                    "path": "plot_embedding_voyage_3_large",
                                    "queryVector": query_embedding,
                                    "numCandidates": 100,
                                    "limit": 20
                                }
                            }
                        ],
                        "fullTextPipeline": [
                            {
                                "$search": {
                                    "index": "hybrid-full-text-search",
                                    "compound": {
                                        "should": [
                                            {
                                                "text": {
                                                    "query": query,
                                                    "path": "title",
                                                    "fuzzy": {
                                                        "maxEdits": 2
                                                    }
                                                }
                                            }
                                        ]
                                    }
                                }
                            },
                            {"$limit": 20}
                        ]
                    }
                },
                "combination": {
                    "weights": {
                        "vectorPipeline": vector_weight,
                        "fullTextPipeline": text_weight
                    }
                },
                "scoreDetails": True
            }
        },
        {
            "$project": {
                "_id": 1,
                "title": 1,
                "plot": 1,
                "scoreDetails": {"$meta": "scoreDetails"}
            }
        },
        {
            "$limit": limit
        }
    ]
    
    results = list(collection.aggregate(hybrid_pipeline))
    return results


def print_results(results, search_type: str):
    """Pretty print search results"""
    print(f"\n{'='*80}")
    print(f"{search_type} Results ({len(results)} documents)")
    print(f"{'='*80}\n")
    
    if not results:
        print("No results found.")
        return
    
    for idx, doc in enumerate(results, 1):
        print(f"{idx}. Title: {doc.get('title', 'N/A')}")
        print(f"   Plot: {doc.get('plot', 'N/A')[:150]}...")
        
        if 'score' in doc:
            print(f"   Score: {doc['score']:.4f}")
        
        if 'scoreDetails' in doc:
            score_details = doc['scoreDetails']
            if isinstance(score_details, dict) and 'value' in score_details:
                print(f"   Hybrid Score: {score_details['value']:.6f}")
            print(f"   Score Details: {score_details}")
        
        print()


def print_summary_table(vector_results, keyword_results, hybrid_results):
    """Print a summary table comparing all search results"""
    print("\n" + "=" * 150)
    print("SUMMARY TABLE - Comparing All Search Methods")
    print("=" * 150)
    
    # Collect all unique titles
    all_titles = {}
    
    # Add vector results
    for idx, doc in enumerate(vector_results, 1):
        title = doc.get('title', 'N/A')
        if title not in all_titles:
            all_titles[title] = {'vector_rank': None, 'vector_score': None, 
                                'keyword_rank': None, 'keyword_score': None,
                                'hybrid_rank': None, 'hybrid_score': None}
        all_titles[title]['vector_rank'] = idx
        all_titles[title]['vector_score'] = doc.get('score', 0)
    
    # Add keyword results
    for idx, doc in enumerate(keyword_results, 1):
        title = doc.get('title', 'N/A')
        if title not in all_titles:
            all_titles[title] = {'vector_rank': None, 'vector_score': None, 
                                'keyword_rank': None, 'keyword_score': None,
                                'hybrid_rank': None, 'hybrid_score': None}
        all_titles[title]['keyword_rank'] = idx
        all_titles[title]['keyword_score'] = doc.get('score', 0)
    
    # Add hybrid results
    for idx, doc in enumerate(hybrid_results, 1):
        title = doc.get('title', 'N/A')
        if title not in all_titles:
            all_titles[title] = {'vector_rank': None, 'vector_score': None, 
                                'keyword_rank': None, 'keyword_score': None,
                                'hybrid_rank': None, 'hybrid_score': None}
        all_titles[title]['hybrid_rank'] = idx
        # Extract hybrid score from scoreDetails
        score_details = doc.get('scoreDetails', {})
        # The score is in the 'value' field for rankFusion
        if isinstance(score_details, dict) and 'value' in score_details:
            all_titles[title]['hybrid_score'] = score_details['value']
        else:
            all_titles[title]['hybrid_score'] = 0
    
    # Print header
    print(f"\n{'Rank':<6} {'Title':<50} {'Vector':<12} {'Keyword':<12} {'Hybrid':<12}")
    print(f"{'':6} {'':50} {'Rank/Score':<12} {'Rank/Score':<12} {'Rank/Score':<12}")
    print("-" * 150)
    
    # Sort by hybrid rank (prioritize hybrid results)
    sorted_titles = sorted(all_titles.items(), 
                          key=lambda x: (x[1]['hybrid_rank'] if x[1]['hybrid_rank'] else 999, 
                                       x[1]['vector_rank'] if x[1]['vector_rank'] else 999))
    
    # Print rows
    for idx, (title, scores) in enumerate(sorted_titles[:15], 1):
        # Truncate title if too long
        display_title = title[:47] + "..." if len(title) > 50 else title
        
        # Format scores
        vector_str = f"{scores['vector_rank'] or '-':<4} {scores['vector_score']:.3f}" if scores['vector_score'] else "-"
        keyword_str = f"{scores['keyword_rank'] or '-':<4} {scores['keyword_score']:.3f}" if scores['keyword_score'] else "-"
        hybrid_str = f"{scores['hybrid_rank'] or '-':<4} {scores['hybrid_score']:.3f}" if scores['hybrid_score'] else "-"
        
        print(f"{idx:<6} {display_title:<50} {vector_str:<12} {keyword_str:<12} {hybrid_str:<12}")
    
    print("=" * 150)


def main():
    """Main function to run searches"""
    print("=" * 80)
    print("MongoDB Atlas Search Demo - Vector, Keyword, and Hybrid Search")
    print("=" * 80)
    
    # Get query from user
    query = input("\nEnter your search query: ").strip()
    
    if not query:
        print("❌ Query cannot be empty!")
        return
    
    try:
        # Generate embedding once
        print("\n🔄 Generating embedding...")
        query_embedding = generate_embedding(query)
        
        # Run Vector Search
        vector_results = vector_search(query, query_embedding)
        print_results(vector_results, "VECTOR SEARCH")
        
        # Run Keyword Search
        keyword_results = keyword_search(query)
        print_results(keyword_results, "KEYWORD SEARCH")
        
        # Run Hybrid Search
        hybrid_results = hybrid_search(query, query_embedding)
        print_results(hybrid_results, "HYBRID SEARCH")
        
        # Print summary table
        print_summary_table(vector_results, keyword_results, hybrid_results)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
    finally:
        mongo_client.close()


if __name__ == "__main__":
    main()
