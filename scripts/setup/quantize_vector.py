#!/usr/bin/env python3
"""
Vector Quantization Script for MongoDB
Converts high-precision vectors to quantized versions to reduce storage costs
"""

import os
import time
import numpy as np
from pymongo import MongoClient
from datetime import datetime, timezone
from typing import List, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class VectorQuantizer:
    """Quantizes vector embeddings and stores in new collection"""
    
    QUANTIZATION_METHODS = {
        'scalar_int8': 'Scalar Quantization to Int8 (75% reduction)',
        'float16': 'Half Precision Float16 (50% reduction)',
        'binary': 'Binary Quantization (96.8% reduction)',
        'scalar_int4': 'Scalar Quantization to 4-bit (87.5% reduction)'
    }
    
    def __init__(self):
        """Initialize MongoDB connection"""
        self.mongodb_url = os.getenv("IMDB_MONGODB_URI")
        self.database_name = os.getenv("IMDB_DATABASE_NAME", "sample_mflix")
        self.source_collection = os.getenv("IMDB_COLLECTION_NAME", "imdb_movies")
        self.client = None
        self.db = None
        self.connect_to_mongodb()
    
    def connect_to_mongodb(self):
        """Connect to MongoDB"""
        try:
            self.client = MongoClient(self.mongodb_url)
            self.db = self.client[self.database_name]
            self.client.admin.command('ping')
            print(f"✅ Connected to MongoDB: {self.database_name}")
        except Exception as e:
            print(f"❌ Failed to connect to MongoDB: {e}")
            raise
    
    def quantize_scalar_int8(self, vector: List[float]) -> List[int]:
        """
        Scalar Quantization: Float32 → Int8
        Maps [-1, 1] range to [-127, 127]
        """
        return np.round(np.array(vector) * 127).astype(np.int8).tolist()
    
    def quantize_float16(self, vector: List[float]) -> List[float]:
        """
        Half Precision: Float32 → Float16
        Simple type conversion with minimal accuracy loss
        """
        return np.array(vector, dtype=np.float16).tolist()
    
    def quantize_binary(self, vector: List[float]) -> List[int]:
        """
        Binary Quantization: Float32 → 1 bit per dimension
        Converts to 0 or 1 based on sign
        Packs into bytes for storage efficiency
        """
        # Convert to binary (0 or 1)
        binary = np.array([1 if x > 0 else 0 for x in vector], dtype=np.uint8)
        # Pack bits into bytes (8 bits per byte)
        packed = np.packbits(binary)
        return packed.tolist()
    
    def quantize_scalar_int4(self, vector: List[float]) -> List[int]:
        """
        4-bit Quantization: Float32 → 4-bit integers
        Maps to range [0, 15], packed 2 values per byte
        """
        # Scale to [0, 15] range
        normalized = np.array(vector)
        min_val, max_val = normalized.min(), normalized.max()
        scaled = ((normalized - min_val) / (max_val - min_val) * 15).astype(np.uint8)
        
        # Pack two 4-bit values into one byte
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
    
    def get_quantization_function(self, method: str):
        """Get the appropriate quantization function"""
        methods = {
            'scalar_int8': self.quantize_scalar_int8,
            'float16': self.quantize_float16,
            'binary': self.quantize_binary,
            'scalar_int4': self.quantize_scalar_int4
        }
        return methods.get(method)
    
    def calculate_storage_savings(self, original_dims: int, method: str) -> Dict[str, Any]:
        """Calculate storage savings for quantization method"""
        original_bytes = original_dims * 4  # float32 = 4 bytes
        
        savings = {
            'scalar_int8': original_dims * 1,  # int8 = 1 byte
            'float16': original_dims * 2,      # float16 = 2 bytes
            'binary': original_dims // 8,      # 1 bit per dim
            'scalar_int4': original_dims // 2  # 4 bits = 0.5 bytes
        }
        
        quantized_bytes = savings.get(method, original_bytes)
        reduction_pct = ((original_bytes - quantized_bytes) / original_bytes) * 100
        
        return {
            'original_bytes': original_bytes,
            'quantized_bytes': quantized_bytes,
            'reduction_percentage': reduction_pct,
            'bytes_saved': original_bytes - quantized_bytes
        }
    
    def quantize_collection(
        self, 
        method: str = 'scalar_int8',
        vector_field: str = 'overview_embedding',
        target_collection: str = None,
        batch_size: int = 100,
        sample_limit: int = None
    ):
        """
        Main function to quantize vectors in collection
        
        Args:
            method: Quantization method to use
            vector_field: Name of the vector field to quantize
            target_collection: Name of new collection (default: {source}_quantized)
            batch_size: Number of documents to process per batch
            sample_limit: Limit number of documents (None = all)
        """
        if method not in self.QUANTIZATION_METHODS:
            print(f"❌ Invalid method. Choose from: {list(self.QUANTIZATION_METHODS.keys())}")
            return
        
        print(f"\n{'='*70}")
        print(f"🔄 Vector Quantization Process")
        print(f"{'='*70}")
        print(f"Source Collection: {self.source_collection}")
        print(f"Vector Field: {vector_field}")
        print(f"Method: {method} - {self.QUANTIZATION_METHODS[method]}")
        print(f"{'='*70}\n")
        
        # Set target collection name
        if not target_collection:
            target_collection = f"{self.source_collection}_quantized_{method}"
        
        source_coll = self.db[self.source_collection]
        target_coll = self.db[target_collection]
        
        # Get quantization function
        quantize_fn = self.get_quantization_function(method)
        
        # Count total documents
        query = {vector_field: {"$exists": True}}
        total_docs = source_coll.count_documents(query)
        
        if sample_limit:
            total_docs = min(total_docs, sample_limit)
        
        print(f"📊 Total documents to process: {total_docs:,}")
        
        # Get sample to calculate storage savings
        sample_doc = source_coll.find_one(query)
        if not sample_doc or vector_field not in sample_doc:
            print(f"❌ No documents found with field '{vector_field}'")
            return
        
        vector_dims = len(sample_doc[vector_field])
        savings_info = self.calculate_storage_savings(vector_dims, method)
        
        print(f"\n💾 Storage Analysis:")
        print(f"   Vector Dimensions: {vector_dims}")
        print(f"   Original Size: {savings_info['original_bytes']:,} bytes per vector")
        print(f"   Quantized Size: {savings_info['quantized_bytes']:,} bytes per vector")
        print(f"   Reduction: {savings_info['reduction_percentage']:.2f}%")
        print(f"   Total Savings: {savings_info['bytes_saved'] * total_docs:,} bytes ({(savings_info['bytes_saved'] * total_docs / 1024 / 1024):.2f} MB)\n")
        
        # Process documents
        start_time = time.time()
        processed = 0
        batch = []
        
        cursor = source_coll.find(query).limit(sample_limit if sample_limit else 0)
        
        print("🔄 Processing documents...\n")
        
        for doc in cursor:
            try:
                # Get original vector
                original_vector = doc[vector_field]
                
                # Quantize
                quantized_vector = quantize_fn(original_vector)
                
                # Create new document without original vector
                new_doc = {k: v for k, v in doc.items() if k != vector_field}
                new_doc['quantized_embedding'] = quantized_vector
                new_doc['quantization_method'] = method
                new_doc['quantization_date'] = datetime.now(timezone.utc)
                new_doc['original_dimensions'] = vector_dims
                
                batch.append(new_doc)
                processed += 1
                
                # Insert batch
                if len(batch) >= batch_size:
                    target_coll.insert_many(batch)
                    batch = []
                    elapsed = time.time() - start_time
                    docs_per_sec = processed / elapsed if elapsed > 0 else 0
                    progress_pct = (processed / total_docs) * 100
                    print(f"  ✓ Processed {processed:,}/{total_docs:,} ({progress_pct:.1f}%) - {docs_per_sec:.0f} docs/sec")
                
            except Exception as e:
                print(f"  ⚠️  Error processing document {doc.get('_id')}: {e}")
                continue
        
        # Insert remaining batch
        if batch:
            target_coll.insert_many(batch)
        
        elapsed = time.time() - start_time
        
        print(f"\n{'='*70}")
        print(f"✅ Quantization Complete!")
        print(f"{'='*70}")
        print(f"Processed: {processed:,} documents")
        print(f"Target Collection: {target_collection}")
        print(f"Time Taken: {elapsed:.2f} seconds")
        print(f"Processing Speed: {processed / elapsed:.0f} docs/sec")
        print(f"Storage Saved: {(savings_info['bytes_saved'] * processed / 1024 / 1024):.2f} MB")
        print(f"{'='*70}\n")
        
        # Create index on quantized collection
        print("📇 Creating index on target collection...")
        target_coll.create_index([("_id", 1)])
        print("✅ Index created\n")
        
        return {
            'target_collection': target_collection,
            'processed_docs': processed,
            'time_taken': elapsed,
            'storage_saved_mb': savings_info['bytes_saved'] * processed / 1024 / 1024
        }
    
    def close_connection(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            print("🔌 MongoDB connection closed")


def main():
    """Main execution function - runs all quantization methods"""
    print("\n" + "="*70)
    print("🎯 MongoDB Vector Quantization Tool - ALL METHODS")
    print("="*70 + "\n")
    
    # Use defaults
    vector_field = "overview_embedding"
    sample_limit = None  # Process all documents
    
    print(f"Vector Field: {vector_field}")
    print(f"Document Limit: {'All documents' if not sample_limit else sample_limit}")
    print()
    
    try:
        # Initialize quantizer
        quantizer = VectorQuantizer()
        
        # Run all quantization methods
        results = []
        total_start = time.time()
        
        for method, description in VectorQuantizer.QUANTIZATION_METHODS.items():
            print(f"\n{'='*70}")
            print(f"🚀 Processing: {method}")
            print(f"{'='*70}\n")
            
            result = quantizer.quantize_collection(
                method=method,
                vector_field=vector_field,
                target_collection=None,  # Auto-generate names
                sample_limit=sample_limit
            )
            
            if result:
                results.append({
                    'method': method,
                    'description': description,
                    **result
                })
        
        # Close connection
        quantizer.close_connection()
        
        # Print summary
        total_elapsed = time.time() - total_start
        print("\n" + "="*70)
        print("📊 FINAL SUMMARY - ALL METHODS")
        print("="*70 + "\n")
        
        for res in results:
            print(f"✅ {res['method']}")
            print(f"   Collection: {res['target_collection']}")
            print(f"   Documents: {res['processed_docs']:,}")
            print(f"   Time: {res['time_taken']:.2f}s")
            print(f"   Storage Saved: {res['storage_saved_mb']:.2f} MB")
            print()
        
        print(f"⏱️  Total Time: {total_elapsed:.2f} seconds")
        print(f"💾 Total Storage Saved: {sum(r['storage_saved_mb'] for r in results):.2f} MB")
        print(f"\n🎉 All quantization methods completed successfully!\n")
        
    except KeyboardInterrupt:
        print("\n⏹️  Process interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
