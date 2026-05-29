from typing import List, Dict, Any
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

class HybridSearcher:
    def __init__(self):
        print("Initializing Embedder and Cross-Encoder...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(name="rag_documents")
        
        self.chunks = []
        self.bm25 = None
        
    def add_chunks(self, new_chunks: List[Dict[str, Any]]):
        if not new_chunks:
            return
            
        start_id = len(self.chunks)
        texts = [c["text"] for c in new_chunks]
        metadatas = [c["metadata"] for c in new_chunks]
        ids = [str(i) for i in range(start_id, start_id + len(new_chunks))]
        
        print(f"Adding {len(new_chunks)} chunks to ChromaDB and BM25...")
        embeddings = self.embedder.encode(texts, show_progress_bar=True).tolist()
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=texts
        )
        
        self.chunks.extend(new_chunks)
        
        all_tokenized = [c["text"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(all_tokenized)
        
    def search(self, query: str, top_k: int = 10, rerank_top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
            
        # 1. Vector Search
        query_embedding = self.embedder.encode([query]).tolist()
        vector_results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )
        
        vector_ids = set()
        retrieved_chunks = []
        
        if vector_results['ids'] and vector_results['ids'][0]:
            for vid, doc, meta in zip(vector_results['ids'][0], vector_results['documents'][0], vector_results['metadatas'][0]):
                vector_ids.add(vid)
                retrieved_chunks.append({
                    "id": vid,
                    "text": doc,
                    "metadata": meta
                })
                
        # 2. BM25 Keyword Search
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
        
        for idx in bm25_indices:
            vid = str(idx)
            if vid not in vector_ids:
                retrieved_chunks.append({
                    "id": vid,
                    "text": self.chunks[idx]["text"],
                    "metadata": self.chunks[idx]["metadata"]
                })
                
        if not retrieved_chunks:
            return []
            
        # 3. Cross-Encoder Reranking
        pairs = [[query, chunk["text"]] for chunk in retrieved_chunks]
        scores = self.cross_encoder.predict(pairs)
        
        for chunk, score in zip(retrieved_chunks, scores):
            chunk["score"] = float(score)
            
        retrieved_chunks.sort(key=lambda x: x["score"], reverse=True)
        return retrieved_chunks[:rerank_top_k]
