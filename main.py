import os
from document_processor import setup_environment, download_sample_pdf, process_directory
from search_engine import HybridSearcher
from agent import RagAgent
from evaluator import run_evaluation

def main():
    if not os.environ.get("GEMINI_API_KEY"):
        print("Please set GEMINI_API_KEY environment variable.")
        exit(1)
        
    # 1. Setup and Process Documents
    setup_environment()
    
    print("Preparing document knowledge base...")
    if not os.path.exists("data"):
        os.makedirs("data")
    download_sample_pdf("data/sample_paper.pdf")
    
    print("Extracting chunks from documents...")
    chunks = process_directory("data")
    print(f"Extracted {len(chunks)} total chunks.")
    
    # 2. Initialize Search Engine
    searcher = HybridSearcher()
    searcher.add_chunks(chunks)
    
    # 3. Initialize Agent
    agent = RagAgent(searcher)
    
    # 4. Test Queries
    queries = [
        "What is the core architecture introduced in this paper? Provide details about the sub-layers.",
        "What are the specific advantages of self-attention according to the authors?"
    ]
    
    for q in queries:
        final_answer, retrieved_contexts = agent.ask(q)
        try:
            run_evaluation(q, final_answer, retrieved_contexts)
        except KeyboardInterrupt:
            print("\n[INFO] Evaluation cancelled by user. Exiting gracefully.")

if __name__ == "__main__":
    main()
