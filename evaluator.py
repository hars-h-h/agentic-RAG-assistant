import os
from typing import List
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

def run_evaluation(query: str, final_answer: str, retrieved_contexts: List[str]):
    if not os.environ.get("GEMINI_API_KEY"):
        print("\n[Warning] GEMINI_API_KEY not found. Skipping RAGAS evaluation.")
        return
        
    if not retrieved_contexts:
        print("\n[Warning] No contexts were retrieved. Skipping RAGAS evaluation.")
        return
        
    print("\n--- Running RAGAS Evaluation ---")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.environ.get("GEMINI_API_KEY")
    )
    eval_embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2", 
        google_api_key=os.environ.get("GEMINI_API_KEY")
    )
    
    # Support both Ragas v0.1.x and v0.2.x data formats
    data = {
        "question": [query],
        "answer": [final_answer],
        "contexts": [retrieved_contexts],
        "ground_truth": ["This is a dummy ground truth. Attention is all you need."],
        "user_input": [query],
        "response": [final_answer],
        "retrieved_contexts": [retrieved_contexts],
        "reference": ["This is a dummy ground truth. Attention is all you need."]
    }
    
    dataset = Dataset.from_dict(data)
    
    try:
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_recall],
            llm=llm,
            embeddings=eval_embeddings,
            raise_exceptions=False
        )
        print("\nScores:")
        print(result)
    except Exception as e:
        print(f"RAGAS evaluation failed: {e}")
