from google import genai
from google.genai import types
from search_engine import HybridSearcher
from typing import Tuple, List

class RagAgent:
    def __init__(self, searcher: HybridSearcher):
        self.searcher = searcher
        self.context_history = []
        self.final_answer_data = {}
        self.client = genai.Client()

    def search_knowledge_base(self, query: str) -> str:
        """
        Search the knowledge base using a hybrid search algorithm (vector + keyword) and Cross-Encoder reranking.
        Returns the top relevant chunks of text from the PDFs.
        You can call this multiple times with different queries to gather more context.
        """
        print(f"\n[Agent Tool Call] searching for: '{query}'")
        results = self.searcher.search(query)
        
        if not results:
            return "No relevant information found."
            
        formatted_results = []
        for r in results:
            meta = r["metadata"]
            self.context_history.append(r["text"]) # Save context for RAGAS evaluation
            formatted_results.append(
                f"Source: {meta['source']} (Page {meta['page']}, Chunk {meta['chunk_index']})\n"
                f"Content: {r['text']}\n"
            )
            
        return "\n---\n".join(formatted_results)

    def finalize_answer(self, answer: str, cited_sources: list[str]) -> str:
        """
        Call this tool ONLY when you have sufficient context and are ready to provide your final answer to the user's original query.
        Args:
            answer: Your comprehensive final answer to the user's query, synthesizing the context.
            cited_sources: A list of citations used (e.g., ["sample_paper.pdf Page 1 Chunk 2", ...])
        """
        print("\n[Agent Tool Call] Finalizing answer...")
        self.final_answer_data["answer"] = answer
        self.final_answer_data["citations"] = cited_sources
        return "Answer finalized successfully."

    def ask(self, user_query: str) -> Tuple[str, List[str]]:
        """
        Runs the agentic loop.
        Returns a tuple of (final_answer, context_history)
        """
        print(f"\n======================================")
        print(f"[User Query]: {user_query}")
        print(f"======================================")
        
        # Reset state for the new query
        self.context_history.clear()
        self.final_answer_data.clear()
        
        system_instruction = (
            "You are an expert multi-document research assistant. "
            "Your task is to answer the user's query using the provided knowledge base. "
            "1. Use the `search_knowledge_base` tool to find relevant information. "
            "2. If the initial search results are insufficient, you can call `search_knowledge_base` again with different queries or keywords. "
            "3. Once you have gathered sufficient information to answer the user's query comprehensively, you MUST call the `finalize_answer` tool. "
            "4. In your final answer, synthesize the information clearly and rely only on the retrieved facts. "
            "5. Provide the citations you used via the `cited_sources` argument in `finalize_answer`."
        )
        
        chat = self.client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                tools=[self.search_knowledge_base, self.finalize_answer],
                system_instruction=system_instruction,
                temperature=0.2
            )
        )
        
        # Start the conversation
        chat.send_message(user_query)
        
        # Extract the final answer
        if "answer" in self.final_answer_data:
            final_answer = self.final_answer_data["answer"]
            citations = self.final_answer_data.get("citations", [])
            print("\n--- [Final Assistant Answer] ---")
            print(final_answer)
            if citations:
                print("\nCitations:")
                for c in citations:
                    print(f" - {c}")
        else:
            print("\n[Error] The agent did not call `finalize_answer`. The last response was:")
            final_answer = chat.get_history()[-1].parts[0].text
            print(final_answer)
            
        return final_answer, list(self.context_history)
