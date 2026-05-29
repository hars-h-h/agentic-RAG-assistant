# Agentic RAG Assistant

A production-ready, highly modular Retrieval-Augmented Generation (RAG) assistant powered by the **Google Gemini API**. 

This system is designed to ingest multiple complex document types (PDFs and Markdown), process them through an advanced multi-stage hybrid search pipeline, and utilize an autonomous, tool-calling agent to synthesize high-quality answers with precise inline citations. Automated evaluation of the agent's performance is seamlessly integrated using **RAGAS**.

---

## System Architecture

The pipeline consists of four major stages:

1. **Document Ingestion & Intelligent Chunking**
   - Automatically scans the `data/` directory for raw documents.
   - Parses `.pdf` files and intelligently splits them at the sentence level using `NLTK`.
   - Parses `.md` files and chunks them contextually based on headers using LangChain's `MarkdownTextSplitter`.
2. **Hybrid Retrieval**
   - **Dense Search**: Embeds chunks using `SentenceTransformers` (`all-MiniLM-L6-v2`) and stores them in `ChromaDB` for semantic similarity search.
   - **Sparse Search**: Indexes the same chunks using `BM25` for exact-keyword matching.
3. **Cross-Encoder Reranking**
   - Fuses the results from both retrieval methods and passes them through a Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) to re-rank the context and maximize retrieval precision.
4. **Agentic Synthesis & Evaluation**
   - Uses the `gemini-2.5-flash` model equipped with tool-calling to actively search the hybrid database.
   - Synthesizes answers with citations pointing directly to the source document and page/chunk.
   - Evaluates the final response using `ragas` against three core metrics: *Faithfulness*, *Answer Relevancy*, and *Context Recall*.

---

## Project Structure

```text
rag_assistant/
├── data/                       # Drop your .pdf and .md files here
│   ├── sample_paper.pdf        # Automatically downloaded on first run
│   └── test.md                 # Sample markdown file
├── main.py                     # Entry point for the RAG pipeline
├── document_processor.py       # NLTK and Markdown chunking logic
├── search_engine.py            # ChromaDB + BM25 + Cross-Encoder hybrid search
├── agent.py                    # Gemini tool-calling loop and synthesis
├── evaluator.py                # RAGAS metrics evaluation
├── requirements.txt            # Python dependencies
└── .gitignore                  # Standard Python gitignore
```

---

## Setup & Installation

### 1. Prerequisites
- **Python 3.10+**
- A **Google Gemini API Key** (Accessible via Google AI Studio)

### 2. Environment Setup
Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/yourusername/agentic-rag-assistant.git
cd agentic-rag-assistant

# Create and activate a virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. API Key Configuration
Export your Gemini API key to your environment variables:

**Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

**Mac/Linux:**
```bash
export GEMINI_API_KEY="your_api_key_here"
```

---

## Usage

To run the assistant, place any number of `.pdf` or `.md` files into the `data/` directory and execute the main pipeline:

```bash
python main.py
```

### Execution Flow
1. The script automatically creates the `data/` directory and downloads a sample PDF if the folder is empty.
2. It aggressively chunks and indexes every document in the folder.
3. The Gemini Agent processes pre-defined sample queries, autonomously searching the knowledge base.
4. The system outputs the final answer with citations, followed by a RAGAS scorecard evaluating the AI's performance.

*(Note: Depending on your API Key's Rate Limits, the RAGAS evaluation step may take up to 60 seconds to process to avoid hitting quota restrictions).*
