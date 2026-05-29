import os
import requests
import nltk
from PyPDF2 import PdfReader
from typing import List, Dict, Any
from langchain_text_splitters import MarkdownTextSplitter

def setup_environment():
    """Ensure NLTK data is available for sentence tokenization."""
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')

def download_sample_pdf(filepath: str = "sample_paper.pdf") -> str:
    """Downloads a sample PDF (Attention Is All You Need) if it doesn't exist."""
    if not os.path.exists(filepath):
        print(f"Downloading sample PDF to {filepath}...")
        url = "https://arxiv.org/pdf/1706.03762.pdf"
        response = requests.get(url)
        with open(filepath, 'wb') as f:
            f.write(response.content)
        print("Download complete.")
    return filepath

def chunk_text_by_sentence(text: str, filename: str, page_num: int, chunk_size: int = 5, overlap: int = 1) -> List[Dict[str, Any]]:
    sentences = nltk.tokenize.sent_tokenize(text)
    chunks = []
    chunk_index = 0
    
    if len(sentences) == 0:
        return chunks
        
    step = chunk_size - overlap
    if step <= 0:
        step = 1
        
    for i in range(0, len(sentences), step):
        chunk_sentences = sentences[i:i + chunk_size]
        chunk_text = " ".join(chunk_sentences).strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": filename,
                    "page": page_num,
                    "chunk_index": chunk_index
                }
            })
            chunk_index += 1
            
    return chunks

def process_pdf(file_path: str) -> List[Dict[str, Any]]:
    reader = PdfReader(file_path)
    all_chunks = []
    filename = os.path.basename(file_path)
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            text = " ".join(text.split())
            page_chunks = chunk_text_by_sentence(text, filename, i + 1)
            all_chunks.extend(page_chunks)
            
    return all_chunks

def process_markdown(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
        
    filename = os.path.basename(file_path)
    splitter = MarkdownTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents([text])
    
    chunks = []
    for i, doc in enumerate(docs):
        chunks.append({
            "text": doc.page_content,
            "metadata": {
                "source": filename,
                "chunk_index": i
            }
        })
    return chunks

def process_directory(directory_path: str) -> List[Dict[str, Any]]:
    all_chunks = []
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Created directory: {directory_path}")
        return all_chunks
        
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if filename.lower().endswith('.pdf'):
            print(f"Processing PDF: {filename}")
            all_chunks.extend(process_pdf(file_path))
        elif filename.lower().endswith('.md'):
            print(f"Processing Markdown: {filename}")
            all_chunks.extend(process_markdown(file_path))
            
    return all_chunks
