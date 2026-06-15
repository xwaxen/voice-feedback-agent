from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os

PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL = "mxbai-embed-large"
FAQ_FILE = "faqs.txt"
USE_GPU_EMBEDDINGS = True

embedding_kwargs = {"model": EMBEDDING_MODEL}
if not USE_GPU_EMBEDDINGS:
    embedding_kwargs["num_gpu"] = 0

embeddings = OllamaEmbeddings(**embedding_kwargs)

def robust_faq_parser(faq_text):
    faq_pairs = []
    lines = faq_text.strip().split('\n')
    
    current_q = ""
    current_a = ""
    in_answer = False
    
    for line in lines:
        line = line.strip()
        
        if line.startswith('Q:'):
            if current_q and current_a:
                faq_pairs.append((current_q, current_a.strip()))
            
            current_q = line[2:].strip()
            current_a = ""
            in_answer = False
            
        elif line.startswith('A:'):
            current_a = line[2:].strip()
            in_answer = True
            
        elif in_answer and line:
            current_a += " " + line
    
    if current_q and current_a:
        faq_pairs.append((current_q, current_a.strip()))
    
    return faq_pairs

def create_documents_from_faqs(faq_pairs):
    documents = []
    
    for i, (question, answer) in enumerate(faq_pairs):
        content = f"Question: {question}\nAnswer: {answer}"
        
        doc = Document(
            page_content=content,
            metadata={
                "id": i,
                "question": question,
                "answer": answer,
                "type": "faq",
                "char_count": len(content),
                "word_count": len(content.split())
            }
        )
        documents.append(doc)
    
    return documents

def initialize_vector_store():
    try:
        if os.path.exists(PERSIST_DIR):
            vectorstore = Chroma(
                persist_directory=PERSIST_DIR,
                embedding_function=embeddings
            )
            return vectorstore, False
        else:
            # Read and parse FAQ file
            try:
                with open(FAQ_FILE, "r", encoding="utf-8") as f:
                    faq_text = f.read()
            except FileNotFoundError:
                raise FileNotFoundError(f"FAQ file '{FAQ_FILE}' not found.")
            
            # Parse FAQs
            faq_pairs = robust_faq_parser(faq_text)
            documents = create_documents_from_faqs(faq_pairs)
            
            # Create vector store with persistence
            vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=embeddings,
                persist_directory=PERSIST_DIR
            )
            return vectorstore, True
    except Exception as e:
        print(f"Error initializing vector store: {e}")
        raise

def search_faqs(query, k=5, return_scores=True):
    try:
        if return_scores:
            return vectorstore.similarity_search_with_score(query, k=k)
        else:
            return vectorstore.similarity_search(query, k=k)
    except Exception as e:
        return []

try:
    vectorstore, was_created = initialize_vector_store()
except Exception as e:
    vectorstore = None