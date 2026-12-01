from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import voyageai

# ==========================================
# 1. ENVIRONMENT
# ==========================================

load_dotenv()
voyage_reranker = voyageai.Client()

# ==========================================
# 2. DOCUMENT LOADING & CHUNKING
# ==========================================

loader = TextLoader("data/ml_notes.txt", encoding="utf-8")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(documents)

# ==========================================
# 3. EMBEDDING MODEL & VECTOR DB
# ==========================================

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="ml_knowledge",
    persist_directory="./chroma_db"
)

# ==========================================
# 4. RERANKER FUNCTION
# ==========================================

def re_ranke_docs(documents, query, top_k=2):
    result = voyage_reranker.rerank(
        query=query,
        documents=[d.page_content for d in documents],
        model="rerank-3",
        top_k=top_k
    )
    
    # Ranked results print karein
    for rank, r in enumerate(result.results, start=1):
        print(f"Rank #{rank} | Score: {r.relevance_score:.4f}")
        print(f"Text: {documents[r.index].page_content}\n")
        
    return [documents[r.index] for r in result.results]

# ==========================================
# 5. EXECUTION (Retrieve -> Rerank)
# ==========================================

query = "Name of the patient"

retrieved_docs = vector_store.similarity_search(query, k=10)
top_docs = re_ranke_docs(retrieved_docs, query, top_k=2)