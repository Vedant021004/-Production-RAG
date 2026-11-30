import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient, models

load_dotenv()

# 1. Initialized Variables
CHUNK_SIZE = 500
CHUNK_OVERLAP = 150
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM = "openai/gpt-oss-20b"
DIMENSION = 384  # all-MiniLM-L6-v2 ka exact dimension
COLLECTION = "hybrid_rag_hf"  # Naya collection name taaki purane 768 schema se clash na ho

QDRNT_URL = os.getenv("QDRANT_URL")
API = os.getenv("QDRANT_API")

if not QDRNT_URL or not API:
    raise ValueError("Error: .env file me QDRANT_URL ya QDRANT_API missing hai!")

# 2. Initialize LLM, HuggingFace Embedding & Qdrant Client
llm = ChatGroq(model=LLM)
embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

qdr = QdrantClient(
    url=QDRNT_URL,
    api_key=API
)

# 3. Load & Chunk PDF
pdf = PyMuPDFLoader(file_path=r"C:\CODE\RAG-F\doc1.pdf")
docs = pdf.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
chunks = splitter.split_documents(docs)

# 4. Create Collection on Qdrant Cloud
if not qdr.collection_exists(COLLECTION):
    qdr.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=DIMENSION,
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        }
    )

# 5. Generate Embeddings & Prepare Points
texts = [chunk.page_content for chunk in chunks]
vectors = embedding.embed_documents(texts)
print("Dimension verified:", len(vectors[0]))

points = []
for i, vect in enumerate(vectors):
    payload = {
        **chunks[i].metadata,
        "text": texts[i]
    }
    point = models.PointStruct(
        id=i,
        vector={
            "dense": vect,
            "bm25": models.Document(text=texts[i], model="Qdrant/bm25")
        },
        payload=payload
    )
    points.append(point)

qdr.upsert(collection_name=COLLECTION, points=points)
print(f"Uploaded {len(points)} chunks to Qdrant!")

# 6. Hybrid Search Function
def HybridSearch(query, k=3):
    q_vec = embedding.embed_query(query)
    records = qdr.query_points(
        collection_name=COLLECTION,
        prefetch=[
            models.Prefetch(
                query=q_vec,
                using="dense",
                limit=5
            ),
            models.Prefetch(
                query=models.Document(text=query, model="Qdrant/bm25"),
                using="bm25",
                limit=5
            )
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k,
        with_payload=True
    )
    return records.points

# 7. Ask Query & Get Response
query = input("\nASK: ")
relv_chunks = HybridSearch(query)

context = ""
for chunk in relv_chunks:
    context += chunk.payload.get("text", "") + "\n\n"

prompt = f"""
You are an assistant that answers user questions using ONLY the provided context from user documents.
If the answer is not in the context, say "I don't have enough information in the document."

Question: {query}
Context:
{context}
"""

res = llm.invoke(prompt)
print("\nAnswer:\n", res.content)

