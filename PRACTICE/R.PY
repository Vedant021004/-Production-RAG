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
CHUNK_OVERLAP = 100
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM = "openai/gpt-oss-20b"
QDRNT_URL = os.getenv("QDRNT_URL")
DIMENSION = 384
COLLECTION = "hybrid_rag_2"
API = os.getenv("QDRANT_API_KEY")

# 2. Create LLM, Embedding & Qdrant Client
llm = ChatGroq(model=LLM)
embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

qdr = QdrantClient(
    url=QDRNT_URL,
    api_key=API
)

# 3. Load & Split PDF
pdf = PyMuPDFLoader(file_path=r"C:\CODE\RAG-F\doc1.pdf")
docs = pdf.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
chunks = splitter.split_documents(docs)

texts = [chunk.page_content for chunk in chunks]

# 4. Generate Embeddings
vectors = embedding.embed_documents(texts)
print("Dimension to take:", len(vectors[0]))

# 5. Build Points (Dense + Sparse BM25 + Payload)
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

    

# 6. Print Sample Embedding Numbers
for i, vect in enumerate(vectors[:3]):  # Pehle 3 chunks ke numbers dikhayega
    print(f"\nChunk {i} ke total numbers:", len(vect))
    print(f"Chunk {i} ke pehle 10 numbers:", vect[:10])

# 7. Create Collection (if not exists) & Upload Points to Qdrant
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

qdr.upsert(collection_name=COLLECTION, points=points)
print(f"\nSuccess! {len(points)} points uploaded to '{COLLECTION}'.")