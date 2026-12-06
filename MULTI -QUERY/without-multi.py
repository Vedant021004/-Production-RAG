
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

load_dotenv()

# STEP 1: Documents

documents = [
    Document(page_content="FastAPI is a modern Python framework used to build REST APIs."),
    Document(page_content="FastAPI supports asynchronous programming using async and await."),
    Document(page_content="FastAPI automatically generates API documentation using OpenAPI and Swagger UI."),
    Document(page_content="FastAPI uses Pydantic for request validation and data serialization."),

    Document(page_content="Backend development handles server-side logic and business operations."),
    Document(page_content="Backend developers use PostgreSQL and MongoDB to store application data."),
    Document(page_content="REST APIs allow frontend applications to communicate with backend servers."),
    Document(page_content="Authentication and authorization help secure backend applications.")
]

# STEP 2: Embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 3: Chroma

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="normal_rag_demo"
)

# STEP 4: LLM

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# STEP 5: User Question

question = "How can I build a secure and high-performance backend API using FastAPI?"

# STEP 6: Direct Retrieval

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

results = retriever.invoke(question)

print("\nRETRIEVED DOCUMENTS:")

for doc in results:
    print(doc.page_content)

# STEP 7: Create Context

context = "\n".join(
    doc.page_content for doc in results
)

# STEP 8: Generate Final Answer

final_prompt = f"""
Answer the question using the given context.

Context:
{context}

Question:
{question}
"""

answer = llm.invoke(final_prompt)

print("\nNORMAL RAG FINAL ANSWER:")
print(answer.content)
