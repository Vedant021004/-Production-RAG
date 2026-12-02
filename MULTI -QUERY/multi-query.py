
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

load_dotenv()

# STEP 1: Documents

documents = [

    # FASTAPI DOCUMENTS
    Document(page_content="FastAPI is a modern Python framework used to build REST APIs."),
    Document(page_content="FastAPI supports asynchronous programming using async and await."),
    Document(page_content="FastAPI automatically generates API documentation using OpenAPI and Swagger UI."),
    Document(page_content="FastAPI uses Pydantic for request validation and data serialization."),

    # BACKEND DEVELOPMENT DOCUMENTS
    Document(page_content="Backend development handles server-side logic and business operations."),
    Document(page_content="Backend developers use databases like PostgreSQL and MongoDB to store application data."),
    Document(page_content="REST APIs allow frontend applications to communicate with backend servers."),
    Document(page_content="Authentication and authorization help secure backend applications.")
]

# STEP 2: Embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 3: Vector Database

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="multi_query_demo"
)

# STEP 4: LLM

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# STEP 5: Multi Query Prompt

prompt = PromptTemplate.from_template("""
Generate 3 different versions of this question.
Return each question on a new line.

Question: {question}
""")

# STEP 6: User Question

question = "How can I build a secure, scalable and high-performance backend API using FastAPI?"

# STEP 7: Generate Queries

response = llm.invoke(
    prompt.format(question=question)
)

queries = response.content.strip().split("\n")

print("\n========== GENERATED QUERIES ==========")

for query in queries:
    print(query)

# STEP 8: Retrieve Documents

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

all_results = []

for query in queries:
    results = retriever.invoke(query)
    all_results.extend(results)

# STEP 9: Display Retrieved Documents

print("\n========== RETRIEVED DOCUMENTS ==========")

for doc in all_results:
    print(doc.page_content)

# STEP 10: Create Context

context = "\n".join(
    doc.page_content for doc in all_results
)

# STEP 11: Final Answer Prompt

final_prompt = PromptTemplate.from_template("""
You are a helpful backend development assistant.

Answer the user's question using only the given context.
If the context does not contain enough information, mention that.

Context:
{context}

Question:
{question}

Provide a clear and structured answer.
""")

# STEP 12: Generate Final Answer

final_response = llm.invoke(
    final_prompt.format(
        context=context,
        question=question
    )
)

# STEP 13: Print Final Answer

print("\n========== FINAL ANSWER ==========")

print(final_response.content)
