
import os
from dotenv import load_dotenv

load_dotenv()

import voyageai

from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq

# 1. Load documents
loader = PyMuPDFLoader("C:\CODE\RAG-F\data\medical_report.pdf")
docs = loader.load()

loader = WebBaseLoader(
    "https://vector.techsimplus.com/lead"
)

web_docs = loader.load()
docs.extend(web_docs)

# 2. Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=200
)
docs = splitter.split_documents(docs)

# 3. Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Vector store and retriever
vector_store = InMemoryVectorStore.from_documents(
    documents=docs,
    embedding=embeddings
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# 5. LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# 6. Voyage client
voyage_reranker = voyageai.Client(
    api_key=os.getenv("VOYAGE_API_KEY")
)

# 7. Generate multiple queries
def generate_queries(question):

    prompt = f"""
    Generate 3 alternative search queries
    for the user's question.

    Return only queries, one per line.
    Do not answer the question.

    Question: {question}
    """

    response = llm.invoke(prompt)

    queries = [
        q.strip().lstrip("0123456789.-) ")
        for q in response.content.strip().split("\n")
        if q.strip()
    ]

    return queries


# 8. Voyage reranker
def re_rank_docs(documents, query, top_k=2):

    result = voyage_reranker.rerank(
        query=query,
        documents=[d.page_content for d in documents],
        model="rerank-3",
        top_k=top_k
    )

    return [documents[r.index] for r in result.results]


# 9. Complete RAG pipeline
def rag_pipeline(question):

    queries = [question] + generate_queries(question)

    print("Generated Queries:")
    for q in queries:
        print(q)

    # Retrieve chunks for every query
    all_docs = []
    seen = set()

    for q in queries:
        chunks = retriever.invoke(q)

        for doc in chunks:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                all_docs.append(doc)

    # Rerank retrieved chunks
    documents = re_rank_docs(
        all_docs,
        question,
        top_k=2
    )

    # Prepare context
    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    # Final answer
    prompt = f"""
    Answer using only the provided context.
    If information is missing, say you don't know.

    Question: {question}

    Context: {context}
    """

    response = llm.invoke(prompt)

    return response.content


# 10. Ask question
query = """
What is the hemoglobin value in the medical report
and what is the fee of Vector 1.0 course?
"""
answer = rag_pipeline(query)

print("\nFinal Answer:")
print(answer)
