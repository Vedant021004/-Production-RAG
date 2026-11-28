
import os
from dotenv import load_dotenv

from rank_bm25 import BM25Okapi
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

# 1. Documents
documents = [
    "Python is a popular programming language",
    "LangGraph is used to build AI agents",
    "BM25 is a sparse retrieval algorithm",
    "RAG combines retrieval with language models",
    "Python is widely used in machine learning"
]

# 2. Tokenize documents
tokenized_docs = [
    doc.lower().split()
    for doc in documents
]

# 3. Create BM25 retriever
bm25 = BM25Okapi(tokenized_docs)

# 4. User query
query = "Python programming language"

tokenized_query = query.lower().split()

# 5. Retrieve relevant documents
scores = bm25.get_scores(tokenized_query)

top_k = 2

top_indices = sorted(
    range(len(scores)),
    key=lambda i: scores[i],
    reverse=True
)[:top_k]

retrieved_docs = [
    documents[i] for i in top_indices
]

context = "\n".join(retrieved_docs)

print("Retrieved Documents:")
print(context)

# 6. Small LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# 7. Generate answer
messages = [
    SystemMessage(
        content="Answer only using the provided context."
    ),
    HumanMessage(
        content=f"""
        Context:
        {context}

        Question:
        {query}
        """
    )
]

response = llm.invoke(messages)

print("\nFinal Answer:")
print(response.content)
