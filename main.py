from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser


# ==========================================
# 1. ENVIRONMENT
# ==========================================

load_dotenv()


# ==========================================
# 2. DOCUMENT LOADING
# ==========================================

loader = TextLoader(
    "data/ml_notes.txt",
    encoding="utf-8"
)

documents = loader.load()


print(f"Loaded documents: {len(documents)}")


# ==========================================
# 3. TEXT CHUNKING
# ==========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"Total chunks: {len(chunks)}")


# ==========================================
# 4. EMBEDDING MODEL
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 5. VECTOR DATABASE
# ==========================================

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="ml_knowledge",
    persist_directory="./chroma_db"
)

print("Documents stored in ChromaDB successfully!")


# ==========================================
# 6. RETRIEVER
# ==========================================

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# ==========================================
# 7. LLM INITIALIZATION
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ==========================================
# 8. PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_template("""
You are an intelligent AI assistant.

Answer the user's question using ONLY
the information provided in the context.

If the answer is not available in the context,
clearly say that you don't know.

Do not make up information.

Context:
{context}

Question:
{question}

Answer:
""")


# ==========================================
# 9. DOCUMENT FORMATTER
# ==========================================

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# ==========================================
# 10. RAG CHAIN
# ==========================================

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": lambda x: x
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ==========================================
# 11. USER QUERY
# ==========================================

while True:

    query = input("\nAsk your question (or type exit): ")

    if query.lower() == "exit":
        break

    response = rag_chain.invoke(query)

    print("\n========== ANSWER ==========")

    print(response)

    print("============================")
