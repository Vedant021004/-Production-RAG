
import os
from dotenv import load_dotenv

# Document Loader
from langchain_community.document_loaders import PyPDFLoader

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Hugging Face Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# ChromaDB
from langchain_chroma import Chroma

# Groq LLM
from langchain_groq import ChatGroq

# Prompt
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


# 1. Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

print("PDF Loaded:", len(documents), "pages")


# 2. Split Documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print("Total Chunks:", len(chunks))


# 3. Hugging Face Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 4. Store Vectors in ChromaDB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="simple_rag",
    persist_directory="./chroma_db"
)

print("Data stored in ChromaDB!")


# 5. Create Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# 6. Setup Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# 7. Create Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the provided context.

If the answer is not present in the context,
say you don't know.

Context:
{context}

Question:
{question}

Answer:
""")


# 8. Ask Questions
while True:

    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    # Retrieve relevant chunks
    retrieved_docs = retriever.invoke(query)

    # Combine context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Prepare prompt
    formatted_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Generate answer
    response = llm.invoke(formatted_prompt)

    print("\nAnswer:")
    print(response.content)

    print("\nSources:")
    for doc in retrieved_docs:
        print("Page:", doc.metadata.get("page", "Unknown"))
