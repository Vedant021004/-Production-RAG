# Qdrant In-Memory Database — Beginner Friendly Guide

## 1. What is Qdrant?

Qdrant is a vector database used to store and search vector embeddings.

In RAG (Retrieval-Augmented Generation), Qdrant helps us:
- Store document embeddings.
- Perform similarity search.
- Retrieve relevant document chunks.
- Store metadata and original text.
- Support dense and sparse retrieval.

## 2. What does `QdrantClient(":memory:")` mean?

```python
from qdrant_client import QdrantClient

qdr = QdrantClient(":memory:")
```

This initializes a local Qdrant instance in memory (RAM).

Let's understand each part:

| Code | Meaning |
|---|---|
| `QdrantClient` | Class provided by the Qdrant library |
| `":memory:"` | Runs Qdrant in in-memory mode |
| `qdr` | Object created from the class |

**Important:** Creating a Qdrant client does not automatically create a collection.

## 3. Understand it with a normal Python example

Before understanding Qdrant, let's understand Python classes and objects.

```python
class Database:
    def __init__(self, location):
        self.location = location

    def show_location(self):
        print(self.location)


db = Database("RAM")

db.show_location()
```

Output:

```text
RAM
```

Here:
- `Database` is a class.
- `db` is an object.
- `"RAM"` is passed as an argument.
- `self.location` stores that value inside the object.

Similarly:

```python
qdr = QdrantClient(":memory:")
```

Creates a Qdrant client object configured to use in-memory storage.

## 4. What is a Collection?

A collection is a named group in Qdrant where points are stored.

Think of it like a table in a relational database.

```python
COLLECTION = "test_dense"
```

This only defines the collection name. It does NOT create the collection.

To create it:

```python
from qdrant_client import QdrantClient, models

qdr = QdrantClient(":memory:")

COLLECTION = "test_dense"

if not qdr.collection_exists(COLLECTION):

    qdr.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=768,
                distance=models.Distance.COSINE
            )
        }
    )

print(qdr.collection_exists(COLLECTION))
```

Output:

```text
True
```

### Understanding `models`

```python
from qdrant_client import models
```

`models` is a module containing predefined classes and structures provided by Qdrant.

| Code | Purpose |
|---|---|
| `models.VectorParams()` | Defines dense vector configuration |
| `size=768` | Each dense vector contains 768 dimensions |
| `models.Distance.COSINE` | Selects cosine distance |
| `models.PointStruct()` | Defines a point to insert into Qdrant |

## 5. How are embeddings stored?

Let's insert a sample vector into Qdrant.

```python
from qdrant_client import QdrantClient, models

qdr = QdrantClient(":memory:")

qdr.create_collection(
    collection_name="test",
    vectors_config={
        "dense": models.VectorParams(
            size=3,
            distance=models.Distance.COSINE
        )
    }
)

qdr.upsert(
    collection_name="test",
    points=[
        models.PointStruct(
            id=1,
            vector={"dense": [0.1, 0.2, 0.3]},
            payload={
                "text": "Python is used in AI"
            }
        )
    ]
)

print(qdr.count(collection_name="test", exact=True).count)
```

Output:

```text
1
```

### Understand the Point Structure

A Qdrant point contains three important parts:

```text
POINT
│
├── ID
│   └── 1
│
├── VECTOR
│   └── dense: [0.1, 0.2, 0.3]
│
└── PAYLOAD
    └── text: "Python is used in AI"
```

| Component | Purpose |
|---|---|
| ID | Unique identifier for the point |
| Vector | Stores embedding values |
| Payload | Stores original text and metadata |

In RAG, the payload is useful because after retrieving a vector, we can extract its original document text and send it to the LLM as context.

## 6. Different Qdrant Storage Modes

Qdrant supports different ways to run its database.

| Initialization | Storage | Common use |
|---|---|---|
| `QdrantClient(":memory:")` | RAM | Quick experiments and testing |
| `QdrantClient(path="./qdrant_data")` | Local disk | Persistent local development |
| `QdrantClient(url=..., api_key=...)` | Remote Qdrant server | Cloud and deployment |

### Important Difference

**In-memory mode:**

- Runs in RAM.
- Data is temporary.
- Data is lost when the client/process ends.

**Local persistent mode:**

- Stores data on disk.
- Data remains available after restarting the Python program.

**Cloud mode:**

- Connects to a remotely hosted Qdrant instance.
- Requires the endpoint URL and API key.

## 7. How does this fit into Hybrid RAG?

In Hybrid RAG, we use two retrieval approaches:

1. Dense Retrieval — Uses embedding vectors to find semantically similar documents.
2. Sparse Retrieval — Uses lexical matching, such as BM25, to find keyword-relevant documents.

Qdrant can store both types of vectors in the same point.

```text
                  DOCUMENT CHUNKS
                         |
                         v
                    EMBEDDINGS
                         |
                         v
                  QDRANT COLLECTION
                         |
             +-----------+-----------+
             |                       |
             v                       v
        DENSE VECTOR             SPARSE VECTOR
        (Embeddings)             (BM25)
             |                       |
             +-----------+-----------+
                         |
                         v
                  HYBRID RETRIEVAL
                         |
                         v
                    RRF FUSION
                         |
                         v
                  RELEVANT CHUNKS
                         |
                         v
                        LLM
                         |
                         v
                      ANSWER
```

## 8. Qdrant Memory vs LangGraph Memory

These two concepts have different purposes.

| LangGraph Checkpointer | Qdrant |
|---|---|
| Saves graph state checkpoints | Stores and searches vectors |
| Manages conversation threads | Retrieves relevant document chunks |
| Uses `thread_id` | Uses collection names and point IDs |
| Conversation memory | Vector database |

Example:

- LangGraph Checkpointer remembers the state of a conversation.
- Qdrant searches your 500 PDF documents for relevant information.

They can work together in the same AI application.

## 9. Key Takeaways

1. `QdrantClient(":memory:")` initializes an in-memory Qdrant client.
2. Creating a client does not create a collection.
3. `COLLECTION = "test_dense"` only stores the collection name in a Python variable.
4. `create_collection()` creates the actual collection.
5. `models.VectorParams()` defines the vector configuration.
6. `upsert()` inserts or updates points.
7. A point contains an ID, vectors and payload.
8. Qdrant can store dense and sparse vectors.
9. LangGraph Checkpointer and Qdrant solve different problems.

---

**Practice Challenge**

Try answering these questions without looking at the notes:

1. Does `COLLECTION = "test_dense"` create a collection?
2. What does `QdrantClient(":memory:")` do?
3. What is the purpose of `models.VectorParams()`?
4. Where do we store the original document text?
5. What is the difference between LangGraph Checkpointer and Qdrant?

**Goal:** Understand Qdrant's basic storage structure before implementing Dense, Sparse and Hybrid Retrieval.