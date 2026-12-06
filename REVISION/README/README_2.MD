# Understanding Qdrant Models — Beginner to Practical Guide

A beginner-friendly guide to understanding the `models` module in Qdrant, with Python examples and practical Hybrid RAG implementation.

---
---

## 1. What is `models` in Qdrant?

When we import Qdrant:

```python
from qdrant_client import QdrantClient, models
```

We import two things:

| Component | Purpose |
|---|---|
| `QdrantClient` | Connects to and interacts with Qdrant |
| `models` | Provides predefined classes and structures for Qdrant operations |

The `models` module contains predefined classes that help us define:

- Dense vector configurations.
- Sparse vector configurations.
- Data points.
- Vector representations.
- Search and retrieval configurations.

**Important:** `models` is a Python module, not an LLM or a database.

---

## 2. First Understand Python Classes and Objects

Before understanding Qdrant models, let's understand a normal Python class.

```python
class Student:

    def __init__(self, name, age, course):
        self.name = name
        self.age = age
        self.course = course


s1 = Student("Vedant", 20, "AI")
s2 = Student("Rahul", 21, "ML")

print(s1.name)
print(s2.name)
```

Output:

```text
Vedant
Rahul
```

### Understanding the structure

| Concept | Meaning |
|---|---|
| `Student` | Class / Blueprint |
| `s1`, `s2` | Objects |
| `__init__()` | Constructor |
| `name`, `age`, `course` | Parameters |
| `self.name` | Object attribute |

A class defines a structure, and objects are created using that structure.

**Qdrant follows a similar concept.** It provides predefined classes that we instantiate to create configurations and data structures.

---

## 3. Model 1 — VectorParams

### Problem

When storing embeddings in Qdrant, how does Qdrant know:

1. How many dimensions each vector contains?
2. Which distance metric should be used to compare vectors?

We define these details using `VectorParams`.

### Syntax

```python
models.VectorParams(
    size=768,
    distance=models.Distance.COSINE
)
```

### Understanding each parameter

| Parameter | Meaning |
|---|---|
| `size` | Number of dimensions in each vector |
| `distance` | Distance metric used for vector comparison |
| `Distance.COSINE` | Cosine distance |

### Example 1: Three-dimensional embedding

```python
from qdrant_client import models

config = models.VectorParams(
    size=3,
    distance=models.Distance.COSINE
)

print(config)
```

Suppose our embedding is:

```python
embedding = [0.12, 0.45, 0.89]
```

It contains three numbers, so its dimension is 3.

### Example 2: Real embedding model

If your embedding model returns 768 numbers:

```python
config = models.VectorParams(
    size=768,
    distance=models.Distance.COSINE
)
```

**Important:** The configured vector size must match the actual embedding dimension returned by your embedding model.

---

## 4. Model 2 — PointStruct

### Problem

We have generated embeddings, but how do we organize the data before inserting it into Qdrant?

A Qdrant point contains three important components:

1. ID
2. Vector
3. Payload

### Normal Python example

We can represent a book using a dictionary:

```python
book = {
    "id": 1,
    "vector": [0.1, 0.2, 0.3],
    "payload": {
        "text": "Python Programming"
    }
}
```

### Qdrant equivalent

```python
point = models.PointStruct(
    id=1,

    vector={
        "dense": [0.1, 0.2, 0.3]
    },

    payload={
        "text": "Python Programming"
    }
)
```

### Understanding the Point Structure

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
    └── text: "Python Programming"
```

| Component | Purpose |
|---|---|
| `id` | Unique point identifier |
| `vector` | Stores embedding or sparse vector data |
| `payload` | Stores original text and metadata |

### Why is payload important in RAG?

Qdrant uses vectors to find relevant information.

After retrieval, we can access the original text from the payload and pass it to the LLM as context.

Example:

```python
context = point.payload["text"]
```

---

## 5. Model 3 — SparseVectorParams

### Problem

In Hybrid RAG, we don't only use dense embeddings. We also use sparse retrieval, such as BM25.

Qdrant allows us to configure sparse vectors using `SparseVectorParams`.

### Syntax

```python
models.SparseVectorParams(
    modifier=models.Modifier.IDF
)
```

### Understanding the parameters

| Component | Meaning |
|---|---|
| `SparseVectorParams` | Defines sparse vector configuration |
| `Modifier.IDF` | Configures IDF modification for sparse search |

Unlike dense vectors, sparse vectors represent only non-zero values associated with selected token indices.

Example:

```python
sparse_vector = models.SparseVector(
    indices=[12, 45, 89],
    values=[0.5, 0.8, 0.3]
)
```

Here:

- `indices` represent token indices.
- `values` represent corresponding weights.

**Note:** When using Qdrant's server-side BM25 inference, you do not manually need to calculate these indices and values. Qdrant's inference mechanism processes the supplied text.

---

## 6. Model 4 — Document

Qdrant provides `models.Document` to represent text that will be processed by a configured inference model.

Example:

```python
document = models.Document(
    text="Python is used in AI",
    model="Qdrant/bm25"
)
```

In our Hybrid RAG implementation, we use this for sparse BM25 inference.

```python
vector={
    "dense": [0.1, 0.2, 0.3],

    "bm25": models.Document(
        text="Python is used in AI",
        model="Qdrant/bm25"
    )
}
```

The collection must support the relevant server-side inference mechanism.

---

## 7. Understanding All Four Models Together

| Model | Responsibility |
|---|---|
| `VectorParams` | Defines dense vector configuration |
| `PointStruct` | Defines a Qdrant point |
| `SparseVectorParams` | Defines sparse vector configuration |
| `Document` | Represents text for inference |

Each model solves a different problem.

---

## 8. Complete Practical Example — Hybrid Collection

Let's combine the concepts into one working example.

```python
from qdrant_client import QdrantClient, models

# Initialize Qdrant in RAM
qdr = QdrantClient(":memory:")

COLLECTION = "hybrid_demo"

# Create collection
qdr.create_collection(
    collection_name=COLLECTION,

    vectors_config={
        "dense": models.VectorParams(
            size=3,
            distance=models.Distance.COSINE
        )
    },

    sparse_vectors_config={
        "bm25": models.SparseVectorParams(
            modifier=models.Modifier.IDF
        )
    }
)

# Create a point
point = models.PointStruct(
    id=1,

    vector={
        "dense": [0.1, 0.2, 0.3],

        "bm25": models.Document(
            text="Python programming language",
            model="Qdrant/bm25"
        )
    },

    payload={
        "text": "Python programming language"
    }
)

# Insert point
qdr.upsert(
    collection_name=COLLECTION,
    points=[point]
)

print("Point inserted!")

print(
    qdr.count(
        collection_name=COLLECTION,
        exact=True
    ).count
)
```

Expected output:

```text
Point inserted!
1
```

Note: This example uses Qdrant's server-side BM25 inference. It requires a Qdrant server with the corresponding inference support. A local `:memory:` client does not automatically provide every server-side inference capability, so the BM25 `Document` insertion may require a supported Qdrant server.

---

## 9. How Models Fit Into Hybrid RAG

```text
                 DOCUMENT CHUNKS
                        |
                        v
                   EMBEDDINGS
                        |
                        v
                QDRANT COLLECTION
                        |
              +---------+---------+
              |                   |
              v                   v
         DENSE VECTOR         SPARSE VECTOR
         VectorParams         SparseVectorParams
              |                   |
              +---------+---------+
                        |
                        v
                  HYBRID SEARCH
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

---

## 10. Important Differences to Remember

| Concept | What it does |
|---|---|
| `QdrantClient` | Initializes the Qdrant client |
| `models` | Provides predefined Qdrant structures |
| `VectorParams` | Configures dense vectors |
| `SparseVectorParams` | Configures sparse vectors |
| `PointStruct` | Represents data to insert |
| `Document` | Represents text for inference |
| `create_collection()` | Creates a collection |
| `upsert()` | Inserts or updates points |

---

## 11. Practice Challenges

### Challenge 1 — VectorParams

Your embedding model returns 384 dimensions.

Create a vector configuration using cosine distance.

### Challenge 2 — PointStruct

Create a point with:

- ID: 10
- Dense vector: `[0.2, 0.4, 0.6]`
- Payload text: `"LangGraph agents"`

### Challenge 3 — SparseVectorParams

Create a sparse vector configuration using the IDF modifier.

### Challenge 4 — Combine Everything

Create a collection named `my_hybrid_collection` containing:

- Dense vector named `dense`
- Sparse vector named `bm25`
- Dense dimension: 384
- Distance: COSINE
- Sparse modifier: IDF

---

## Final Mental Model

Remember these three important questions:

1. **How should vectors be configured?** → `VectorParams` / `SparseVectorParams`
2. **How should data be represented before insertion?** → `PointStruct`
3. **How should text be supplied for server-side inference?** → `Document`

Once you understand these structures, reading and writing Qdrant code in Dense RAG and Hybrid RAG becomes much easier.