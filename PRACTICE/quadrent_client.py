from qdrant_client import QdrantClient, models

# Bina cloud ke RAM me Qdrant chalu kiya
qdr = QdrantClient(":memory:")
COLLECTION = "test_dense"

# Yahan 'if not qdr.collection_exists...' aur 'qdr.create_collection...' likho:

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


# Check karne ke liye ki bana ya nahi:
print("Collection bana?:", qdr.collection_exists(COLLECTION))