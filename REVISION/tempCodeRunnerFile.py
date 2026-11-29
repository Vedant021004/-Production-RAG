from langchain_core.documents import Document
import uuid

chunks = [
    Document(page_content="CartEye automates retail billing.", metadata={"page": 1, "source": "carteye.pdf"}),
    Document(page_content="It uses YOLOv11 and DINOv2 models.", metadata={"page": 2, "source": "carteye.pdf"}),
    Document(page_content="Developed by Team Thunder.", metadata={"page": 3, "source": "carteye.pdf"})
]




texts = ["CartEye automates retail billing.", "It uses YOLOv11 and DINOv2 models.", "Developed by Team Thunder."]
vectors = [[0.11, 0.22], [0.33, 0.44], [0.55, 0.66]]


for i, vect in enumerate(vectors):
    payload = {
        **chunks[i].metadata["page"],   # Ye 'page' aur 'source' ko khol kar bahar nikal dega
        "text": texts[i]        # Ye uske saath 'text' ko jodd dega
    }
    print(payload)
