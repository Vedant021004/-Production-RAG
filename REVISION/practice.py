# from langchain_core.documents import Document
# import uuid

# chunks = [
#     Document(page_content="Operating System manages hardware and memory.", metadata={"page": 1, "source": "os_notes.pdf"}),
#     Document(page_content="Deadlock occurs when four Coffman conditions hold.", metadata={"page": 5, "source": "os_notes.pdf"}),
#     Document(page_content="Paging avoids external fragmentation in RAM.", metadata={"page": 12, "source": "os_notes.pdf"})
# ]

# store = []

# for i in chunks:
#     data = i.page_content
#     store.append(data)
#     print(store)

# for i, doc in enumerate(chunks):
#     print("Index:", i)
#     print("Text:", doc.page_content)
#     print("Metadata:", doc.metadata)
#     print("-" * 30)

# for i in chunks:
#     print(i)
#     print(i.page_content)
#     print(i.metadata)  
#     print("-"*30)  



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



for i, vect in enumerate(vectors):
    print("index",i,vect,texts[i],chunks[i].metadata["page"])



relv_chunks = [
    {"payload": {"text": "Project Name: CartEye", "page": 1}},
    {"payload": {"text": "Team Name: Team Thunder", "page": 3}}
]

context = ""

# 2. List ke har item par loop chalaya
for chunk in relv_chunks:
    # Dictionary ke andar se "payload" nikala, phir uske andar se "text" nikala
    chunk_text = chunk["payload"]["text"]
    
    # Purane context ke peeche naya text + Enter ("\n") jodd diya
    context += chunk_text + "\n"

# 3. Final paragraph print kiya
print(context)