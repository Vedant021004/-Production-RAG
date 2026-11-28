from langchain_core.documents import Document
import uuid

chunks = [
    Document(page_content="Operating System manages hardware and memory.", metadata={"page": 1, "source": "os_notes.pdf"}),
    Document(page_content="Deadlock occurs when four Coffman conditions hold.", metadata={"page": 5, "source": "os_notes.pdf"}),
    Document(page_content="Paging avoids external fragmentation in RAM.", metadata={"page": 12, "source": "os_notes.pdf"})
]

