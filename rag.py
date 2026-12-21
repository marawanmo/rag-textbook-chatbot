from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_store(pdf):
    pages = [Document(page_content=p.extract_text() or "", metadata={"page": i + 1})
             for i, p in enumerate(PdfReader(pdf).pages)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, emb), len(chunks)

if __name__ == "__main__":
    store, n = build_store("chapter.pdf")
    print("Chunks:", n)
    for d in store.similarity_search("What is tokenization?", k=3):
        print("\n--- Page", d.metadata["page"], "---\n", d.page_content[:200])