"""Read the PDF into page-tagged chunks and build the vector index. Run: python -m src.ingestion"""
from functools import lru_cache
from pypdf import PdfReader

PDF_FILE, DB_DIR, COLLECTION = "data/rbi_kyc_master.pdf", "vector_db", "kyc"
EMBED_MODEL = "all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def load_chunks(pdf_path=PDF_FILE, size=1000, overlap=200):
    chunks = []
    for page_no, page in enumerate(PdfReader(pdf_path).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        for start in range(0, len(text), size - overlap):
            chunks.append({"id": f"p{page_no}-{start}", "page": page_no, "text": text[start:start + size]})
            if start + size >= len(text):
                break
    return tuple(chunks)

@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)

def build_vector_database():
    import chromadb
    client = chromadb.PersistentClient(path=DB_DIR)
    if COLLECTION in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(COLLECTION)   # rebuild cleanly, no duplicate vectors
    store = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    chunks = load_chunks()
    store.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
              embeddings=embedder().encode([c["text"] for c in chunks]).tolist())
    print(f"Indexed {len(chunks)} chunks.")

if __name__ == "__main__":
    build_vector_database()
