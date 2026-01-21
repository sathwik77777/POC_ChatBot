
import os
import traceback
import chromadb
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Required SETTINGS 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENT_DIR = os.path.join(BASE_DIR, "..", "documents")
DB_DIR = os.path.join(BASE_DIR, "vectordb")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # free, fast

# Lazy singletons
_embedder = None
_collection = None


def _get_embedder():
    """Create or return sentence-transformers model."""
    global _embedder
    if _embedder is None:
        print("Loading embedding model:", EMBED_MODEL)
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def _get_collection():
    """Create or return a persistent Chroma collection."""
    global _collection
    if _collection is None:
        os.makedirs(DB_DIR, exist_ok=True)
        client = chromadb.PersistentClient(path=DB_DIR)
        _collection = client.get_or_create_collection(
            "local_rag",
            metadata={"hnsw:space": "cosine"}  # cosine distance
        )
    return _collection


def load_documents():
    """Load .pdf and .txt files into LangChain Document objects."""
    docs = []
    if not os.path.isdir(DOCUMENT_DIR):
        print(f"⚠ No such documents directory: {DOCUMENT_DIR}")
        return docs

    for fname in os.listdir(DOCUMENT_DIR):
        fpath = os.path.join(DOCUMENT_DIR, fname)
        if not os.path.isfile(fpath):
            continue

        lower = fname.lower()
        try:
            if lower.endswith(".pdf"):
                loader = PyPDFLoader(fpath)
                docs.extend(loader.load())
            elif lower.endswith(".txt"):
                loader = TextLoader(fpath, encoding="utf-8")
                docs.extend(loader.load())
        except Exception as e:
            print(f"⚠ Failed to load {fname}: {e}")
            traceback.print_exc()

    return docs


def embed_text(texts):
    """
    Return normalized embeddings (important: cosine distance thresholding expects it).
    """
    model = _get_embedder()
    return model.encode(texts, normalize_embeddings=True).tolist()


def build_vectorstore(chunk_size: int = 500, chunk_overlap: int = 100):
    """
    Ingest all documents into Chroma: load -> split -> embed -> upsert.
    Clears prior data to keep the POC deterministic.
    """
    collection = _get_collection()

    docs = load_documents()
    if not docs:
        print("⚠ No documents found to index.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"📌 Total chunks: {len(chunks)}")

    # Clear previous data — Chroma now requires one operator in 'where'
    try:
        collection.delete(where={"id": {"$ne": ""}})
    except Exception as e:
        print("⚠ Failed to clear previous collection, continuing. Error:", e)
        traceback.print_exc()

    # Add chunks; keep metadata (source file, page, etc.)
    for idx, chunk in enumerate(chunks):
        text = chunk.page_content
        meta = chunk.metadata or {}
        if "source" not in meta:
            meta["source"] = meta.get("source", "unknown")

        try:
            collection.add(
                ids=[f"chunk_{idx}"],
                documents=[text],
                embeddings=embed_text([text]),
                metadatas=[meta],
            )
        except Exception as e:
            print(f"⚠ Failed to add chunk {idx}: {e}")
            traceback.print_exc()

    print("✅ Vectorstore built successfully!")



def retrieve(query: str, top_k: int = 3):
    """
    Retrieve top-k most similar chunks.
    Always returns a dict with 'documents', 'distances', 'metadatas', 'ids',
    even if the underlying Chroma call omits some fields.
    """
    collection = _get_collection()
    q_embed = embed_text([query])[0]

    try:
        results = collection.query(
            query_embeddings=[q_embed],
            n_results=top_k,
            include=["documents", "distances", "metadatas", "ids"]
        )
    except Exception:
        # Fallback path if 'include' causes errors on your Chroma version
        results = collection.query(
            query_embeddings=[q_embed],
            n_results=top_k,
        )

    # Normalize structure (avoid None)
    documents = results.get("documents") or [[]]
    # Ensure lists-of-lists
    if not isinstance(documents, list):
        documents = [[]]
    elif documents and not isinstance(documents[0], list):
        documents = [documents]

    distances = results.get("distances")
    if distances is None:
        # Create distances shape aligned to documents
        distances = [[ ] for _ in documents]
    elif not isinstance(distances, list):
        distances = [[ ]]

    metadatas = results.get("metadatas") or [[]]
    if not isinstance(metadatas, list):
        metadatas = [[]]
    elif metadatas and not isinstance(metadatas[0], list):
        metadatas = [metadatas]

    ids = results.get("ids") or [[]]
    if not isinstance(ids, list):
        ids = [[]]
    elif ids and not isinstance(ids[0], list):
        ids = [ids]

    return {
        "documents": documents,
        "distances": distances,
        "metadatas": metadatas,
        "ids": ids,
    }
