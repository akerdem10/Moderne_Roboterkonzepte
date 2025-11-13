# rag_query.py

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_DIR = "chroma_db"

# Gleiche Embeddings wie beim Aufbau!
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vectorstore laden
vectordb = Chroma(
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)

# Retriever erzeugen
retriever = vectordb.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},  # wie viele relevante Chunks du willst
)


def query_rag(query: str):
    """Gib einen String rein, bekomme relevante Chunks aus der PDF zurück."""
    results = retriever.get_relevant_documents(query)
    return results


if __name__ == "__main__":
    while True:
        user_query = input("\nFrage an RAG (oder 'exit'): ")
        if user_query.lower() in ("exit", "quit"):
            break

        docs = query_rag(user_query)
        print(f"\nTop {len(docs)} Treffer:\n")
        for i, doc in enumerate(docs, start=1):
            print("=" * 40)
            print(f"Treffer {i}")
            print(f"Quelle: {doc.metadata.get('source', 'unbekannt')}")
            print(doc.page_content[:800], "...")
