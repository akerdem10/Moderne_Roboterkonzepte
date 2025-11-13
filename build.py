from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1) PDF laden
PDF_PATH = "Angabe_MRK.pdf"   # Pfad anpassen, falls nötig
CHROMA_DIR = "chroma_db"      # Ordner für Vectorstore

def build_vectorstore():
    # --- PDF laden ---
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()  # List[Document]

    # --- Chunking ---
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,      # damit musst du später experimentieren
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)

    print(f"Anzahl Chunks: {len(chunks)}")

    # --- Embeddings ---
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # --- Vectorstore aufbauen und speichern ---
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )

    vectordb.persist()
    print("Vectorstore erstellt und gespeichert!")

if __name__ == "__main__":
    build_vectorstore()
