import os
import requests
import shutil
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from pdfminer.high_level import extract_text as extract_pdf_text
from docx import Document
import openpyxl
import uuid

EMBED_URL = os.environ.get("EMBED_URL", "http://embeddings:80/embed")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
COLLECTION = os.environ.get("RAG_COLLECTION") or os.environ.get("QDRANT_COLLECTION", "knowledge")  # la misma que lee rag-api
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "60"))

client = QdrantClient(url=QDRANT_URL)

# Función para generar embedding
def embed(text):
    r = requests.post(
        EMBED_URL,
        json={"inputs": text},
        timeout=REQUEST_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()[0]

# Función para fragmentar el texto
def chunk_text(text, size=512, overlap=80):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+size]
        chunks.append(" ".join(chunk))
        i += size - overlap
    return chunks

# Función para extraer texto según tipo de archivo
def extract_text(path):
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in [".txt", ".md", ".py", ".js", ".java", ".cpp", ".html", ".tsx", ".xml", ".json", ".go", ".h", ".c", ".cs", ".php", ".rb", ".rs", ".sh", ".yml", ".yaml", ".css", ".scss", ".ts", ".sql", ".r", ".m", ".swift", ".kt", ".scala", ".clj", ".hs", ".lua", ".pl", ".tcl", ".vb", ".fs", ".ml", ".elm", ".dart", ".nim", ".zig", ".ex", ".exs"]:
            with open(path, encoding='utf-8', errors='ignore') as f:
                return f.read()
        elif ext == ".pdf":
            return extract_pdf_text(path)
        elif ext == ".docx":
            doc = Document(path)
            return "\n".join([p.text for p in doc.paragraphs])
        elif ext in [".xlsx", ".xlsm", ".xltx", ".xltm"]:
            wb = openpyxl.load_workbook(path, data_only=True)
            text = []
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    text.append(" ".join([str(cell) for cell in row if cell is not None]))
            return "\n".join(text)
        else:
            # Para otros tipos intentar leer como texto plano
            with open(path, encoding='utf-8', errors='ignore') as f:
                return f.read()
    except Exception as e:
        print(f"Error extrayendo {path}: {e}")
        return ""

# Función para indexar un archivo
def index_file(path):
    text = extract_text(path)
    if not text.strip():
        return False

    # Fragmentar el texto primero
    chunks = chunk_text(text)
    if not chunks:
        return False

    # Crear colección si no existe
    vector_size = None
    try:
        vector_size = len(embed(chunks[0]))
    except Exception as e:
        print(f"Error generando embedding inicial para {path}: {e}")
        return False

    try:
        client.get_collection(COLLECTION)
    except Exception:
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
    points = []

    for i, chunk in enumerate(chunks):
        try:
            vec = embed(chunk)
        except Exception as e:
            print(f"Error generando embedding de chunk {i} en {path}: {e}")
            continue
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload={
                    "text": chunk,
                    "source": path
                }
            )
        )

    if not points:
        return False

    client.upsert(
        collection_name=COLLECTION,
        points=points
    )
    return True

# Función para indexar carpeta completa
def index_folder(folder, delete_after=True, backup_folder=None):
    if backup_folder:
        os.makedirs(backup_folder, exist_ok=True)

    indexed_any = False

    for root, dirs, files in os.walk(folder):
        for f in files:
            path = os.path.join(root, f)
            print("Indexando:", path)
            success = index_file(path)
            if success and delete_after:
                indexed_any = True
                if backup_folder:
                    backup_path = os.path.join(backup_folder, os.path.relpath(path, folder))
                    os.makedirs(os.path.dirname(backup_path), exist_ok=True)
                    shutil.move(path, backup_path)
                else:
                    os.remove(path)
            elif success:
                indexed_any = True

    return indexed_any

if __name__ == "__main__":
    # Uso:
    # Indexar todos los documentos en 'rag-data' y mover los originales a 'rag-backup'
    index_folder("rag-data", delete_after=True, backup_folder="rag-backup")