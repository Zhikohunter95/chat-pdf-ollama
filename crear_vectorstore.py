# archivo: crear_vectorstore.py
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from cargar_pdf import cargar_y_dividir

# 1. Cargar chunks del PDF
chunks = cargar_y_dividir("mi_documento.pdf")

# 2. Embeddings con Ollama (local, sin costo)
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",   # el modelo que descargamos antes
    base_url="http://localhost:11434"  # URL por defecto de Ollama
)

print("⏳ Generando embeddings... (puede tardar un poco)")

# 3. Guardar en ChromaDB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("✅ Base vectorial creada en ./chroma_db")

# 4. Prueba rápida
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
resultados = retriever.invoke("¿De qué trata el documento?")

print(f"\n🔍 Fragmentos más relevantes encontrados: {len(resultados)}")
for i, doc in enumerate(resultados):
    print(f"\n[{i+1}] {doc.page_content[:200]}...")