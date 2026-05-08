# archivo: cargar_pdf.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def cargar_y_dividir(ruta_pdf: str):
    # 1. Cargar el PDF
    loader = PyPDFLoader(ruta_pdf)
    pages = loader.load()
    print(f"✅ PDF cargado: {len(pages)} páginas")

    # 2. Dividir en chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # más pequeño que con OpenAI, modelos locales tienen menos contexto
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(pages)
    print(f"✅ Dividido en {len(chunks)} fragmentos")
    return chunks

if __name__ == "__main__":
    chunks = cargar_y_dividir("mi_documento.pdf")
    print("\n--- Ejemplo de chunk ---")
    print(chunks[0].page_content)