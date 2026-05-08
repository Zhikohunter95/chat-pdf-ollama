# Chat con PDF usando Ollama

Chatbot de preguntas y respuestas sobre documentos PDF que corre **completamente local**, sin enviar datos a ninguna API externa. Utiliza Ollama como motor de LLM y embeddings, LangChain como orquestador y ChromaDB como base de datos vectorial.

## Arquitectura (RAG)

```
PDF → Chunks → Embeddings (nomic-embed-text) → ChromaDB
                                                     ↓
Pregunta del usuario → Retriever → Contexto → llama3.2 → Respuesta
```

## Requisitos previos

- Python 3.10+
- [Ollama](https://ollama.com) instalado y corriendo
- Los siguientes modelos descargados en Ollama:

```bash
ollama pull nomic-embed-text   # embeddings
ollama pull llama3.2           # chat
```

## Instalación

```bash
# Crear entorno virtual
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# Instalar dependencias
pip install -r requirements.txt
```

## Uso

### 1. Colocar el PDF

Copia tu archivo PDF en la raíz del proyecto con el nombre `mi_documento.pdf`, o modifica la ruta en los scripts.

### 2. Crear la base vectorial

Este paso procesa el PDF, genera los embeddings y los guarda en ChromaDB. Solo es necesario ejecutarlo una vez (o cada vez que cambie el PDF).

```bash
python crear_vectorstore.py
```

Verás algo como:

```
✅ PDF cargado: 42 páginas
✅ Dividido en 215 fragmentos
⏳ Generando embeddings... (puede tardar un poco)
✅ Base vectorial creada en ./chroma_db
```

### 3. Iniciar el chat

```bash
python chat.py
```

```
🦙 Chat con tu PDF (Ollama) — escribe 'salir' para terminar

Tú: ¿De qué trata el documento?
⏳ Pensando...

Asistente: El documento trata sobre...

Tú: salir
```

## Estructura del proyecto

```
chat-con-pdf-ollama/
├── cargar_pdf.py          # Carga el PDF y lo divide en chunks
├── crear_vectorstore.py   # Genera embeddings y crea la base ChromaDB
├── chat.py                # Loop de chat interactivo (RAG)
├── requirements.txt       # Dependencias del proyecto
├── mi_documento.pdf       # Tu PDF (no incluido en el repo)
└── chroma_db/             # Base vectorial persistida (generada automáticamente)
```

## Descripción de los scripts

| Script | Descripción |
|---|---|
| `cargar_pdf.py` | Carga el PDF con `PyPDFLoader` y lo divide en chunks de 500 caracteres con 50 de solapamiento |
| `crear_vectorstore.py` | Genera embeddings con `nomic-embed-text` vía Ollama y los persiste en ChromaDB |
| `chat.py` | Cadena RAG con LCEL: recupera los 3 fragmentos más relevantes y los pasa como contexto a `llama3.2` |

## Tecnologías

| Componente | Tecnología |
|---|---|
| LLM | `llama3.2` via Ollama |
| Embeddings | `nomic-embed-text` via Ollama |
| Orquestador | LangChain + LCEL |
| Vector store | ChromaDB |
| Carga de PDF | PyPDFLoader (pypdf) |
