# archivo: chat.py
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Cargar vectorstore existente
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# 2. Configurar el LLM local
llm = ChatOllama(
    model="llama3.2",    # el modelo que descargaste
    temperature=0,       # 0 = respuestas más deterministas y precisas
    base_url="http://localhost:11434"
)

# 3. Prompt personalizado en español
prompt_template = """Usa el siguiente contexto para responder la pregunta en español.
Si no sabes la respuesta basándote en el contexto, di que no lo sabes.
No inventes información.

Contexto:
{context}

Pregunta: {question}

Respuesta:"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# 4. Crear cadena RAG con LCEL
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

qa_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Loop de conversación
print("🦙 Chat con tu PDF (Ollama) — escribe 'salir' para terminar\n")

while True:
    pregunta = input("Tú: ")
    if pregunta.lower() == "salir":
        break

    print("⏳ Pensando...")
    resultado = qa_chain.invoke(pregunta)
    print(f"\nAsistente: {resultado}\n")