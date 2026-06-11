"""
Prototype RAG — IA et Désinformation
Utilise LangChain + Claude (claude-opus-4-8) pour répondre aux questions
sur l'IA et la désinformation à partir des documents DOCX du dossier docx/.
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from docx import Document as DocxDocument
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCX_DIR = Path("docx")
VECTOR_STORE_PATH = "vectorstore"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LOCAL_MODEL_PATH = Path("models") / EMBEDDING_MODEL
LLM_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """Tu es un assistant expert en intelligence artificielle et désinformation.
Tu réponds aux questions en te basant exclusivement sur les extraits de documents fournis ci-dessous.
Si l'information demandée n'est pas présente dans ces extraits, dis-le clairement plutôt que d'inventer.
Réponds toujours en français, de manière concise, quelques phrases max. Pas la peine de structurer ta réponse.
Après chaque réponse, cite tes sources en mettant le lien du site en haut du document sur lequel tu t'appuies.
Assure-toi bien d'avoir mis le lien complet de la source, pas juste l'URL du site.
Assure-toi aussi de l'avoir copié correctement.

Extraits de documents pertinents :
{context}"""


# ---------------------------------------------------------------------------
# Indexation
# ---------------------------------------------------------------------------

def _get_embeddings() -> HuggingFaceEmbeddings:
    if LOCAL_MODEL_PATH.exists():
        model_name = str(LOCAL_MODEL_PATH)
        extra_kwargs = {"local_files_only": True}
    else:
        model_name = EMBEDDING_MODEL
        extra_kwargs = {}
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu", **extra_kwargs},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_and_index_documents() -> Chroma:
    """Charge les DOCX, les découpe et crée le vectorstore Chroma."""
    docx_files = sorted(DOCX_DIR.glob("*.docx"))
    if not docx_files:
        print(f"[Erreur] Aucun fichier .docx trouvé dans '{DOCX_DIR}/'.")
        sys.exit(1)

    print(f"  Chargement de {len(docx_files)} documents...")
    docs = []
    for path in docx_files:
        try:
            docx = DocxDocument(str(path))
            text = "\n".join(p.text for p in docx.paragraphs if p.text.strip())
            docs.append(Document(page_content=text, metadata={"source": path.name}))
        except Exception as exc:
            print(f"  [Avertissement] Impossible de charger {path.name} : {exc}")

    if not docs:
        print("[Erreur] Aucun document n'a pu être chargé.")
        sys.exit(1)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"  {len(chunks)} chunks créés à partir de {len(docs)} documents.")

    print("  Calcul des embeddings (première fois, peut prendre quelques minutes)...")
    embeddings = _get_embeddings()
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=VECTOR_STORE_PATH)
    print(f"  Vectorstore sauvegardé dans '{VECTOR_STORE_PATH}/'.")
    return vectorstore


def load_existing_vectorstore() -> Chroma:
    """Charge un vectorstore Chroma déjà existant sur disque."""
    return Chroma(persist_directory=VECTOR_STORE_PATH, embedding_function=_get_embeddings())


# ---------------------------------------------------------------------------
# Chaîne RAG
# ---------------------------------------------------------------------------

def _format_context(docs) -> str:
    """Formate les chunks récupérés en un bloc de contexte numéroté."""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "inconnu")
        parts.append(f"[source {i} — {source}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


def build_rag_chain(vectorstore: Chroma):
    """Construit et retourne la chaîne RAG (LCEL)."""
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )

    llm = ChatAnthropic(
        model=LLM_MODEL,
        max_tokens=2048,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    chain = (
        {"context": retriever | _format_context, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# ---------------------------------------------------------------------------
# Interface CLI
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  RAG Prototype — IA & Désinformation")
    print(f"  Modèle : {LLM_MODEL}")
    print("=" * 60)

    if Path(VECTOR_STORE_PATH).exists():
        print("\n[Chargement du vectorstore existant...]")
        vectorstore = load_existing_vectorstore()
        print("  ✓ Prêt.")
    else:
        print("\n[Indexation des documents — première exécution...]")
        vectorstore = load_and_index_documents()
        print("  ✓ Indexation terminée.")

    chain = build_rag_chain(vectorstore)

    print("🤖 Bonjour, je suis Mind the Bot !")
    print("   Quelle est votre question ?")
    print("   Tapez 'quit' pour quitter. | '!reindex' pour reconstruire l'index")

    while True:
        try:
            question = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAu revoir !")
            break

        if not question:
            continue

        if question.lower() in ("quitter", "quit", "exit", "q"):
            print("Au revoir !")
            break

        if question.lower() == "!reindex":
            import shutil
            shutil.rmtree(VECTOR_STORE_PATH, ignore_errors=True)
            print("[Reconstruction de l'index...]")
            vectorstore = load_and_index_documents()
            chain = build_rag_chain(vectorstore)
            print("✓ Index reconstruit.\n")
            continue

        print("🤖 ", end="", flush=True)
        try:
            for chunk in chain.stream(question):
                print(chunk, end="", flush=True)
            print("")
        except Exception as exc:
            print(f"[Erreur] {exc}\n")


if __name__ == "__main__":
    main()
