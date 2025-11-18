# main.py - Simple, stable, short RAG system (Assignment 1)

import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM


def load_chunks(path="speech.txt"):
    """Load and split the single input document."""
    if not os.path.exists(path):
        raise FileNotFoundError("speech.txt not found.")

    loader = TextLoader(path, encoding="utf-8")
    docs = loader.load()

    splitter = CharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80
    )
    print("Loaded and chunked file.")
    return splitter.split_documents(docs)


def build_vectorstore(chunks, persist="speech_db"):
    """Create a Chroma vector database."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=persist
    )
    print("Vector DB built.")
    return vectordb


def build_prompt(context, question):
    """Simple prompt builder."""
    return (
        "Use the context below to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def answer_question(vectordb, llm, question, k=3):
    """Retrieve context and call the LLM."""
    docs = vectordb.similarity_search(question, k=k)

    # join all retrieved chunks into one context string
    context = "\n\n".join([d.page_content for d in docs])

    prompt = build_prompt(context, question)

    # LLM returns dict: {"text": "..."}
    res = llm.invoke(prompt)
    return res["text"].strip() if isinstance(res, dict) else str(res).strip()


def main():
    chunks = load_chunks()
    vectordb = build_vectorstore(chunks)
    llm = OllamaLLM(model="mistral")

    print("\n--- Ambedkar Speech Q&A (Assignment 1) ---\n")

    while True:
        q = input("Question: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        try:
            ans = answer_question(vectordb, llm, q)
            print("\nAnswer:", ans)
        except Exception as e:
            print("Error:", e)

        print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()
