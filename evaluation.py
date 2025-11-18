# evaluation.py
"""
Assignment 2 – Evaluation Script
Evaluates RAG performance for three chunk sizes using:
- Hit Rate
- MRR
- Precision@3
- ROUGE-L
- BLEU
- Cosine similarity (MiniLM)

Outputs:
- test_results.json
- test_results_chunksize_250.json
- test_results_chunksize_550.json
- test_results_chunksize_900.json
"""

import json
import os
from tqdm import tqdm
import numpy as np

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM

from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics.pairwise import cosine_similarity
import nltk
nltk.download('punkt')


# -------------------- Load Dataset --------------------
def load_test_dataset(path="test_dataset.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["test_questions"]

# -------------------- Build Vectorstore --------------------
def prepare_vectordb(chunk_size, overlap=50):
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    docs_all = []
    for fname in sorted(os.listdir("corpus")):
        if fname.endswith(".txt"):
            loader = TextLoader(os.path.join("corpus", fname), encoding="utf-8")
            d = loader.load()
            for x in d:
                x.metadata = {"source": fname}
            docs_all.extend(d)

    chunks = splitter.split_documents(docs_all)

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=f"chroma_db_{chunk_size}"
    )

    return vectordb


# -------------------- Metrics --------------------
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
smooth = SmoothingFunction().method1


def rouge_l(pred, ref):
    return scorer.score(ref, pred)["rougeL"].fmeasure


def bleu(pred, ref):
    return sentence_bleu([ref.split()], pred.split(), smoothing_function=smooth)


def cosine_sim(embed_model, p, r):
    v1 = embed_model.embed_documents([p])[0]
    v2 = embed_model.embed_documents([r])[0]
    return float(cosine_similarity([v1], [v2])[0][0])


def rank_and_hit(retrieved, source_sources):
    for idx, d in enumerate(retrieved, start=1):
        if d.metadata.get("source") in source_sources:
            return True, idx
    return False, None


# -------------------- Evaluate for one chunk size --------------------
def evaluate_chunk_size(chunk_size, questions):
    print(f"\nEvaluating chunk size {chunk_size}...")
    vectordb = prepare_vectordb(chunk_size)
    llm = OllamaLLM(model="mistral")
    embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    per_q_results = []
    hits, ranks = [], []
    prec_scores, rl_scores, bleu_scores, cos_scores = [], [], [], []

    for q in tqdm(questions):
        question = q["question"]
        source = q["source_documents"]
        truth = q["ground_truth"]

        # retrieve docs
        docs = vectordb.similarity_search(question, k=3)
        retrieved_sources = [d.metadata.get("source") for d in docs]

        hit, rank = rank_and_hit(docs, source)
        hits.append(1 if hit else 0)
        ranks.append(rank)

        # precision@3
        prec = sum(1 for s in retrieved_sources if s in source) / 3
        prec_scores.append(prec)

        # build context
        context = "\n\n".join([d.page_content for d in docs])
        prompt = (
            "Use the context to answer.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\nAnswer:"
        )

        # llm output
        out = llm.invoke(prompt)
        answer = out["text"].strip() if isinstance(out, dict) else str(out).strip()

        # text metrics only if answerable
        if q["answerable"]:
            rl_scores.append(rouge_l(answer, truth))
            bleu_scores.append(bleu(answer, truth))
            cos_scores.append(cosine_sim(embed_model, answer, truth))

        per_q_results.append({
            "id": q["id"],
            "question": question,
            "retrieved_sources": retrieved_sources,
            "source_documents": source,
            "answer": answer,
            "ground_truth": truth,
            "hit": hit,
            "rank": rank
        })

    # aggregated metrics
    final = {
        "per_question": per_q_results,
        "aggregates": {
            "hit_rate": float(np.mean(hits)),
            "mrr": float(np.mean([1/r if r else 0 for r in ranks])),
            "precision_at_3": float(np.mean(prec_scores)),
            "avg_rouge_l": float(np.mean(rl_scores)) if rl_scores else None,
            "avg_bleu": float(np.mean(bleu_scores)) if bleu_scores else None,
            "avg_cosine_similarity": float(np.mean(cos_scores)) if cos_scores else None
        }
    }

    return final


# -------------------- MAIN --------------------
def main():
    questions = load_test_dataset()
    chunk_sizes = [250, 550, 900]
    results = {}

    for cs in chunk_sizes:
        res = evaluate_chunk_size(cs, questions)
        results[cs] = res

        with open(f"test_results_chunksize_{cs}.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nDone! Results saved.")


if __name__ == "__main__":
    main()
