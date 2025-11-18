**AmbedkarGPT – Internship Assignment**

This repository contains the solution for the two-part assignment provided for the AI/LLM Intern role.
The work includes a RAG-based question answering system (Assignment 1) and an evaluation pipeline (Assignment 2).

**Project Structure**

```
AmbedkarGPT-Intern-Task/
│
├── main.py
├── evaluation.py
├── speech.txt
│
├── corpus/
│   ├── speech1.txt
│   ├── speech2.txt
│   ├── speech3.txt
│   ├── speech4.txt
│   ├── speech5.txt
│   └── speech6.txt
│
├── test_dataset.json
│
├── test_results.json
├── test_results_chunksize_250.json
├── test_results_chunksize_550.json
├── test_results_chunksize_900.json
│
├── results_analysis.md
├── requirements.txt
└── README.md
```

**Assignment 1 – RAG Q&A System**

What it does

Loads a speech from speech.txt

Splits it into chunks

Builds a vector database using MiniLM embeddings

Retrieves the most relevant chunks

Uses Mistral (Ollama) to answer user questions interactively

1. How to run

Install dependencies:
pip install -r requirements.txt

2. Make sure Ollama is installed and Mistral is pulled:

ollama serve 

ollama pull mistral

3. Run the program:

python3 main.py

4. Ask any question in the terminal.


**Assignment 2 – Evaluation System**

What it does

For each chunk size (250, 550, 900), the system:

Splits all 6 documents

Builds three different Chroma vector databases

Runs all 25 test questions

Generates answers using the same LLM as Assignment 1


**Computes:**

Hit Rate

MRR

Precision@3

ROUGE-L

BLEU

Cosine Similarity

Stores all results in JSON files

How to run:
python3 evaluation.py

**This will generate:**

test_results.json

test_results_chunksize_250.json

test_results_chunksize_550.json

test_results_chunksize_900.json

Analysis

A summary of findings is given in:
results_analysis.md

It includes:

Comparison of chunk sizes

Observations about retrieval and answer quality

Final recommended chunk size for this task

**Requirements**

If requirements.txt is missing anything, install manually:

pip3 install langchain langchain-community langchain-text-splitters langchain-huggingface langchain-ollama chromadb sentence-transformers nltk scikit-learn tqdm rouge-score


**Tech Stack Used**

Python

LangChain

Ollama + Mistral

ChromaDB

MiniLM Sentence Embeddings

NLTK / rouge-score / sklearn (metrics)

VS Code