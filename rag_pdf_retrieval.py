import os
import re
import pathlib
from typing import List, Tuple

import requests
import numpy as np

try:
    import faiss
except ImportError:
    raise ImportError("Install FAISS: pip install faiss-cpu")

from pypdf import PdfReader


# ======================
# CONFIG (LOCAL ONLY)
# ======================

LOCAL_PDF = os.path.expanduser("~/Downloads/ticket_to_ride.pdf")

CHUNK_WORDS = 300
TOP_K = 3

LM_STUDIO_URL = "http://localhost:{your local port}/v1/chat/completions"
MODEL = "google/gemma-2-2b-it"

SYSTEM_PROMPT = (
    "Answer ONLY using the given context. "
    "If not found, say: 'I don't know based on the document.'"
)


# ======================
# PDF
# ======================

def extract_text(path: pathlib.Path) -> str:
    reader = PdfReader(str(path))
    text = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text.append(t)
    return "\n".join(text)


# ======================
# TEXT PROCESSING
# ======================

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str) -> List[str]:
    words = text.split()
    return [
        " ".join(words[i:i + CHUNK_WORDS])
        for i in range(0, len(words), CHUNK_WORDS)
    ]


# ======================
# VECTOR (TF)
# ======================

def vectorize(chunks: List[str]) -> Tuple[List[str], np.ndarray]:
    vocab = sorted(set(normalize(" ".join(chunks)).split()))
    idx = {w: i for i, w in enumerate(vocab)}

    mat = np.zeros((len(chunks), len(vocab)), dtype=np.float32)

    for i, c in enumerate(chunks):
        for w in normalize(c).split():
            mat[i, idx[w]] += 1

        norm = np.linalg.norm(mat[i])
        if norm > 0:
            mat[i] /= norm

    return vocab, mat


def vectorize_query(q: str, vocab: List[str]) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=np.float32)
    idx = {w: i for i, w in enumerate(vocab)}

    for w in normalize(q).split():
        if w in idx:
            vec[idx[w]] += 1

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm

    return vec.reshape(1, -1)


# ======================
# FAISS
# ======================

def build_index(mat):
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    return index


def retrieve(q, chunks, vocab, index):
    q_vec = vectorize_query(q, vocab)
    scores, ids = index.search(q_vec, TOP_K)

    results = []
    for i, s in zip(ids[0], scores[0]):
        results.append({
            "chunk": chunks[i],
            "score": float(s)
        })
    return results


# ======================
# METRICS
# ======================

def context_recall(results):
    return float(np.mean([r["score"] for r in results]))


def faithfulness(answer, context):
    a = set(normalize(answer).split())
    c = set(normalize(" ".join(context)).split())

    if not a:
        return 0.0

    return len(a & c) / len(a)


def answer_relevance(q, a):
    q = set(normalize(q).split())
    a = set(normalize(a).split())

    if not q:
        return 0.0

    return len(q & a) / len(q)


# ======================
# LLM
# ======================

def ask_llm(question, context):
    context = "\n".join(context[:3])

    prompt = f"""
Context:
{context}

Question: {question}
Answer briefly:
"""

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 200,
    }

    r = requests.post(LM_STUDIO_URL, json=payload, timeout=60)
    r.raise_for_status()

    return r.json()["choices"][0]["message"]["content"].strip()


# ======================
# MAIN
# ======================

def main():
    print("Loading local PDF...")

    if not os.path.exists(LOCAL_PDF):
        print(f"File tidak ditemukan: {LOCAL_PDF}")
        return

    path = pathlib.Path(LOCAL_PDF)

    text = extract_text(path)
    chunks = chunk_text(text)

    vocab, mat = vectorize(chunks)
    index = build_index(mat)

    print(f"Indexed {len(chunks)} chunks from {path.name}\n")

    while True:
        q = input("Question (or exit): ").strip()
        if q.lower() in ["exit", "quit"]:
            break

        results = retrieve(q, chunks, vocab, index)
        context = [r["chunk"] for r in results]

        answer = ask_llm(q, context)

        print("\nAnswer:")
        print(answer)

        # ===== METRICS =====
        cr = context_recall(results)
        rel = answer_relevance(q, answer)
        faith = faithfulness(answer, context)

        print("\n--- DEBUG METRICS ---")
        print(f"Context Recall@k : {cr:.3f}")
        print(f"Answer Relevance : {rel:.3f}")
        print(f"Faithfulness     : {faith:.3f}")

        print("\nTop Chunks:")
        for i, r in enumerate(results, 1):
            print(f"{i}. score={r['score']:.3f}")

        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()