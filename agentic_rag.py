import os
import re
import json
import pathlib
from typing import List, Tuple, Optional
from dataclasses import dataclass

import requests
import numpy as np

try:
    import faiss
except ImportError:
    raise ImportError("Install FAISS: pip install faiss-cpu")

from pypdf import PdfReader


# ======================
# CONFIG
# ======================

LOCAL_PDF = os.path.expanduser("~/Downloads/ticket_to_ride.pdf")
CHUNK_WORDS = 300
TOP_K = 3
LM_STUDIO_URL = "http://localhost:{your local port}/v1/chat/completions"
MODEL = "google/gemma-2-2b-it"

SYSTEM_PROMPT = "You are an intelligent agent that can search documents, reason, and refine answers."


# ======================
# DATA MODELS
# ======================

@dataclass
class SearchResult:
    chunk: str
    score: float


@dataclass
class AgentStep:
    action: str  # "search", "refine", "answer", "clarify"
    thought: str
    result: Optional[str] = None


# ======================
# PDF & VECTOR
# ======================

def extract_text(path: pathlib.Path) -> str:
    reader = PdfReader(str(path))
    text = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text.append(t)
    return "\n".join(text)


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


def build_index(mat):
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    return index


def retrieve(q: str, chunks: List[str], vocab: List[str], index) -> List[SearchResult]:
    q_vec = vectorize_query(q, vocab)
    scores, ids = index.search(q_vec, TOP_K)

    results = []
    for i, s in zip(ids[0], scores[0]):
        results.append(SearchResult(
            chunk=chunks[i],
            score=float(s)
        ))
    return results


# ======================
# METRICS
# ======================

def calc_relevance(results: List[SearchResult]) -> float:
    return float(np.mean([r.score for r in results])) if results else 0.0


def calc_faithfulness(answer: str, context: str) -> float:
    a = set(normalize(answer).split())
    c = set(normalize(context).split())
    return len(a & c) / len(a) if a else 0.0


# ======================
# AGENT: LLM CALLS
# ======================

def call_llm(system: str, messages: List[dict]) -> str:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            *messages,
        ],
        "temperature": 0.3,
        "max_tokens": 300,
    }

    r = requests.post(LM_STUDIO_URL, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def agent_analyze(question: str, history: List[dict]) -> str:
    """Agent decides next action: search deeper, refine query, or answer."""
    system = "You are analyzing a user's question. Respond with ONLY one action: 'search', 'refine', 'clarify', or 'answer'."
    messages = [
        *history,
        {"role": "user", "content": f"Analyze: {question}. What should we do next?"},
    ]
    return call_llm(system, messages)


def agent_refine_query(question: str, search_results: List[SearchResult], history: List[dict]) -> str:
    """Agent refines the query based on search results."""
    context = "\n".join([f"- {r.chunk[:100]}" for r in search_results])
    system = "You refine search queries to be more specific. Respond with ONLY the new query."
    messages = [
        *history,
        {"role": "user", "content": f"Based on these results:\n{context}\n\nRefine: '{question}'"},
    ]
    return call_llm(system, messages)


def agent_answer(question: str, search_results: List[SearchResult], history: List[dict]) -> str:
    """Agent generates final answer from context."""
    context = "\n".join([r.chunk for r in search_results])
    system = "Answer the user's question using ONLY the provided context."
    messages = [
        *history,
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"},
    ]
    return call_llm(system, messages)


def agent_clarify(question: str, search_results: List[SearchResult], history: List[dict]) -> str:
    """Agent asks clarifying questions if results are ambiguous."""
    context = "\n".join([f"- {r.chunk[:80]}" for r in search_results])
    system = "Ask ONE clarifying question to better understand the user's intent."
    messages = [
        *history,
        {"role": "user", "content": f"Results found:\n{context}\n\nAbout '{question}', ask one clarifying question:"},
    ]
    return call_llm(system, messages)


# ======================
# AGENT: MAIN LOOP
# ======================

class Agent:
    def __init__(self, chunks: List[str], vocab: List[str], index):
        self.chunks = chunks
        self.vocab = vocab
        self.index = index
        self.history: List[dict] = []

    def step(self, question: str) -> AgentStep:
        """Execute one agent step."""
        # Decide action
        action = agent_analyze(question, self.history).lower().strip()

        if action not in ["search", "refine", "clarify", "answer"]:
            action = "search"  # Default

        self.history.append({"role": "user", "content": question})

        if action == "search":
            results = retrieve(question, self.chunks, self.vocab, self.index)
            thought = f"Searching for: '{question}'"
            result = f"Found {len(results)} relevant chunks"

        elif action == "refine":
            results = retrieve(question, self.chunks, self.vocab, self.index)
            refined = agent_refine_query(question, results, self.history)
            thought = f"Refining query to: '{refined}'"
            results = retrieve(refined, self.chunks, self.vocab, self.index)
            result = f"Re-searched with refined query"

        elif action == "clarify":
            results = retrieve(question, self.chunks, self.vocab, self.index)
            clarification = agent_clarify(question, results, self.history)
            thought = "Asking for clarification"
            result = clarification
            self.history.append({"role": "assistant", "content": clarification})
            return AgentStep(action=action, thought=thought, result=result)

        else:  # action == "answer"
            results = retrieve(question, self.chunks, self.vocab, self.index)
            answer = agent_answer(question, results, self.history)
            thought = f"Generated answer from {len(results)} chunks"
            result = answer
            self.history.append({"role": "assistant", "content": answer})
            return AgentStep(action=action, thought=thought, result=result)

        # Continue if not answer
        return AgentStep(action=action, thought=thought, result=result)

    def run_conversation(self, question: str, max_steps: int = 3) -> Tuple[str, List[AgentStep]]:
        """Run agent until answer or max steps."""
        steps = []

        for _ in range(max_steps):
            step = self.step(question)
            steps.append(step)

            if step.action == "answer" or step.action == "clarify":
                return step.result, steps

        # Fallback: just answer
        results = retrieve(question, self.chunks, self.vocab, self.index)
        answer = agent_answer(question, results, self.history)
        self.history.append({"role": "assistant", "content": answer})
        steps.append(AgentStep(action="answer", thought="Fallback answer", result=answer))

        return answer, steps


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
    print("Agent ready. Type 'exit' to quit.\n")

    agent = Agent(chunks, vocab, index)

    while True:
        q = input("You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break

        print("\n[Agent thinking...]")
        answer, steps = agent.run_conversation(q)

        print("\nAssistant:")
        print(answer)

        print("\n--- AGENT REASONING ---")
        for i, step in enumerate(steps, 1):
            print(f"{i}. Action: {step.action}")
            print(f"   Thought: {step.thought}")
            if step.result and step.action != "answer":
                print(f"   Result: {step.result}")

        print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
