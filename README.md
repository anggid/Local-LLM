# LM Studio Local API Demo

This repository contains Python scripts for testing a local LM Studio connection via the REST API.

## Structure

- `lm_studio_trial.py` - example request to a local LM Studio REST API endpoint.
- `lm_studio_chat.py` - simple chat loop example that keeps conversation history.
- `rag_pdf_retrieval.py` - Retrieval-Augmented Generation (RAG) with PDF documents using FAISS.
- `agentic_rag.py` - Agentic RAG with multi-step reasoning and decision-making.

## RAG vs Agentic RAG

### Retrieval-Augmented Generation (RAG)
**File:** `rag_pdf_retrieval.py`

RAG is a straightforward approach to answer questions using documents:
1. **Process**: Query → Search chunks → Build context → Generate answer
2. **Characteristics**:
   - Single-pass retrieval
   - Fast and efficient
   - Answers based on initial search results
   - Minimal output (answer + debug metrics)
3. **Debug Info**: 
   - Answer relevancy (average score)
   - Answer faithfulness (word overlap between answer and context)
4. **Best for**: Direct questions, FAQ, simple fact lookups

**Metrics:**
- Context Recall: How relevant are the retrieved chunks
- Answer Relevance: How relevant the answer is to the question
- Faithfulness: How much of the answer is grounded in the context

### Agentic RAG
**File:** `agentic_rag.py`

Agentic RAG uses an agent that dynamically decides strategy:
1. **Process**: Query → Agent analyzes → Agent decides action → Execute → Return result
2. **Agent Actions**:
   - **search**: Initial search with original query
   - **refine**: Improve query based on initial results, search again
   - **clarify**: Ask follow-up questions if results are ambiguous
   - **answer**: Generate final answer from context
3. **Characteristics**:
   - Multi-step reasoning
   - Automatic query refinement
   - Interactive (can ask for clarification)
   - Transparent (shows reasoning chain)
   - Conversation history
4. **Best for**: Complex questions, multi-step reasoning, ambiguous topics, when clarification is needed

### Quick Comparison

| Aspect | RAG | Agentic RAG |
|--------|-----|-------------|
| **Speed** | Very fast | Slower (multi-step) |
| **Accuracy** | Good for direct questions | Better for complex questions |
| **Interactive** | No | Yes (clarification) |
| **Query refinement** | Manual (user input) | Automatic (agent) |
| **Reasoning** | Implicit | Explicit (shown to user) |
| **Use case** | Lookup, FAQ | Deep reasoning, multi-step |

## Requirements

- LM Studio is running and the API server is active at `http://127.0.0.1:{your local port}`
- The model is loaded in LM Studio, for example `google/gemma-4-e4b` or another compatible model.
- Python 3 is available on your machine.
- `requests` is installed:

```bash
python3 -m pip install requests
```

- For RAG/Agentic RAG: `pypdf` and `faiss-cpu` are installed:

```bash
python3 -m pip install pypdf faiss-cpu numpy
```

## Running RAG Scripts

### Quick Start - RAG (Simple & Fast)

1. Ensure PDF file exists at `~/Downloads/ticket_to_ride.pdf` or update `LOCAL_PDF` in the script.
2. Run:

```bash
python3 rag_pdf_retrieval.py
```

3. Ask your question. Example:
```
Question (or exit): What is the main topic discussed?
```

4. Get instant answer with debug metrics (relevancy, faithfulness).

### Advanced - Agentic RAG (Multi-step Reasoning)

1. Same PDF requirement.
2. Run:

```bash
python3 agentic_rag.py
```

3. Ask your question:
```
You: Explain the relationship between A and B
```

4. Agent will:
   - Analyze if it needs more information
   - Optionally refine the query
   - Ask clarifying questions if needed
   - Return answer with reasoning chain

## Running `lm_studio_trial.py`

1. Make sure the LM Studio server is running.
2. Open `lm_studio_trial.py` and adjust:
   - `url` if the port is different
   - `model` if the model name is different
   - `input` or `system_prompt`
3. Run:

```bash
python3 lm_studio_trial.py
```

## Running `lm_studio_chat.py`

1. Update `url` and `model` in the file.
2. Run:

```bash
python3 lm_studio_chat.py
```

3. Type a question and press Enter.
4. Type `exit` to stop.

## Example model configuration

Example request data for the LM Studio REST API:

```python
url = "http://localhost:8008/api/v1/chat"

data = {
    "model": "google/gemma-4-e4b",
    "system_prompt": "You answer only in rhymes.",
    "input": "What is your favorite color?"
}
```

For the OpenAI-compatible endpoint:

```python
url = "http://localhost:8008/v1/chat/completions"

data = {
    "model": "google/gemma-2-2b-it",
    "messages": [
        {"role": "system", "content": "You answer only in rhymes."},
        {"role": "user", "content": "What is your favorite color?"}
    ]
}
```

## Configuration Tips

### Tuning RAG & Agentic RAG

Edit these parameters in the scripts to customize behavior:

```python
CHUNK_WORDS = 300        # Size of each document chunk
TOP_K = 3              # Number of chunks to retrieve
LM_STUDIO_URL = "http://localhost:8008/v1/chat/completions"
MODEL = "google/gemma-2-2b-it"
```

### When to Use Which

**Use RAG (`rag_pdf_retrieval.py`) if:**
- You need fast responses
- Questions are straightforward
- You want simple, direct answers
- Low latency is critical

**Use Agentic RAG (`agentic_rag.py`) if:**
- Questions are complex or multi-step
- You need clarification sometimes
- You want transparent reasoning
- You can wait for multiple LLM calls

## Troubleshooting

- If you get a `Compute error`, make sure the model is fully loaded in LM Studio.
- If the port is different, update the `url` in the script.
- If LM Studio requires an API token, add the `Authorization: Bearer <token>` header.
- **FAISS ImportError**: Install with `python3 -m pip install faiss-cpu`
- **PDF not found**: Ensure `LOCAL_PDF` path is correct in the script
- **Agentic RAG slow**: Multi-step reasoning requires multiple LLM calls, this is expected

## Notes

These scripts are intended for local use with LM Studio. Adjust the model name and endpoint based on your LM Studio version.

### How Vector Search Works (RAG & Agentic RAG)

Both scripts use **TF (Term Frequency)** vectorization with **FAISS** for fast similarity search:

1. **Document Chunking**: Split PDF into 300-word chunks
2. **Vectorization**: Convert text → TF vector (word counts, normalized)
3. **FAISS Index**: Build fast nearest-neighbor index
4. **Query**: Convert question to vector → Search top-k similar chunks
5. **Context**: Use top-k chunks as context for LLM

This is faster than semantic embeddings but requires less memory.

### Vector Search Metrics

- **Score**: Inner product similarity (0.0 - 1.0), higher = more relevant
- **Context Recall**: Average score of retrieved chunks
- **Faithfulness**: How much of the answer comes from the context
- **Answer Relevance**: How relevant the answer is to the question
