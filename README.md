# LM Studio Local API Demo

This repository contains Python scripts for testing a local LM Studio connection via the REST API.

## Structure

- `lm_studio_trial.py` - example request to a local LM Studio REST API endpoint.
- `Local-LLM/lm_studio_chat.py` - simple chat loop example that keeps conversation history.

## Requirements

- LM Studio is running and the API server is active at `http://127.0.0.1:{your local port}`
- The model is loaded in LM Studio, for example `google/gemma-4-e4b` or another compatible model.
- Python 3 is available on your machine.
- `requests` is installed:

```bash
python3 -m pip install requests
```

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

## Running `Local-LLM/lm_studio_chat.py`

1. Update `url` and `model` in the file.
2. Run:

```bash
python3 Local-LLM/lm_studio_chat.py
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

## Troubleshooting

- If you get a `Compute error`, make sure the model is fully loaded in LM Studio.
- If the port is different, update the `url` in the script.
- If LM Studio requires an API token, add the `Authorization: Bearer <token>` header.

## Notes

These scripts are intended for local use with LM Studio. Adjust the model name and endpoint based on your LM Studio version.
