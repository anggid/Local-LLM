import requests

url = "http://localhost:{your local port}/v1/chat/completions"

data = {
    "model": "google/gemma-2-2b-it",  # must match exactly in LM Studio & compatible with your local laptop specs
    "messages": [
        {"role": "system", "content": "You answer only in rhymes."},
        {"role": "user", "content": "What is your favorite color?"}
    ]
}

response = requests.post(url, json=data)

if response.status_code != 200:
    print("Request failed:", response.status_code)
    print(response.text)
else:
    resp_json = response.json()
    print(resp_json["choices"][0]["message"]["content"])