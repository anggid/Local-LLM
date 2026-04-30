import requests

url = "http://localhost:{your local port}/v1/chat/completions"

# save history of conversation
messages = [
    {"role": "system", "content": "You answer only in rhymes."}
]

print("Chat dimulai (ketik 'exit' untuk keluar)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Chat selesai")
        break

    # save user question
    messages.append({"role": "user", "content": user_input})

    data = {
        "model": "google/gemma-2b-it-GGUF", # must match exactly in LM Studio & compatible with your local laptop specs
        "messages": messages,
        "max_tokens": 200
    }

    response = requests.post(url, json=data)

    if response.status_code != 200:
        print("Error:", response.status_code)
        print(response.text)
        continue

    result = response.json()
    reply = result["choices"][0]["message"]["content"]

    print("Bot:", reply)

    # save job answer
    messages.append({"role": "assistant", "content": reply})