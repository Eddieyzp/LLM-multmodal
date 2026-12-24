import ollama

url = "http://127.0.0.1:11434"
client = ollama.Client(host=url)
response = client.chat(
    model='deepseek-r1:1.5b',
    messages=[{'role': 'user', 'content': '如何解释光的折射现象？'}],
)
print(response.message.content)
