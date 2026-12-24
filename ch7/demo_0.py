from openai import OpenAI

client = OpenAI(api_key="sk-a4a8d4832f1349aXXxxx8e75f77d7e21", base_url="https://api.deepseek.com")

response = client.chat.completions.create(
model="deepseek-chat",
messages=[
{"role": "system", "content": "You are a helpful assistant"},
{"role": "user", "content": "Hello"},
],
stream=False
)

print(response.choices[0].message.content)
