from openai import OpenAI
client = OpenAI(    base_url='https://api-inference.modelscope.cn/v1/',
                    api_key='Your_SDK_Token', # ModelScope Token
)
response = client.chat.completions.create(    model='deepseek-ai/DeepSeek-R1',
    messages=[
        {'role': 'system',
         'content': 'You are a helpful assistant.'},
        {'role': 'user','content': '你好'}],stream=True)

reasoning_content = ''
answer_content = ''
done_reasoning = False
for chunk in response:
    reasoning_chunk = chunk.choices[0].delta.reasoning_content
    answer_chunk = chunk.choices[0].delta.content
    if reasoning_chunk != '':
        print(reasoning_chunk, end='',flush=True)
    elif answer_chunk != '':
        if not done_reasoning:
            print("\n\n === Final Answer ===\n")
            done_reasoning = True
        print(answer_chunk, end='',flush=True)
