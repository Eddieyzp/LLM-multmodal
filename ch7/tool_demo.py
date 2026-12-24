#创建了一个简单的查询天气的API
def get_weather(location = ""):
    "读者可以编写对应的天气查询API，这里我们仅仅作演示"
    if location == "ShangHai":
        return 23.0
    elif location == "TianJin":
        return 25.0
    else:
        return "未查询相关内容"
location = "ShangHai"
#注意写法格式，里面额度单引号不能少
result = eval(f"get_weather(location='{location}')")#使用eval调用字符串名称对应的函数
print("查询到的结果是：", result)

# 定义工具函数
def get_weather(function_params):
    """模拟获取天气的工具函数"""
    location = function_params[0]
    # 这里可以调用真实的天气 API
    return f"{location}的天气晴朗"



from openai import OpenAI
import json

client = OpenAI(
    api_key="sk-c646e1c201d74777b54f45c60973f4f3",
    base_url="https://api.deepseek.com",
)

def get_weather(function_params):
    return "天气晴朗"

def send_messages(messages):
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages
    )
    return response.choices[0].message

system_prompt = """
	你在运行一个“思考”，“工具调用”，“响应”循环。每次只运行一个阶段

	1.“思考”阶段：你要仔细思考用户的问题
	2.“工具调用阶段”：选择可以调用的工具，并且输出对应工具需要的参数
	3.“响应”阶段：根据工具调用返回的影响，回复用户问题。

	已有的工具如下：
	get_weather：
	e.g. get_weather:天津
	返回天津的天气情况

	Example：
	question：天津的天气怎么样？
	thought：我应该调用工具查询天津的天气情况
	Action：
	{
		"function_name":"get_weather",
		"function_params":["天津"]
	}
	调用Action的结果：“天气晴朗”
	Answer:天津的天气晴朗
"""

question = "Shanghai的天气怎么样"

messages = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": question}]

message = send_messages(messages)
response = message.content
action = response.split("Action：")[1]
action = json.loads(action)
print(f"ModelResponse:\n {action}")

# 生成调用代码
function_name = action["function_name"]
function_params = action["function_params"]
code = f"{function_name}({function_params})"
print(code)

# 使用eval对生成的代码进行计算，这里假设get_weather函数已经被定义过
result = eval(code)
print(result)


