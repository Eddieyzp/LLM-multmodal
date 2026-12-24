from openai import OpenAI
import json

# 初始化 OpenAI 客户端
client = OpenAI(
    api_key="sk-c646e1c201d74777b54f45c60973f4f3",  # 替换为你的 API 密钥
    base_url="https://api.deepseek.com",  # DeepSeek API 的基础 URL
)

# 定义工具函数
def get_weather(function_params):
    """模拟获取天气的工具函数"""
    location = function_params[0]
    # 这里可以调用真实的天气 API
    return f"{location}的天气晴朗"

def get_stock(function_params):
    """模拟获取股票的工具函数"""
    location = function_params[0]
    # 这里可以调用真实股票价格 API
    return f"{location}的的股票价格为18.88"

# 定义工具列表
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气情况",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市名称，例如：上海",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "模拟获取股票的工具函数",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "股票名称，例如：上海证券",
                    }
                },
                "required": ["location"],
            },
        },
    }
]

# 发送消息并调用工具
def send_messages_tools(messages):
    """发送消息并调用工具"""
    response = client.chat.completions.create(
        model="deepseek-chat",  # 使用的模型
        messages=messages,  # 消息列表
        tools=tools,  # 工具列表
        tool_choice="auto",  # 让模型自动选择是否调用工具
    )
    return response.choices[0].message

# 系统提示
system_prompt = """
你是一个智能助手，能够通过“思考”、“工具调用”和“响应”三个阶段来处理用户的问题。每个阶段的任务如下：

1. **思考阶段**：你需要仔细分析用户的问题，判断是否需要调用工具来获取信息。如果需要调用工具，明确选择适合的工具并准备调用参数。
2. **工具调用阶段**：根据思考阶段的结果，选择合适的工具并生成工具调用请求。工具调用的参数需要符合工具的定义。
3. **响应阶段**：根据工具调用的返回结果，生成对用户问题的最终回答。

示例：
用户问题：天津的天气怎么样？
思考：我需要调用工具查询天津的天气情况。
工具调用：
{
    "function_name": "get_weather",
    "function_params": {"location": "天津"}
}
工具调用结果：“天津的天气晴朗”
最终回答：天津的天气晴朗。
"""

# 用户问题
question = "Shanghai的天气是什么？"

# 消息列表
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": question},
]

# 发送消息并获取模型响应
message = send_messages_tools(messages)

# 打印模型返回的原始消息
print(f"Initial Model Response: {message}")

# 检查模型是否返回了工具调用请求
if message.tool_calls:
    # 解析工具调用请求
    tool_call = message.tool_calls[0]
    function_name = tool_call.function.name
    function_params = json.loads(tool_call.function.arguments)

    # 打印工具调用信息
    print(f"Tool Call: {tool_call}")
    print(f"Function Name: {function_name}")
    print(f"Function Params: {function_params}")

    # 根据工具名称调用相应的工具
    if function_name == "get_weather":
        result = get_weather([function_params["location"]])
    elif function_name == "get_stock":
        result = get_stock([function_params["location"]])
    else:
        result = "未知工具"

    # 打印工具执行结果
    print(f"Tool Result: {result}")
