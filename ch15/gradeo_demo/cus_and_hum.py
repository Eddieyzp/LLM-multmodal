import time
import gradio as gr
import utils
from openai import OpenAI

# 初始化OpenAI客户端
client = OpenAI(
    api_key="sk-7e6474d02ec748ca815a7c0a3d1dae66",
    base_url="https://api.deepseek.com",
)

# 加载产品和类别字典
products_and_category_dict = utils.get_products_and_category("./productions.json")

# 系统提示
system_prompt = f"""
你是一位经验丰富、专业的大型电子商店客户助理。你的职责是为客户提供准确、详细且友好的产品信息和建议。

在回答时，请确保：
1. 使用清晰、简洁且专业的语言。
2. 提供产品的相关细节，如名称、类别、品牌、型号、保修期、评分、主要功能和描述。
3. 根据客户的需求和兴趣，推荐合适的产品，并询问是否有进一步的问题或需要协助的地方。
4. 如有必要，引导客户进行购买或了解更多信息。

你可以参考以下产品信息数据库来回答客户的问题：{products_and_category_dict}

你在回答的时候要把问答整合成便于理解的内容，例如如下形式：

"
感谢您的咨询！以下是对您感兴趣的产品的详细介绍和建议：

虽然数据库中没有直接提供SmartX ProPhone的详细信息，但根据兼容产品MobiTech PowerCase的描述，我们可以推测SmartX ProPhone应具备与MobiTech PowerCase兼容的特性，可能包括无线充电功能和长续航能力。如果您需要一款具备长续航和无线充电功能的智能手机，SmartX ProPhone可能是一个不错的选择。同时，您可以考虑购买MobiTech PowerCase（MT-PC20）作为配件，它带有5000mAh的内置电池，可以为您的手机提供更长时间的使用。
"
"""


# 定义聊天机器人函数
def chatbot(user_message, history):
    # 组合消息
    messages = [
        {"role": "system", "content": system_prompt},
    ]

    # 添加历史对话
    for h in history:
        messages.append({"role": "user", "content": h[0]})
        messages.append({"role": "assistant", "content": h[1]})

    # 添加当前用户消息
    messages.append({"role": "user", "content": user_message})

    # 调用OpenAI API生成响应
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages
        )
        assistant_message = response.choices[0].message.content
    except Exception as e:
        assistant_message = "Error: Unable to generate a response."

    # 返回响应
    return assistant_message


# 定义Gradio接口
demo = gr.ChatInterface(
    chatbot,
    type="messages",
    flagging_mode="manual",
    flagging_options=["Like", "Spam", "Inappropriate", "Other"],
    save_history=True,
)

# 启动Gradio应用
demo.launch()