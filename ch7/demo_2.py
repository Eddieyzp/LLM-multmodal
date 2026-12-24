import json
from openai import OpenAI

client = OpenAI(
    api_key="sk-c646e1c201d74777b54f45c60973f4f3",
    base_url="https://api.deepseek.com",
)
system_prompt = """
请生成一个包含详细中国用户信息的复杂JSON，具体要求如下：
- 用户信息（user_info）：对象
  - 姓名（name）：字符串类型
  - 年龄（age）：整数类型
  - 邮箱（email）：字符串类型
  - 个人网站（website）：URL字符串类型
- 地址（address）：对象
  - 街道（street）：字符串类型
  - 城市（city）：字符串类型
  - 邮编（zip_code）：字符串类型
  - 地理位置（geo_location）：对象
    - 纬度（latitude）：浮点数类型
    - 经度（longitude）：浮点数类型
- 订单（orders）：数组，对象类型
  - 订单ID（order_id）：字符串类型
  - 日期（date）：字符串类型
  - 商品（items）：数组，对象类型
    - 商品ID（product_id）：字符串类型
    - 名称（name）：字符串类型
    - 图片链接（image_url）：URL字符串类型
    - 数量（quantity）：整数类型
    - 价格（price）：浮点数类型
- 总花费（total_spent）：浮点数类型
- 会员状态（membership_status）：字符串类型
- 优惠券（coupons）：数组，字符串类型

请严格按照以下格式返回结果：
{
  "user_info": {
    "name": "示例姓名",
    "age": 示例年龄,
    "email": "示例邮箱",
    "website": "示例个人网站URL",
  },
  "address": {
    "street": "示例街道",
    "city": "示例城市",
    "zip_code": "示例邮编",
    "geo_location": {
      "latitude": 示例纬度,
      "longitude": 示例经度
    }
  },
  "orders": [
    {
      "order_id": "示例订单ID",
      "date": "示例日期",
      "items": [
        {
          "product_id": "示例商品ID",
          "name": "示例商品名称",
          "image_url": "示例图片链接",
          "quantity": 示例数量,
          "price": 示例价格
        },
        {
          "product_id": "示例商品ID",
          "name": "示例商品名称",
          "image_url": "示例图片链接",
          "quantity": 示例数量,
          "price": 示例价格
        }
      ]
    },
    {
      "order_id": "示例订单ID",
      "date": "示例日期",
      "items": [
        {
          "product_id": "示例商品ID",
          "name": "示例商品名称",
          "image_url": "示例图片链接",
          "quantity": 示例数量,
          "price": 示例价格
        }
      ]
    }
  ],
  "total_spent": 示例总花费,
  "membership_status": "示例会员状态",
  "coupons": ["示例优惠券1", "示例优惠券2"]
}
"""
user_prompt = "给张三生成一份身份信息表格。"

messages = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}]

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=messages,
    response_format={
        'type': 'json_object'
    }
)
print(json.loads(response.choices[0].message.content))
