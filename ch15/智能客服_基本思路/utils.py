import json


def get_products_and_category(products_json_path):
    # 打开并读取 JSON 文件
    with open(products_json_path, 'r', encoding='utf-8') as file:
        products_data = json.load(file)
    return products_data


# 示例用法
if __name__ == "__main__":
    # 假设 JSON 数据保存在 'products.json' 文件中
    products_json_path = './productions.json'
    categorized_products = get_products_and_category(products_json_path)

    for line in categorized_products:
        print(line)