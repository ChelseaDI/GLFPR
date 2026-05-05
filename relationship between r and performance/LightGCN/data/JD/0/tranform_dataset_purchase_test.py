import pandas as pd
import os

df_purchase_train = pd.read_csv('processed_data/union_test.csv', names=['user_id', 'item_id', 'action_time', 'action_type'])

# 创建一个字典来存储每个用户的所有item_id（使用set来去重）
user_items = {}

for index, row in df_purchase_train.iterrows():
    user_id = row['user_id'] - 1  # Subtract 1 from user_id
    item_id = row['item_id'] - 1  # Subtract 1 from item_id
    if user_id not in user_items:
        user_items[user_id] = set()  # 使用set来避免重复
    user_items[user_id].add(item_id)  # 使用add方法来添加物品ID，set会自动去重

os.makedirs(f'data', exist_ok=True)

# 保存到txt文件
with open("data/test.txt", "w") as f:
    for user_id, items in user_items.items():
        # 写入格式：user_id + 空格分隔的item_id
        f.write(f"{user_id} " + " ".join(map(str, sorted(items))) + "\n")  # 可以按升序排序items以确保一致性
