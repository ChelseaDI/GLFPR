import pandas as pd
import os

# 读取每个CSV文件
df_purchase_train = pd.read_csv('processed_data/union_train.csv', names=['user_id', 'item_id', 'action_time', 'action_type'])
df_purchase_valid_full = pd.read_csv('processed_data/union_valid.csv', names=['user_id', 'item_id', 'action_time', 'action_type'])


# 合并并按user_id和timestamp排序
combined_df = pd.concat([df_purchase_train, df_purchase_valid_full]).sort_values(by=["user_id", "action_time"])


# 显示结果
# print(combined_df)
combined_df.to_csv("processed_data/union_train_and_union_valid.csv", index=False,header=False)