import pandas as pd
import numpy as np
import os
'''
对于多行为多目标模型：
union_train: 用于训练
union_valid: 用于使用测试集时填补训练集空缺序列
~_valid_full: 各种单个行为的验证集，需要只保留每个用户的第一个~_valid
~_test_full: 各种单个行为的测试集，需要只保留每个用户的第一个~_test
训练时：union_train
验证时：union_train、~_valid
测试时：union_train+union_valid、~_test
'''

if __name__ == '__main__':
    os.makedirs(f'processed_data', exist_ok=True)
    df_train = pd.read_csv('split_data/JD_train.csv')
    df_valid = pd.read_csv('split_data/JD_valid.csv')
    df_test = pd.read_csv('split_data/JD_test.csv')

    # delete cart data
    df_train = df_train[df_train['action_type'] != 4]
    df_valid = df_valid[df_valid['action_type'] != 4]
    df_test = df_test[df_test['action_type'] != 4]

    beh_set = ['click', 'comment', 'favourite', 'purchase']

# train data
    # single behavior
    df_train_click = df_train[df_train['action_type'] == 3]
    df_train_comment = df_train[df_train['action_type'] == 1]
    df_train_favourite = df_train[df_train['action_type'] == 2]
    df_train_purchase = df_train[df_train['action_type'] == 0]
    
    df_train_click = df_train_click[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_train_click.to_csv('processed_data/click_train.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_train_comment = df_train_comment[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_train_comment.to_csv('processed_data/comment_train.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_train_favourite = df_train_favourite[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_train_favourite.to_csv('processed_data/favourite_train.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_train_purchase = df_train_purchase[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_train_purchase.to_csv('processed_data/purchase_train.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    # union
    df_train_union = df_train[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_train_union.to_csv('processed_data/union_train.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

# valid data
    # single behavior
    df_valid_click = df_valid[df_valid['action_type'] == 3]
    df_valid_comment = df_valid[df_valid['action_type'] == 1]
    df_valid_favourite = df_valid[df_valid['action_type'] == 2]
    df_valid_purchase = df_valid[df_valid['action_type'] == 0]

    df_valid_click = df_valid_click[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_valid_click.to_csv('processed_data/click_valid_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_valid_comment = df_valid_comment[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_valid_comment.to_csv('processed_data/comment_valid_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_valid_favourite = df_valid_favourite[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_valid_favourite.to_csv('processed_data/favourite_valid_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_valid_purchase = df_valid_purchase[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_valid_purchase.to_csv('processed_data/purchase_valid_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    # only keep the 1st item in every user valid seq
    df_valid_set = [df_valid_click, df_valid_comment, df_valid_favourite, df_valid_purchase]  #
    for beh,df_valid_full in zip(beh_set, df_valid_set):
        iid_valid_dict = df_valid_full.groupby('user_id')['item_id'].apply(list).to_dict()
        time_valid_dict = df_valid_full.groupby('user_id')['action_time'].apply(list).to_dict()
        act_valid_dict = df_valid_full.groupby('user_id')['action_type'].apply(list).to_dict()

        new_valid_dict = {}
        for key in iid_valid_dict:
            new_valid_dict[key] = [key,iid_valid_dict[key][0],time_valid_dict[key][0],act_valid_dict[key][0]]

        df_beh_valid = pd.DataFrame.from_dict(new_valid_dict, orient='index')
        df_beh_valid.to_csv('processed_data/' + beh + '_valid.csv', index=False, header=False)

    # union
    df_valid_union = df_valid[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_valid_union.to_csv('processed_data/union_valid.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

# test data
    # single behavior
    df_test_click = df_test[df_test['action_type'] == 3]
    df_test_comment = df_test[df_test['action_type'] == 1]
    df_test_favourite = df_test[df_test['action_type'] == 2]
    df_test_purchase = df_test[df_test['action_type'] == 0]

    df_test_click = df_test_click[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_test_click.to_csv('processed_data/click_test_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_test_comment = df_test_comment[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_test_comment.to_csv('processed_data/comment_test_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_test_favourite = df_test_favourite[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_test_favourite.to_csv('processed_data/favourite_test_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    df_test_purchase = df_test_purchase[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_test_purchase.to_csv('processed_data/purchase_test_full.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

    # only keep the 1st item in every user test seq
    df_test_set = [df_test_click, df_test_comment, df_test_favourite, df_test_purchase]  #
    for beh,df_test_full in zip(beh_set, df_test_set):
        iid_test_dict = df_test_full.groupby('user_id')['item_id'].apply(list).to_dict()
        time_test_dict = df_test_full.groupby('user_id')['action_time'].apply(list).to_dict()
        act_test_dict = df_test_full.groupby('user_id')['action_type'].apply(list).to_dict()

        new_test_dict = {}
        for key in iid_test_dict:
            new_test_dict[key] = [key,iid_test_dict[key][0],time_test_dict[key][0],act_test_dict[key][0]]

        df_beh_test = pd.DataFrame.from_dict(new_test_dict, orient='index')
        df_beh_test.to_csv('processed_data/' + beh + '_test.csv', index=False, header=False)

    # union
    df_test_union = df_test[['user_id', 'item_id', 'action_time', 'action_type']].sort_values(['user_id', 'action_time'])
    df_test_union.to_csv('processed_data/union_test.csv', index=False, header=False, columns=['user_id', 'item_id', 'action_time', 'action_type'])

# # get negative sample from the whole item set
#     df_concat = pd.concat([df_train_union, df_valid_union, df_test_union],axis=0)
    
#     for beh in beh_set:
#         sample_num = 100
#         sr_user2items = df_concat.groupby(['user_id']).item_id.unique()
#         df_negative = pd.DataFrame({'user_id': df_concat.user_id.unique()})

#         arr_item = df_concat.item_id.unique()
#         arr_sample = df_negative.user_id.apply(
#             lambda x: np.random.choice(
#                 arr_item[~np.in1d(arr_item, sr_user2items[x])], size=sample_num, replace=False)).values

#         df_negative = pd.concat([df_negative, pd.DataFrame(list(arr_sample))], axis='columns')
#         df_negative.to_csv('processed_data/' + beh + '_negative.csv', header=False, index=False)



###############
    # info
    print("======================= train ===========================")
    print("#users:{},#items:{}".format(
        len(df_train_union['user_id'].unique()),
        len(df_train_union['item_id'].unique()),
    ))
    print("======================= valid ===========================")
    print("#users:{}".format(
        len(df_valid_union['user_id'].unique()),
    ))
    print("======================= test ===========================")
    print("#users:{}".format(
        len(df_test_union['user_id'].unique()),
    ))