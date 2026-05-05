import pandas as pd
import numpy as np
import random
from collections import defaultdict



class Dataset(object):
    def __init__(self, file_prefix, is_valid=1):
        self.data = file_prefix.split('/')[0]+'/'
        # self.data = file_prefix+'/'
        print(self.data)
        if self.data == 'processed_data_Tmall/':
            self.train = pd.read_csv(file_prefix + "union_train.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_v = pd.read_csv(file_prefix + "click_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_f = pd.read_csv(file_prefix + "favourite_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_p = pd.read_csv(file_prefix + "purchase_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})                                                  
        elif self.data == 'processed_data_UB/':
            self.train = pd.read_csv(file_prefix + "union_train.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_v = pd.read_csv(file_prefix + "click_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_c = pd.read_csv(file_prefix + "cart_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_f = pd.read_csv(file_prefix + "favourite_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_p = pd.read_csv(file_prefix + "purchase_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
        elif self.data == 'processed_data_JD/':
            self.train = pd.read_csv(file_prefix + "union_train.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            print("!")
            self.valid_v = pd.read_csv(file_prefix + "click_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_c = pd.read_csv(file_prefix + "comment_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_f = pd.read_csv(file_prefix + "favourite_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            self.valid_p = pd.read_csv(file_prefix + "purchase_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})

        if is_valid == 0:
            if self.data == 'processed_data_Tmall/':
                self.valid = pd.read_csv(file_prefix + "union_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.train = pd.concat([self.train, self.valid], axis='index')
                self.valid_v = pd.read_csv(file_prefix + "click_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.valid_f = pd.read_csv(file_prefix + "favourite_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.valid_p = pd.read_csv(file_prefix + "purchase_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            elif self.data == 'processed_data_UB/':
                self.valid = pd.read_csv(file_prefix + "union_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.train = pd.concat([self.train, self.valid], axis='index')
                self.valid_v = pd.read_csv(file_prefix + "click_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.valid_c = pd.read_csv(file_prefix + "cart_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})                     
                self.valid_f = pd.read_csv(file_prefix + "favourite_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.valid_p = pd.read_csv(file_prefix + "purchase_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
            elif self.data == 'processed_data_JD/':
                self.valid = pd.read_csv(file_prefix + "union_valid.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.train = pd.concat([self.train, self.valid], axis='index')
                print("!")
                self.valid_v = pd.read_csv(file_prefix + "click_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.valid_c = pd.read_csv(file_prefix + "comment_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})                     
                self.valid_f = pd.read_csv(file_prefix + "favourite_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})
                self.valid_p = pd.read_csv(file_prefix + "purchase_test.csv", header=None,
                                     names=['user_id', 'item_id', 'timestamp', 'action_type'],
                                     dtype={'user_id': np.int32, 'item_id': np.int32, 'timestamp': np.int32,'action_type': np.int32})



    def fix_length(self, maxlen=50):
        self.maxlen = maxlen
        self.train.sort_values(by=['user_id', 'timestamp'], axis='index', ascending=True, inplace=True, kind='mergesort')
        self.train = self.train.groupby(['user_id']).tail(maxlen + 1)
        self.user_maxid = np.max(self.train.user_id.unique())
        self.item_maxid = np.max(self.train.item_id.unique())  # note that item_maxid > item_size, but it doesn't matter
        self.user_set = set(self.train.user_id.unique())
        self.item_set = set(self.train.item_id.unique())
        self.item_list = list(range(1, self.item_maxid + 1))  # index from 1 to maxid
        print('real item size:', len(self.item_set), 'user_maxid:', self.user_maxid, 'item_maxid:', self.item_maxid)
        self.train_seq = {}
        self.train_behavior_seq = {}
        self.valid_seq_v = {}
        self.valid_neg_cand_v = {}
        self.valid_behaiovr_seq_v = {}
        self.valid_seq_c = {}
        self.valid_neg_cand_c = {}
        self.valid_behaiovr_seq_c = {}
        self.valid_seq_f = {}
        self.valid_neg_cand_f = {}
        self.valid_behaiovr_seq_f = {}
        self.valid_seq_p = {}
        self.valid_neg_cand_p = {}
        self.valid_behaiovr_seq_p = {}
        
        for u in self.user_set:
            items = self.train[self.train['user_id'] == u].item_id.values
            seq = np.pad(items, (maxlen+1-len(items), 0), 'constant')  # padding from the left side
            behaviors = self.train[self.train['user_id'] == u].action_type.values
            behavior_seq = np.pad(behaviors, (maxlen + 1 - len(behaviors), 0), 'constant', constant_values=4)
            self.train_seq[u] = list(seq)
            self.train_behavior_seq[u] = list(behavior_seq)
        
        train_user_list_v = list(self.train[self.train['action_type']==3].user_id.unique()) #去掉当前行为下训练集里没出现过的测试用户
        valid_user_list_v = list(self.valid_v.user_id.unique())
        for u in valid_user_list_v:
            if u in train_user_list_v:
                seq = self.train_seq[u][1:]
                target_item = self.valid_v[self.valid_v['user_id'] == u].item_id.values[0]
                seq.append(target_item)
                self.valid_seq_v[u] = seq
                behavior_seq = self.train_behavior_seq[u][1:]
                target_behavior = self.valid_v[self.valid_v['user_id'] == u].action_type.values[0]
                behavior_seq.append(target_behavior)
                self.valid_behaiovr_seq_v[u] = behavior_seq

                # self.valid_neg_cand_v[u] = list(self.candidate_v[self.candidate_v[0] == u].values[0][1:])

        if self.data != 'processed_data_Tmall/':
            train_user_list_c = list(self.train[self.train['action_type']==1].user_id.unique()) #去掉当前行为下训练集里没出现过的测试用户
            valid_user_list_c = list(self.valid_c.user_id.unique())
            for u in valid_user_list_c:
                if u in train_user_list_c:
                    seq = self.train_seq[u][1:]
                    target_item = self.valid_c[self.valid_c['user_id'] == u].item_id.values[0]
                    seq.append(target_item)
                    self.valid_seq_c[u] = seq
                    behavior_seq = self.train_behavior_seq[u][1:]
                    target_behavior = self.valid_c[self.valid_c['user_id'] == u].action_type.values[0]
                    behavior_seq.append(target_behavior)
                    self.valid_behaiovr_seq_c[u] = behavior_seq

                    # self.valid_neg_cand_c[u] = list(self.candidate_c[self.candidate_c[0] == u].values[0][1:])
        
        train_user_list_f = list(self.train[self.train['action_type']==2].user_id.unique())
        valid_user_list_f = list(self.valid_f.user_id.unique())
        for u in valid_user_list_f:
            if u in train_user_list_f:
                seq = self.train_seq[u][1:]
                target_item = self.valid_f[self.valid_f['user_id'] == u].item_id.values[0]
                seq.append(target_item)
                self.valid_seq_f[u] = seq
                behavior_seq = self.train_behavior_seq[u][1:]
                target_behavior = self.valid_f[self.valid_f['user_id'] == u].action_type.values[0]
                behavior_seq.append(target_behavior)
                self.valid_behaiovr_seq_f[u] = behavior_seq

                # self.valid_neg_cand_f[u] = list(self.candidate_f[self.candidate_f[0] == u].values[0][1:])

        train_user_list_p = list(self.train[self.train['action_type']==0].user_id.unique())
        valid_user_list_p = list(self.valid_p.user_id.unique())
        for u in valid_user_list_p:
            if u in train_user_list_p:
                seq = self.train_seq[u][1:]
                target_item = self.valid_p[self.valid_p['user_id'] == u].item_id.values[0]
                seq.append(target_item)
                self.valid_seq_p[u] = seq
                behavior_seq = self.train_behavior_seq[u][1:]
                target_behavior = self.valid_p[self.valid_p['user_id'] == u].action_type.values[0]
                behavior_seq.append(target_behavior)
                self.valid_behaiovr_seq_p[u] = behavior_seq

                # self.valid_neg_cand_p[u] = list(self.candidate_p[self.candidate_p[0] == u].values[0][1:])

    def sample_batch(self, batch_size=128):
        batch_x = []
        batch_xb = []
        batch_yp = []
        batch_yb = []
        batch_yn = []
        batch_uid = random.sample(self.user_set, batch_size)
        for u in batch_uid:
            x = self.train_seq[u][:-1]
            xb = self.train_behavior_seq[u][:-1]
            yp = self.train_seq[u][1:]
            yb = self.train_behavior_seq[u][1:]
            yn = random.sample(self.item_set.difference(set(self.train_seq[u])), self.maxlen)
            batch_x.append(x)
            batch_xb.append(xb)
            batch_yp.append(yp)
            batch_yb.append(yb)
            batch_yn.append(yn)
        return batch_uid, batch_x, batch_xb, batch_yp, batch_yn, batch_yb # users, inps, behs, poss, negs, target_feedback

    # used for non-sampling evaluation
    def gen_batch_candidate(self, batch_target):
        candidates = []
        for i in range(len(batch_target)):
            tar = batch_target[i][0]
            # keep the real item at the first place
            cand = [tar]
            items = self.item_list.copy()
            items.remove(tar)
            cand.extend(items)
            candidates.append(cand)
        return np.array(candidates)

