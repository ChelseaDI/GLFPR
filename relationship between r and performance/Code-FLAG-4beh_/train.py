

from __future__ import absolute_import, division, print_function

import argparse
import numpy as np
import tensorflow as tf
import time
import datetime
import random
from HSR_Dataset import Dataset
from evaluate import *
from FLAG_Model import Model
import os
from os.path import join
def parse_args():
    parser = argparse.ArgumentParser(description="Configurations.")
    parser.add_argument('--path', type=str, default='processed_data_JD', help='Path of data files.')
    parser.add_argument('--dataset', type=str, default='JD', help='Name of the dataset (e.g. Foursquare).')
    parser.add_argument('--valid', type=int, default=0, help='Whether to evaluate on the validation set.')
    parser.add_argument('--random', type=int, default=0, help='Whether to fix random seed.')
    parser.add_argument('--num_epochs', type=int, default=100000, help='Number of epochs.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size.')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate.')
    parser.add_argument('--maxlen', type=int, default=50, help='Maximum length of sequences.')
    parser.add_argument('--hidden_units', type=int, default=50, help='i.e. latent vector dimensionality.')
    parser.add_argument('--num_blocks', type=int, default=1, help='Number of intra-sequence self-attention blocks.')
    parser.add_argument('--num_heads', type=int, default=1, help='Number of heads for intra-sequence attention.')
    parser.add_argument('--dropout_rate', type=float, default=0.5)
    parser.add_argument('--l2_reg', type=float, default=0.0)
    parser.add_argument('--ext_modules', type=str, default='lgbt',   ## -l: local representation; # -g: global representation;
                        help='Extension modules based on SASRec. ') ## -c: consistency-aware gating; # -t: item similarity gating.
                                                                    ## -b: local intention representation
    parser.add_argument('--use_FSAB', action="store_true", default=False,help='Whether to use feedback-aware input layer')
    parser.add_argument('--gating_mode', type=str, default='individual') # individual, feature
    parser.add_argument('--gating_input', type=str, default='concat') # concat, prod
    parser.add_argument('--target_mask',action="store_true", default=False,help='Whether to mask examined target item .')
    parser.add_argument('--weighted_loss',action="store_true", default=False,help='Whether to use weight target .')
    parser.add_argument('--purchase_weight', type=int, default=2, help='the final weight of purchase.')
    parser.add_argument('--global_causality', action="store_true", default=False) # True of False
    parser.add_argument('--eva_interval', type=int, default=50, help='Number of epoch interval for evaluation.')
    parser.add_argument('--restore_epoch', type=int, default=0, help='Model epoch to restore.')
    parser.add_argument('--num_behavior', type=int, default=4, help='num_behavior.')
    #new------------------------------------------------------------
    parser.add_argument('--k', type=int, default=0)
    return parser.parse_args()

def evalutate(sess,dataset,model,args,type='eval'):
    if type == 'eval':
        eval_sessions = dataset.eval_sessions
    else:
        eval_sessions = dataset.test_sessions
    user_num = eval_sessions.shape[0]
    batch = args.batch_size
    results = [0., 0., 0.]
    for start in range(0, user_num, args.batch_size):
        end = start + batch if start + batch < user_num else user_num
        batch_df = eval_sessions.iloc[start:end]
        item_seq = batch_df['init_item_seq'].values.tolist()
        feedback_seq = batch_df['init_feedback_seq'].values.tolist()
        len_seq = batch_df['len_seq'].values.tolist()
        uid_seq = batch_df['uid'].values.tolist()
        true_items = batch_df['target'].values.tolist()
        cand_list = dataset.gen_batch_candidate(true_items)
        pred_ratings = list(sess.run(model.cand_rating,
                                          {model.user_id: uid_seq,
                                           model.input_id: item_seq,
                                           model.len_seq :len_seq,
                                           model.feedback_id: feedback_seq,
                                           model.candidate_id: cand_list,
                                           model.is_training: False}))
        evaluate_rec_ndcg_mrr_batch(pred_ratings, results, top_k=10, row_target_position=0)
    rec, ndcg, mrr = results[0]/user_num , results[1]/user_num, results[2]/user_num
    return rec, ndcg, mrr


if __name__ == '__main__':
    args = parse_args()

    ROOT_PATH = "../"
    DATA_PATH = join(ROOT_PATH, 'data')
    RUNS_PATH = 'runs'
    RESULT_PATH = join(RUNS_PATH,
                       args.dataset + str(args.k) + f"_valid={args.valid}_hidden_units={args.hidden_units}_num_blocks={args.num_blocks}_" + time.strftime(
                           "%m-%d-%Hh%Mm%Ss") + "_" + args.ext_modules)
    ARGS_PATH = join(RESULT_PATH, 'args.txt')
    RES_PATH = join(RESULT_PATH, 'res.txt')

    if not os.path.exists(RUNS_PATH):
        os.makedirs(RUNS_PATH, exist_ok=True)
    os.makedirs(RESULT_PATH, exist_ok=True)

    with open(ARGS_PATH, "a", newline='') as f:
        for key, val in vars(args).items():
            f.write(f'{{{key}}}: {val}\n')

    print('\n'.join([str(k) + ',' + str(v) for k, v in vars(args).items()]))
    # adapt to the model
    args.purchase_weight = args.purchase_weight - 1

    # Loading data
    # print(args.path)
    # data_path = join(args.path, str(args.k), "processed_data/")
    data_path = join(args.path,'valid='+str(args.valid),str(args.k), "processed_data/")
    print(data_path)
    # data_path="processed_data_JD/0/processed_data/"
    dataset = Dataset(data_path, args.valid)
    dataset.fix_length(args.maxlen)

    # Build model
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    config.allow_soft_placement = True
    sess = tf.Session(config=config)
    # if args.random == 0:
    random.seed(args.random)
    np.random.seed(args.random)
    tf.set_random_seed(args.random)

    model = Model(dataset.user_maxid, dataset.item_maxid, args)

    sess.run(tf.global_variables_initializer())

    # ---- Train model ----
    num_full_batch = len(dataset.user_set) // args.batch_size
    size_last_batch = len(dataset.user_set) % args.batch_size

    print("----")
    t_start = time.time()

    best_rec10 = [0.0, 0.0, 0.0, 0.0]
    best_ndcg10 = [0.0, 0.0, 0.0, 0.0]
    best_mrr10 = [0.0, 0.0, 0.0, 0.0]
    best_epoch = [0, 0, 0, 0]
    ###mark for each beh
    is_continue = [True, True, True, True]
    for ep in range(args.restore_epoch + 1, args.num_epochs + 1):
        start_time_i = datetime.datetime.now()  # epoch start
        for b in range(num_full_batch):
            users, inps, behs, poss, negs,target_feedback = dataset.sample_batch(args.batch_size)
            _, loss = sess.run([model.train_op, model.loss],
                               {model.user_id: users, model.input_id: inps,
                                model.pos_id: poss, model.neg_id: negs,
                                model.feedback_id :behs ,
                                model.target_feedback : target_feedback,
                                model.is_training: True})
        users, inps,behs, poss, negs,target_feedback = dataset.sample_batch(size_last_batch)
        _, loss = sess.run([model.train_op, model.loss],
                           {model.user_id: users, model.input_id: inps, 
                            model.pos_id: poss, model.neg_id: negs,
                            model.feedback_id: behs,
                            model.target_feedback: target_feedback,
                            model.is_training: True})
        over_time_i = datetime.datetime.now()  # epoch end
        total_time_i = (over_time_i - start_time_i).total_seconds()
        if ep % 10 == 0:
            print('epoch %s done ,total times: %s' % (ep,total_time_i))

        # Evaluate model

        if ep > 100:
            print("epoch: ", ep)

            #purchase
            u_list_p = list(dataset.valid_seq_p.keys())
            input_list_p = np.array(list(dataset.valid_seq_p.values()))[:, :-1]
            feedback_list_p = np.array(list(dataset.valid_behaiovr_seq_p.values()))[:, :-1]
            target_feedback_list_p = np.array(list(dataset.valid_behaiovr_seq_p.values()))[:, 1:]
            tar_p = np.array(list(dataset.valid_seq_p.values()))[:, -1][:, np.newaxis]
            user_num_p = len(u_list_p)
            pred_ratings_p = []
            results_p = [0., 0., 0.]
            while len(u_list_p) > 0:
                cand_ = dataset.gen_batch_candidate(tar_p[-args.batch_size:].tolist())
                pred_ratings_p=list(sess.run(model.cand_rating,
                                                {model.user_id: u_list_p[-args.batch_size:],
                                                model.input_id: input_list_p[-args.batch_size:],
                                                model.feedback_id : feedback_list_p[-args.batch_size:],
                                                model.target_feedback : target_feedback_list_p[-args.batch_size:],
                                                model.candidate_id: cand_,
                                                model.is_training: False}))
                u_list_p = u_list_p[:-args.batch_size]
                input_list_p = input_list_p[:-args.batch_size]
                feedback_list_p = feedback_list_p[:-args.batch_size]
                target_feedback_list_p = target_feedback_list_p[:-args.batch_size]
                tar_p = tar_p[:-args.batch_size]
                evaluate_rec_ndcg_mrr_batch(pred_ratings_p, results_p, top_k=10, row_target_position=0)

            rec_p, ndcg_p, mrr_p = results_p[0] / user_num_p, results_p[1] / user_num_p, results_p[2] / user_num_p
            print("PURCH -- HR@10: %.6f, NDCG@10: %.6f, MRR: %.6f [loss: %.6f, time: %ds]" % (rec_p, ndcg_p, mrr_p, loss, (time.time()-t_start)))

            if rec_p > best_rec10[3]:
                best_rec10[3] = rec_p
                best_ndcg10[3] = ndcg_p
                best_mrr10[3] = mrr_p
                best_epoch[3] = ep

            print("")

            if ep >= best_epoch[3] + 30:
                break

    print("PURCH -- Best_ep: %d, HR@10: %.6f, NDCG@10: %.6f, MRR: %.6f" % (best_epoch[3], best_rec10[3], best_ndcg10[3], best_mrr10[3]))
    with open(RES_PATH, "a", newline="") as f:
        f.write(f"Early stop is triggered at {best_epoch[3]}.\n")
        f.write(f"HR@10: [{best_rec10[3]:.6f}]\n")
        f.write(f"NDCG@10: [{best_ndcg10[3]:.6f}]\n")
        f.write(f"MRR: [{best_mrr10[3]:.6f}]\n")
