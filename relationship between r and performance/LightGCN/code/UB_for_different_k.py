import sys
import multiprocessing
import os
from datetime import datetime

# Ensure stdout is line-buffered or unbuffered
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

k_list = [0,100,500,1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000,9000, 10000, 12000,14000,16000,18000,20000]
decay=[1e-2,1e-3,1e-4,1e-5]
dataset='UB'
# k_list = [4100]
# dataset = ["gowalla", "yelp2018", "amazon-book"]
# seed = [2021, 2022, 2023]
# seed=2024
# topks = "[20]"
# recdim = 64
# batch_size = 2048
# testbatch = 200
# group_size=25
# user_batch=100
# lr=0.001
# layer=[1,2,3,4]
# decay=[1e-2,1e-3,1e-4,1e-5,1e-6]

# gowalla_layer = 4
# yelp2018_layer = 4
# amazon_book_layer = 3

# gowalla_decay = 1e-6
# yelp2018_decay = 1e-5
# amazon_book_decay = 1e-6


def exec_command(arg):
    os.system(arg)


# params coarse tuning function
def coarse_tune():
    commands = []
    for k in k_list:
        for d in decay:
            cmd = (f"CUDA_VISIBLE_DEVICES=3 python main.py"
                f" --k={k} --decay={d} --dataset={dataset}")

            print(cmd, flush=True)
            commands.append(cmd)

    print('\n', flush=True)
    pool = multiprocessing.Pool(processes=1)
    for cmd in commands:
        pool.apply_async(exec_command, (cmd,))
    pool.close()
    pool.join()


if __name__ == '__main__':
    coarse_tune()