import sys
import multiprocessing
import os
from datetime import datetime

# Ensure stdout is line-buffered or unbuffered
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

k_list = [0,10,20,30,40,50,100, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000]


num_blocks_list=[3]

path='processed_data_UB'
dataset='UB'
valid=0
random=0
ext_modules='l'
gating_mode='individual'
gating_input='concat'
num_epochs=100000
batch_size=128
lr=0.001
maxlen=50
num_heads=1
dropout_rate=0.5
l2_reg=0.0
eva_interval=50
num_behavior=4

def exec_command(arg):
    os.system(arg)


# params coarse tuning function
def coarse_tune():
    commands = []
    for k in k_list:
        for num_blocks in num_blocks_list:
            cmd = (f"CUDA_VISIBLE_DEVICES=2 python train.py"
                f" --k={k} --num_blocks={num_blocks}"
                f" --path={path} --dataset={dataset} --valid={valid} --random={random} --ext_modules={ext_modules} --gating_mode={gating_mode}"
                f" --gating_input={gating_input} --num_epochs={num_epochs} --batch_size={batch_size} --random={random} --lr={lr} --maxlen={maxlen}"
                f" --num_heads={num_heads} --dropout_rate={dropout_rate} --l2_reg={l2_reg} --eva_interval={eva_interval} --num_behavior={num_behavior}")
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
