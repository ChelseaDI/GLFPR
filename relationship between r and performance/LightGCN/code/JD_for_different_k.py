import sys
import multiprocessing
import os
from datetime import datetime

# Ensure stdout is line-buffered or unbuffered
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

k_list = [0,10,30,50,100, 500, 1000, 1500, 2000, 3000, 4100, 5000, 6000,7000,8000, 9000, 10000, 11000]
decay=[1e-2,1e-3,1e-4,1e-5]
dataset='JD'



def exec_command(arg):
    os.system(arg)


# params coarse tuning function
def coarse_tune():
    commands = []
    for k in k_list:
        for d in decay:
            cmd = (f"CUDA_VISIBLE_DEVICES=2 python main.py"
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