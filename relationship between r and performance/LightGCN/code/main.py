import world
import utils
from world import cprint
import torch
import numpy as np
from tensorboardX import SummaryWriter
import time
import Procedure
from os.path import join
import csv
import warnings
warnings.filterwarnings('ignore')

# ==============================
utils.set_torch_seed(world.seed)
utils.set_numpy_seed(world.seed)

print(">>SEED:", world.seed)
# ==============================
import register
from register import dataset


with open(world.train_loss_process_record_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['epoch','train_loss'])

with open(world.evolution_process_record_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['epoch', 'recall@20','NDCG@20'])

Recmodel = register.MODELS[world.model_name](world.config, dataset)
Recmodel = Recmodel.to(world.device)
bpr = utils.BPRLoss(Recmodel, world.config)
Neg_k = 1

best_recall = -np.inf
best_epoch = 0
best_res = {}
early_stop = 50
early_stop_cur = early_stop
step = 5



if world.LOAD:
    try:
        Recmodel.load_state_dict(torch.load(world.LOAD_PATH,map_location=torch.device('cpu')))
        world.cprint(f"loaded model weights from {world.LOAD_PATH}")
    except FileNotFoundError:
        print(f"{world.LOAD_PATH} not exists, start from beginning")


# init tensorboard
if world.tensorboard:
    wTest : SummaryWriter = SummaryWriter(world.TEST_PATH)
    wVal : SummaryWriter = SummaryWriter(world.VAL_PATH)
else:
    wTest = None
    wVal = None
    world.cprint("not enable tensorflowboard")

try:
    for epoch in range(1, world.TRAIN_epochs+1):
        # start = time.time()
        output_information,aver_loss = Procedure.BPR_train_original(dataset, Recmodel, bpr, epoch, neg_k=Neg_k, w=wTest)
        print(f'EPOCH[{epoch}/{world.TRAIN_epochs}] {output_information}')
        # print('Train time(s):', int(time.time()-start))
        with open(world.train_loss_process_record_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([epoch, aver_loss])
        if epoch % step == 0:
            # start = time.time()
            cprint("[VALIDATION]")
            recall = Procedure.Test(dataset, Recmodel, epoch, wVal, world.config['multicore'], test=0)
            cprint("[TEST]")
            res = Procedure.Test(dataset, Recmodel, epoch, wTest, world.config['multicore'], test=1)
            # print('Test time(s):', int(time.time()-start))
            with open(world.evolution_process_record_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([epoch, res["recall"][0],res["ndcg"][0]])


            if recall > best_recall:
                best_recall = recall
                best_epoch = epoch
                best_res = res
                early_stop_cur = early_stop

                # file = f"{world.dataset}-{world.config['lightGCN_n_layers']}-{world.config['latent_dim_rec']}.pth.tar"
                # weight_path = join(world.WEIGHT_PATH, file)
                # torch.save(Recmodel.state_dict(), weight_path)
            else:
                early_stop_cur -= step
                if early_stop_cur == 0:
                    break

finally:
    print(f"Early stop is triggered at {best_epoch}.")

    with open(world.RES_PATH, "a", newline="") as f:
        f.write(f"Early stop is triggered at {best_epoch}.\n")
        f.write(f"Val_Recall: {best_recall:.8f}\n")
        f.write("[TEST]\n")
        for key,val in best_res.items():
            f.write(f'{key}: {val}\n')

    if world.tensorboard:
        wTest.close()
        wVal.close()