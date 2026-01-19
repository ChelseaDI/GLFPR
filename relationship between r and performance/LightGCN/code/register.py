import world
import dataloader
import model
import utils
from pprint import pprint
from parse import parse_args
if world.dataset in ['gowalla', 'yelp2018', 'amazon-book','JD','UB']:
    dataset = dataloader.Loader(path="../data/"+world.dataset+'/'+str(world.args.k)+"/data")
# elif world.dataset == 'lastfm':
#     dataset = dataloader.LastFM()

print('===========config================')
pprint(world.config)
print("cores for test:", world.CORES)
print("comment:", world.comment)
print("tensorboard:", world.tensorboard)
print("LOAD:", world.LOAD)
print("Result path:", world.RESULT_PATH)
print(f"model weights are saved to {world.WEIGHT_PATH}")
print("Test Topks:", world.topks)
print("using bpr loss")
print('===========end===================')

MODELS = {
    'mf': model.PureMF,
    'lgn': model.LightGCN
}