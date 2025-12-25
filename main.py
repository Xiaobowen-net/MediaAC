import torch
from torch.utils.data import DataLoader
from util.train import Trainer
from config.config import get_config
import dataloader
from util.logger import Logger
from util.loss import get_lossfunc
import random
import numpy as np


def seed_everything(seed=1024):
    random.seed(seed)  # Python random module.
    np.random.seed(seed)  # Numpy module.
    torch.manual_seed(seed)  # PyTorch random number generator.
    torch.cuda.manual_seed(seed)  # CUDA random number generator, for GPU computations.
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True  # to make sure that your results are reproducible with the same seed
    torch.backends.cudnn.benchmark = False  # to ensure that CUDA selects the same algorithm each time an application is run

if __name__ == '__main__':
    torch.backends.cudnn.enabled = False
    config = get_config()
    logger = Logger(config)
    seed_everything(config['random_seed'])

    train_dataset = getattr(dataloader, config['dataset']['type'])(**config['dataset']['train'])
    train_loader = DataLoader(train_dataset, **config['dataloader']['train'])
    val_dataset = getattr(dataloader, config['dataset']['type'])(**config['dataset']['valid'])
    val_loader = DataLoader(val_dataset, **config['dataloader']['valid'])

    model = getattr(__import__('model'), config['model']['type'])(config['model']['params'])
    loss_func_dict = get_lossfunc(config['loss_fn'],device=config['device'])
    anomaly_score_func_dict = get_lossfunc(config['anomaly_score_fn'],device=config['device'])

    optimizer = getattr(torch.optim, config['optimizer']['type'])(model.parameters(), **config['optimizer']['params'])

    trainer = Trainer(model, optimizer, loss_func_dict, anomaly_score_func_dict, log=logger, device=config['device'], **config['trainer'])
    trainer.train(train_loader, val_loader)