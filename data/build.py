import os
from glob import glob
import random
import numpy as np
from tqdm import tqdm
import logging

import torch.utils.data

from .datasets import TomogramTrain, TomogramUpdate, TomogramTest
from .transforms import ObserveTransform
from . import samplers

from .collate_batch import TrainBatchCollator, UpdateBatchCollator, TestBatchCollator
from .prepare_data import generate_dataset

import pdb

def worker_init_fn(worker_id):
    worker_seed = worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def make_data_sampler(dataset, shuffle, distributed):
    if distributed:
        return samplers.DistributedSampler(dataset, shuffle=shuffle)
    if shuffle:
        sampler = torch.utils.data.sampler.RandomSampler(dataset)
    else:
        sampler = torch.utils.data.sampler.SequentialSampler(dataset)
    return sampler


def make_batch_data_sampler(sampler, images_per_batch, num_iters=None, start_iter=0, drop_last=True):

    batch_sampler = torch.utils.data.sampler.BatchSampler(
        sampler, images_per_batch, drop_last=drop_last
    )
    if num_iters is not None:
        batch_sampler = samplers.IterationBasedBatchSampler(
            batch_sampler, num_iters, start_iter
        )
    return batch_sampler

def make_train_loader(cfg, is_distributed=False):    
    images_per_batch = cfg.train_param.batch_size

    train_data =  cfg.train_data.data_path
    assert os.path.exists(train_data), "The training data path does not exist."
    if cfg.test_data.valid:
        tgt_data = cfg.test_data.tgt_path
    else:
        tgt_data = None

    train_data_path = generate_dataset(cfg, train_data, tgt_data)
    train_transforms = ObserveTransform()
    
    train_dataset = TomogramTrain(cfg, train_data_path, transforms=train_transforms)
    num_iters = cfg.train_param.epochs * (len(train_dataset) // images_per_batch)
    
    num_workers = min(cfg.train_param.batch_size * 2, 16)
    sampler = make_data_sampler(train_dataset, shuffle=True, distributed=is_distributed)
    batch_sampler = make_batch_data_sampler(
        sampler, images_per_batch, num_iters, drop_last=True
        )
    
    collator = TrainBatchCollator()
    data_loader = torch.utils.data.DataLoader(
        train_dataset,
        num_workers=num_workers,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        worker_init_fn=worker_init_fn,
        pin_memory=True
    )

    return data_loader


def make_update_loader(cfg, update_data_list, is_distributed=False):    
    
    update_dataset = TomogramUpdate(update_data_list)
    update_iters = np.ceil(len(update_data_list) / cfg.train_param.batch_size)
    
    num_workers = min(cfg.train_param.batch_size * 2, 16)
    sampler = make_data_sampler(update_dataset, shuffle=False, distributed=is_distributed)
    batch_sampler = make_batch_data_sampler(
        sampler, cfg.train_param.batch_size, update_iters, start_iter=0, drop_last=False
        )
    
    collator = UpdateBatchCollator()
    data_loader = torch.utils.data.DataLoader(
        update_dataset,
        num_workers=num_workers,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        pin_memory=True
    )

    return data_loader

def make_test_loader(cfg, is_distributed=False):    

    test_dataset = TomogramTest(cfg, cfg.test_data.data_path)
    test_iters = np.ceil(len(test_dataset) / cfg.train_param.batch_size)

    num_workers = min(cfg.train_param.batch_size * 2, 16)
    sampler = make_data_sampler(test_dataset, shuffle=False, distributed=is_distributed)
    batch_sampler = make_batch_data_sampler(
        sampler, cfg.train_param.batch_size, test_iters, start_iter=0, drop_last=False
        )
    collator = TestBatchCollator()
    data_loader = torch.utils.data.DataLoader(
        test_dataset,
        num_workers=num_workers,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        pin_memory=True
    )

    return data_loader

