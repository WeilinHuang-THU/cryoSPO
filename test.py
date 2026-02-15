import torch
import torch.nn as nn
import numpy as np
import math
import mrcfile

import os, time
from tqdm import tqdm
import argparse

from config import cfg
from model.modeling import MoDL
from data import make_test_loader, normalize

from utils.logger import setup_logger
from utils.comm import get_rank, set_seeds
from utils.collect_env import collect_env_info

import pdb

def test(cfg, logger):

    ### Prepare Test Setting
    size = cfg.test_data.cropsize
    batch_size = cfg.train_param.batch_size

    device_ids = cfg.common.gpu_ids
    device = torch.device("cuda", device_ids[0])

    model = MoDL(cfg)

    state_dict = torch.load(os.path.join(cfg.model_param.restore_model_path, "model_{:04d}.pkl".format(cfg.model_param.chkpoint_num)), map_location=torch.device('cpu'))

    try:
        model.load_state_dict(state_dict)
        if len(device_ids) > 1:
            model = nn.DataParallel(model, device_ids=device_ids)
    except:
        model = nn.DataParallel(model, device_ids=device_ids)
        model.load_state_dict(state_dict)
        
    model.to(device)

    test_loader = make_test_loader(cfg)
    model.eval()


    mask_wedge = torch.from_numpy(test_loader.dataset.mask_wedge).to(device)
    pad_min = np.int16(test_loader.dataset.coords_list[:,:3].min(axis=0))
    pad_max = np.int16(test_loader.dataset.coords_list[:,3:].max(axis=0))
    img_shape = test_loader.dataset.img.shape
    img_rec = np.zeros(pad_max - pad_min)

    with tqdm(total=math.ceil(len(test_loader.dataset) / batch_size), desc='',postfix='') as bar:
        for i, (img, coord) in enumerate(test_loader):
            img = torch.from_numpy(img).to(device).float()
            with torch.no_grad():
                img_pred = model(img, (mask_wedge)[:img.shape[0]].float())
            for idx in range(coord.shape[0]):
                pad_flag = coord[idx, 3:] >= img_shape
                img_patch = np.array(img_pred[idx, size // 4: 3 * size // 4 + pad_flag[0] * size // 4,
                                                    size // 4: 3 * size // 4 + pad_flag[1] * size // 4,
                                                    size // 4: 3 * size // 4 + pad_flag[2] * size // 4].cpu())
                img_rec[int(coord[idx, 0] - pad_min[0]) + size // 4: int(coord[idx, 0] - pad_min[0]) + 3 * size // 4 + pad_flag[0] * size // 4,
                        int(coord[idx, 1] - pad_min[1]) + size // 4: int(coord[idx, 1] - pad_min[1]) + 3 * size // 4 + pad_flag[1] * size // 4,
                        int(coord[idx, 2] - pad_min[2]) + size // 4: int(coord[idx, 2] - pad_min[2]) + 3 * size // 4 + pad_flag[2] * size // 4] = img_patch
            bar.update(1)
        
        img_rec = img_rec[-pad_min[0]: -pad_min[0] + img_shape[0],
                            -pad_min[1]: -pad_min[1] + img_shape[1],
                            -pad_min[2]: -pad_min[2] + img_shape[2]]
        

    with mrcfile.new(cfg.test_data.output_path, overwrite=True) as tomo:
        tomo.set_data(np.float32(-img_rec))
    
    if cfg.test_data.valid:
        cut = 20  
        with mrcfile.open(cfg.test_data.tgt_path, mode='r') as tomo:
            tgt = tomo.data.copy()
        tgt = normalize(tgt, "meanStd", cut=20)
        img = normalize(-img_rec, "meanStd", cut=20)
        
        error = np.mean((img[cut:-cut, cut:-cut, cut:-cut] - tgt[cut:-cut, cut:-cut, cut:-cut]) ** 2)
        logger.info(f"Reconstruction error (MSE) : {error:.4f}")



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DeepTomo Missing Wedge Correction Module")    
    parser.add_argument("--config", default="./config/config_test.yaml", metavar="FILE", help="path to config file", type=str)
    args = parser.parse_args()

    ### Save config and log file
    cfg.merge_from_file(args.config)
    cfg.common.tmp = os.path.join(cfg.model_param.restore_model_path, 'tmp')
    cfg.test_data.output_path = os.path.join(cfg.model_param.restore_model_path, os.path.basename(cfg.test_data.data_path))
    cfg.freeze()

    output_folder = '/'.join(os.path.abspath(cfg.test_data.output_path).split('/')[:-1])
    os.makedirs(output_folder, exist_ok=True)

    set_seeds(cfg.common.rseed)

    logger = setup_logger("Missing Wedge Correction with SPO", cfg.model_param.restore_model_path, get_rank())
    logger.info("Collecting env info (might take some time)")
    logger.info("\n" + collect_env_info())

    test(cfg, logger)