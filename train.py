import torch
import torch.nn as nn
import numpy as np
import math

import os
from tqdm import tqdm
import mrcfile
import argparse
from config import cfg
from model.modeling import MoDL, observe
from data import make_train_loader, make_update_loader, make_test_loader, normalize

from utils.logger import setup_logger
from utils.collect_env import collect_env_info
from utils.comm import get_rank, set_seeds
from utils.noise import simulate_noise
from utils.rotation import rotation_symmetry_mask, plot_rotation_distribution, euler_zyz_to_matrix_batch
from utils.quat import sample_delta_q_so3_gaussian
from utils.loss import compute_div_loss, compute_cov_loss, pairwise_angles_from_R


import pdb


def train(cfg, logger):

    ### Prepare training setting
    save_path = cfg.common.save_dir
    ang = cfg.common.ang
    size = cfg.train_data.cropsize
    shape = [size, size, size]
    batch_size = cfg.train_param.batch_size
    scheme = cfg.policy_param.scheme
    if scheme == 'spoc':
        pre_train = 1024
        pre_eval = 1024
    else:
        pre_train = 0
        pre_eval = 0

    set_seeds(cfg.common.rseed)
    
    device_ids = cfg.common.gpu_ids
    device = torch.device("cuda", device_ids[0])


    # Rotation subet for SPO
    if scheme == 'spo':
        rot_dist = []
        for i in range(cfg.train_param.g_rot):
            rot_dist.append([])

    # Rotation Wedge mask for computing coverage loss in SPOC
    if scheme == 'spoc':
        mask_wedge_ball = rotation_symmetry_mask(shape, ang[0], ang[1])
        mask_wedge_ball = torch.from_numpy(mask_wedge_ball).unsqueeze(0).repeat(batch_size,1,1,1).to(device).float()


    ### Build Dataloader, Model and Optimizer
    train_loader = make_train_loader(cfg)

    model = MoDL(cfg)

    optimizer = torch.optim.Adam([{'params': model.parameters()}], lr=cfg.train_param.lr) 
    if scheme == "spoc":
        optimizer_rp = torch.optim.Adam([{'params': model.rp.parameters()}], lr=cfg.train_param.lr_rp)
    
    if cfg.train_param.use_decay:
        scheduler  = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.train_param.decay_rate)
    else:
        scheduler  = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=1.0)

    # Load weights if needed
    if cfg.model_param.restore_weights:
        state_dict = torch.load(os.path.join(cfg.model_param.restore_model_path, "model_{:04d}.pkl".format(cfg.model_param.chkpoint_num)), map_location=torch.device('cpu'))
        try:
            model.load_state_dict(state_dict)
            if len(device_ids) > 1:
                model = nn.DataParallel(model, device_ids=device_ids)
        except:
            model = nn.DataParallel(model, device_ids=device_ids)
            model.load_state_dict(state_dict)
    else:
        if len(device_ids) > 1:
            model = nn.DataParallel(model, device_ids=device_ids)
    
    model.to(device)


    ### Generating observation noise
    if cfg.train_param.sigma > 0:
        print("Generating training noise...")
        noise_map = simulate_noise(cfg.common.ang)


    ### Training
    print("Start training...")  
    model.train()
    process = 0
    iteration = 0
    step_per_epoch = len(train_loader) // cfg.train_param.epochs

    for n in tqdm(range(pre_train), disable= (pre_train == 0)):

        z = torch.randn(batch_size, cfg.policy_param.spoc_z_dim).to(device)

        if cfg.policy_param.spoc_q_sigma > 0:
            q = sample_delta_q_so3_gaussian((batch_size,), sigma=cfg.policy_param.spoc_q_sigma, device=device)
        else:
            q = None
        R, _ = model(None, None, state="pretrain", z=z, q=q)

        loss_div = compute_div_loss(R, margin=cfg.policy_param.spoc_div_D) * cfg.policy_param.spoc_div_lam
        loss_cov = compute_cov_loss(mask_wedge_ball, R, c=cfg.policy_param.spoc_cov_C) * cfg.policy_param.spoc_cov_mu
        
        loss = loss_div
        if n > pre_train // 2:
            loss = loss + loss_cov
        
        optimizer_rp.zero_grad()
        loss.backward()
        optimizer_rp.step()

        logger.info("Iter {:04d}/{:04d}, Pretrain Loss: {:.4f}, Div: {:.4f} Cov: {:.4f}".format(n, pre_train, loss.item(), loss_div.item(), loss_cov.item()))
    
    # Save and evaluate rotation distribution after pretraining
    torch.save(model.module.state_dict(), os.path.join(save_path, 'model_init.pkl'))

    model.eval()
    if pre_eval > 0:
        rotation = []
        for n in tqdm(range(pre_eval)):

            z = torch.randn(batch_size, cfg.policy_param.spoc_z_dim).to(device)
            
            if cfg.policy_param.spoc_q_sigma > 0:
                q = sample_delta_q_so3_gaussian((batch_size,), sigma=cfg.policy_param.spoc_q_sigma, device=device)
            else:
                q = None  

            with torch.no_grad():
                _, rot = model(None, None, state="pretrain", z=z, q=q)
            
            rotation.append(rot)

        rotation = torch.cat(rotation).cpu()
        R = euler_zyz_to_matrix_batch(rotation)
        D = pairwise_angles_from_R(R).numpy()
        dis_value = (D < 0.5).sum(axis=1)
        rotation = rotation.numpy()

        rot_path = save_path + "/rotation_distribution_{}.png".format("pretrain")
        try:
            plot_rotation_distribution(rotation, dis_value, rot_path)
        except:
            logger.info("Cannot plot rotation distribution during pretraining.")


    ### Train the recovery model
    model.train()
    for i, (img, rot, mask_wedge) in enumerate(tqdm(train_loader)):
        
        img = torch.from_numpy(img).to(device).float()
        mask_wedge = torch.from_numpy(mask_wedge).to(device).float()

        # Generate noise
        if cfg.train_param.sigma > 0:
            noise = np.zeros([batch_size, size, size, size])
            for k in range(batch_size):
                start = np.random.randint(0, 1000 - size, 3)
                noise[k] = noise_map[start[0]: start[0] + size, start[1]: start[1] + size, start[2]: start[2] + size].copy()
                noise[k] = noise[k] / noise[k].std()
            noise = torch.Tensor(noise).float()
            noise = noise * cfg.train_param.sigma
        else:
            noise = None

        delta_q = None
        if scheme == 'uniform':
            if cfg.train_param.g_rot == -1:
                theta = torch.rand(cfg.train_param.batch_size) * 360
                phi = torch.acos(2 * torch.rand(cfg.train_param.batch_size) - 1) / np.pi * 180
                psi = torch.rand(cfg.train_param.batch_size) * 360
                z = torch.stack([theta, phi, psi], dim=-1).to(device)
            else:
                z = torch.from_numpy(rot[:, :3]).float().to(device)
        elif scheme == 'spo':
            z = torch.from_numpy(rot[:, :3]).float().to(device)
        else:
            z = torch.randn(batch_size, cfg.policy_param.spoc_z_dim).to(device)
        
        if cfg.policy_param.spoc_q_sigma > 0:
            # perturbation in quaternion space
            delta_q = sample_delta_q_so3_gaussian((batch_size,), sigma=cfg.policy_param.spoc_q_sigma, device=device)
        else:
            delta_q = None

        img_pred, img, tgt, R = model(img, mask_wedge, state="train", noise=noise, z=z, q=delta_q)

        ### Compute total loss and backward
        norm_factor = torch.sqrt((tgt * tgt).mean(dim=[1,2,3]))
        norm_factor = torch.reshape(norm_factor, [norm_factor.shape[0], 1, 1, 1])
        loss_consistency = (((img_pred - tgt) / norm_factor) ** 2).mean(dim=[1, 2, 3])

        if scheme == 'spo':
            for j in range(len(loss_consistency)):
                rot_dist[int(rot[j, 3])].append(loss_consistency[j].item())

        loss_consistency = loss_consistency.mean()
        loss = loss_consistency

        if scheme == 'spoc':
            loss_div = compute_div_loss(R, margin=cfg.policy_param.spoc_div_D) * cfg.policy_param.spoc_div_lam
            loss_cov = compute_cov_loss(mask_wedge_ball, R, c=cfg.policy_param.spoc_cov_C) * cfg.policy_param.spoc_cov_mu

            loss = loss_consistency + loss_div + loss_cov

        log_info = "Iter {}: Loss = {:.4f}, consist: {:.4f}".format(i, loss.item(), loss_consistency.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        ### Print training information
        if scheme == 'spoc':
            log_info = log_info + ", div: {:.4f}".format(loss_div.item())
            log_info = log_info + ", cov: {:.4f}".format(loss_cov.item())
        
        logger.info(log_info)

        if (i + 1) % step_per_epoch == 0:
            scheduler.step()
            model.eval()

            process = (i + 1) // step_per_epoch

            if process % cfg.train_param.policy_interval == 0:
                if scheme == 'spo':
                    # Update rotation distribution
                    train_loader.dataset.update_sample_distribution(rot_dist)
                    distribution_path = os.path.join(cfg.common.tmp_path, "rot_distribution.npy")
                    distribution_path_tmp = distribution_path.replace(".npy", "_tmp.npy")

                    distribution = train_loader.dataset.distribution
                    np.save(distribution_path_tmp, distribution)
                    os.rename(distribution_path_tmp, distribution_path)

            if process % cfg.train_param.update_interval == 0:
                # Plot current rotation distribution
                if pre_eval > 0:
                    rotation = []
                    for n in tqdm(range(pre_eval)):
                        z = torch.randn(batch_size, cfg.policy_param.spoc_z_dim).to(device)
                        if cfg.policy_param.spoc_q_sigma > 0:
                            q = sample_delta_q_so3_gaussian((batch_size,), sigma=cfg.policy_param.spoc_q_sigma, device=device)
                        else:
                            q = None  
                        with torch.no_grad():
                            _, rot = model(None, None, state="pretrain", z=z, q=q)
                        rotation.append(rot)

                    rotation = torch.cat(rotation).cpu()
                    R = euler_zyz_to_matrix_batch(rotation)
                    D = pairwise_angles_from_R(R).numpy()
                    dis_value = (D < 0.5).sum(axis=1)
                    rotation = rotation.numpy()

                    rot_path = save_path + "/rotation_distribution_epoch{:04d}.png".format(iteration)
                    try:
                        plot_rotation_distribution(rotation, dis_value, rot_path)
                    except:
                        logger.info("Cannot plot rotation distribution in epoch {:04d}.".format(iteration))

                update_loaders = make_update_loader(cfg, update_data_list=train_loader.dataset.patch_lists)
                
                error_set = []
                for j, (img, tgt, mask_wedge, img_path) in enumerate(tqdm(update_loaders)):
                    img = torch.from_numpy(img).to(device).float()
                    mask_wedge = torch.from_numpy(mask_wedge).to(device).float()

                    img = observe(img, mask_wedge)
                    with torch.no_grad():
                        img_pred = model(img, mask_wedge)
                    
                    for k in range(img.shape[0]):
                        img_patch = np.array(img[k].cpu())
                        tgt_patch = np.array(tgt[k])
                        pred_patch = normalize(np.array(img_pred[k].cpu()), cfg.common.norm)
                        if cfg.test_data.valid:
                            y1 = normalize(-pred_patch, "meanStd", cut=5)
                            y2 = normalize(-tgt_patch, "meanStd", cut=5)
                            error = np.mean((y1[5:-5,5:-5,5:-5] - y2[5:-5,5:-5,5:-5]) ** 2)
                            error_set.append(error)

                        np.save(img_path[k].replace(".npy", "_tmp.npy"), np.stack([img_patch, pred_patch, tgt_patch]))
                        os.replace(img_path[k].replace(".npy", "_tmp.npy"), img_path[k])
                        with mrcfile.new(img_path[k].replace(".npy", "_iter{:04d}.mrc".format(iteration)), overwrite=True) as tomo:
                            tomo.set_data(np.float32(pred_patch))
                if cfg.test_data.valid:
                    logger.info("Validation Dataset Error (MSE) : {:.6f}".format(np.mean(error_set)))
                torch.save(model.module.state_dict(), os.path.join(save_path, 'model_{:04d}.pkl'.format(int(process))))
                iteration += 1
            model.train()
    
    if cfg.test_data.valid:
        model.eval()
        
        test_loader = make_test_loader(cfg)

        mask_wedge = torch.from_numpy(test_loader.dataset.mask_wedge).to(device)
        test_size = cfg.test_data.cropsize
        pad_min = np.int16(test_loader.dataset.coords_list[:,:3].min(axis=0))
        pad_max = np.int16(test_loader.dataset.coords_list[:,3:].max(axis=0))
        img_shape = test_loader.dataset.img.shape
        img_rec = np.zeros(pad_max - pad_min)

        with tqdm(total=math.ceil(len(test_loader.dataset) / batch_size)) as bar:
            for i, (img, coord) in enumerate(test_loader):
                img = torch.from_numpy(img).to(device).float()
                with torch.no_grad():
                    img_pred = model(img, (mask_wedge)[:img.shape[0]].float())
                for idx in range(coord.shape[0]):
                    pad_flag = coord[idx, 3:] >= img_shape
                    img_patch = np.array(img_pred[idx, test_size // 4: 3 * test_size // 4 + pad_flag[0] * test_size // 4,
                                                       test_size // 4: 3 * test_size // 4 + pad_flag[1] * test_size // 4,
                                                       test_size // 4: 3 * test_size // 4 + pad_flag[2] * test_size // 4].cpu())
                    img_rec[int(coord[idx, 0] - pad_min[0]) + test_size // 4: int(coord[idx, 0] - pad_min[0]) + 3 * test_size // 4 + pad_flag[0] * test_size // 4,
                            int(coord[idx, 1] - pad_min[1]) + test_size // 4: int(coord[idx, 1] - pad_min[1]) + 3 * test_size // 4 + pad_flag[1] * test_size // 4,
                            int(coord[idx, 2] - pad_min[2]) + test_size // 4: int(coord[idx, 2] - pad_min[2]) + 3 * test_size // 4 + pad_flag[2] * test_size // 4] = img_patch
                bar.update(1)
            
            img_rec = img_rec[-pad_min[0]: -pad_min[0] + img_shape[0],
                              -pad_min[1]: -pad_min[1] + img_shape[1],
                              -pad_min[2]: -pad_min[2] + img_shape[2]]
            
            output_path = os.path.join(cfg.common.save_dir, os.path.basename(cfg.test_data.data_path))
            output_folder = '/'.join(os.path.abspath(output_path).split('/')[:-1])
            os.makedirs(output_folder, exist_ok=True)

            with mrcfile.new(output_path, overwrite=True) as tomo:
                tomo.set_data(np.float32(-img_rec))

        with mrcfile.open(cfg.test_data.tgt_path, mode='r') as tgt_mrc:
            tgt = tgt_mrc.data.copy()
        tgt = normalize(tgt, "meanStd", cut=20)
        img = normalize(-img_rec, "meanStd", cut=20)
        
        error = np.mean((img[20:-20, 20:-20, 20:-20] - tgt[20:-20, 20:-20, 20:-20]) ** 2)
        logger.info(f"Tomogram Reconstruction error (MSE) : {error:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()    
    parser.add_argument("--config", default="./config/config_train.yaml", metavar="FILE", help="path to config file", type=str)
    args = parser.parse_args()

    ### Save config and log file
    cfg.merge_from_file(args.config)
    cfg.common.tmp_path = os.path.join(cfg.common.save_dir, "tmp")
    cfg.test_data.data_path = cfg.train_data.data_path
    
    os.makedirs(cfg.common.save_dir, exist_ok=True)
    os.makedirs(cfg.common.tmp_path, exist_ok=True)
    
    output_config_path = os.path.join(cfg.common.save_dir, 'config.yml')
    with open(output_config_path, 'w') as f:
        f.write(cfg.dump())
    logger = setup_logger("Missing Wedge Correction with SPO", cfg.common.save_dir, get_rank())
    logger.info("Collecting env info (might take some time)")
    logger.info("\n" + collect_env_info())

    ### Start training
    train(cfg, logger)
