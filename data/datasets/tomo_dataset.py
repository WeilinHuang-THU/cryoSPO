"""
Simple dataset class that wraps a list of path names
"""
import numpy as np
import mrcfile
from .abstract import AbstractDataset


import os
from copy import deepcopy
from .utils import get_patch_crop_coords
from ..prepare_data import normalize, gen_wedge_mask_shape

import pdb



class TomogramTrain(AbstractDataset):
    def __init__(self, cfg, data_path, transforms=None):

        self.data_path = data_path
        self.tmp_path = cfg.common.tmp_path

        self.dataset_size = cfg.train_data.data_size
        self.cropsize = cfg.train_data.cropsize
        self.patch_size = int(np.ceil(cfg.train_data.cropsize * np.sqrt(3) / 8) * 8)
        self.ang = cfg.common.ang
        self.g_rot = cfg.train_param.g_rot
        self.update = cfg.train_param.epochs // cfg.train_param.update_interval
        self.norm = cfg.common.norm
        self.transforms = transforms
        
        self.scheme = cfg.policy_param.scheme
        self.beta = cfg.policy_param.spo_beta
        self.alpha = cfg.policy_param.spo_aplha

        self.update_iter = 0
        self.dist_iter = 0

        self.update_subset()

        mask_path = self.patch_lists[0].split("_patch")[0] + ".npy"
        mask_path = mask_path.replace("img.", "mask.")
        mask_extend_path = mask_path.replace("mask.", "mask_extend.")

        self.mask_wedge = np.load(mask_path)
        self.mask_extend = np.load(mask_extend_path)

        self.rotations = []
        self.create_rotation_distribution()

    def update_subset(self):
        patch_lists_update = []

        img_path = self.data_path
        data = np.load(img_path)
        
        img = data[0]
        tgt = data[1]
        
        pad_width = [(max(0, (self.patch_size - img.shape[dim]) // 2), 
                            max(0, (self.patch_size - img.shape[dim]) - (self.patch_size - img.shape[dim]) // 2)) 
                            for dim in range(3)]
        img = np.pad(img, pad_width=pad_width, mode='constant', constant_values=0)
        tgt = np.pad(tgt, pad_width=pad_width, mode='constant', constant_values=0)
        
        for i in range(self.dataset_size):
            x = np.random.randint(self.patch_size // 2, img.shape[0] + 1 - self.patch_size // 2)
            y = np.random.randint(self.patch_size // 2, img.shape[1] + 1 - self.patch_size // 2)
            z = np.random.randint(self.patch_size // 2, img.shape[2] + 1 - self.patch_size // 2)

            img_patch = img[x - self.patch_size // 2: x + self.patch_size // 2,
                            y - self.patch_size // 2: y + self.patch_size // 2,
                            z - self.patch_size // 2: z + self.patch_size // 2]
            tgt_patch = tgt[x - self.patch_size // 2: x + self.patch_size // 2,
                            y - self.patch_size // 2: y + self.patch_size // 2,
                            z - self.patch_size // 2: z + self.patch_size // 2]
            
            img_patch = normalize(img_patch, self.norm)
            tgt_patch = normalize(tgt_patch, self.norm)

            patch_path = img_path.replace(".npy", "_patch{:04d}.npy".format(i))
            
            np.save(patch_path, np.stack([img_patch, img_patch, tgt_patch]))
            patch_lists_update.append(patch_path)
        self.patch_lists = deepcopy(patch_lists_update)
        self.update_iter += 1

    def update_sample_distribution(self, rot_dist):
        
        distribution = []
        for i in range(self.g_rot):
            if len(rot_dist[i]) == 0:
                distribution.append(0)
            else:
                value = np.mean(rot_dist[i])
                distribution.append(value)
        distribution = np.array(distribution)
        
        # Select top K rotations based on the distribution
        K = int(self.g_rot * self.alpha)  # Select top 20% rotations and 5% random rotations
        
        top_indices = np.argsort(distribution)[:K]
        distribution = np.zeros_like(distribution)
        distribution[top_indices] = 1.0  # Assign equal probability to the top K rotations

        random_indices = np.random.choice(np.setdiff1d(np.arange(self.g_rot), top_indices), size=int(self.g_rot * self.beta), replace=False)
        distribution[random_indices] = 1.0

        self.distribution = distribution / np.sum(distribution)

        self.distribution = self.distribution / np.sum(self.distribution)
        distribution_path = os.path.join(self.tmp_path, "rot_distribution_{}.npy".format(self.dist_iter))
        np.save(distribution_path, self.distribution)

        self.dist_iter += 1

  
    def create_rotation_distribution(self):
        
        self.distribution = []

        if not self.g_rot == -1:
            for i in range(self.g_rot):
                rot = np.random.uniform(0, 360)
                tilt = np.arccos(np.random.uniform(-1, 1)) / np.pi * 180
                psi = np.random.uniform(0, 360)

                self.rotations.append([rot, tilt, psi])
                self.distribution.append(1.0)
        else:
            self.rotations.append([0, 0, 0])
            self.distribution.append(1.0)

        self.rotations = np.array(self.rotations)
        self.distribution = np.array(self.distribution)
        self.distribution = self.distribution / np.sum(self.distribution)
        
        distribution_path = os.path.join(self.tmp_path, "rot_distribution.npy")
        np.save(distribution_path, self.distribution)
        
        rotation_path = os.path.join(self.tmp_path, "rot_angles.npy")
        np.save(rotation_path, self.rotations)


    def __getitem__(self, item):
        img_path = self.patch_lists[item]
        
        data = np.load(img_path)
        img = data[0]
        tgt = data[1]

        distribution_path = os.path.join(self.tmp_path, "rot_distribution.npy")
        distribution = np.load(distribution_path)

        if self.transforms is not None:
            img, rot = self.transforms(img, tgt, self.mask_extend, self.rotations, distribution)
        return img, rot, self.mask_wedge
                
    def __len__(self):
        return self.dataset_size


class TomogramUpdate(AbstractDataset):
    def __init__(self, image_lists):
        self.image_lists = image_lists
        
    def __getitem__(self, item):
        img_path = self.image_lists[item]
        data = np.load(img_path)
        img = data[0]
        tgt = data[2]

        mask_path = img_path.split("_patch")[0] + ".npy"
        mask_path = mask_path.replace("img", "mask")
        mask_extend_path = mask_path.replace("mask", "mask_extend") 
        mask_extend = np.load(mask_extend_path)
    
        return img, tgt, mask_extend, img_path
                
    def __len__(self):
        return len(self.image_lists)


class TomogramTest(AbstractDataset):
    def __init__(self, cfg, img_path):
        self.img_path = img_path
        with mrcfile.open(img_path) as tomo:
            self.img = -tomo.data.copy()
        
        self.mask_wedge = gen_wedge_mask_shape(cfg.test_data.cropsize, cfg.test_data.cropsize, cfg.test_data.cropsize, cfg.common.ang[0], cfg.common.ang[1])
        self.mask_wedge = np.tile(self.mask_wedge, [cfg.train_param.batch_size, 1, 1, 1])
        
        if cfg.common.norm == "minMax" or cfg.common.norm == "meanStd":
            self.img = normalize(self.img, cfg.common.norm)
        else:
            raise ValueError("Invalid normalization method")

        self.coords_list = get_patch_crop_coords(cfg.test_data.cropsize, [1], self.img.shape, cfg.test_data.cropsize // 2)

    def __getitem__(self, item):
        coords = np.int32(self.coords_list[item])
        
        pad_min = np.maximum(0, -np.int32(coords[:3]))
        pad_max = np.maximum(0, np.int32(coords[3:] - self.img.shape))

        crop_min = np.maximum(0, np.int32(coords[:3]))
        crop_max = np.minimum(self.img.shape, np.int32(coords[3:]))

        img_patch = self.img[crop_min[0]:crop_max[0], crop_min[1]:crop_max[1], crop_min[2]:crop_max[2]]
        img_patch = np.pad(img_patch, (
                           (pad_min[0], pad_max[0]), (pad_min[1], pad_max[1]), (pad_min[2], pad_max[2])),
                           'reflect')
        return img_patch, coords

    def __len__(self):
        return len(self.coords_list)