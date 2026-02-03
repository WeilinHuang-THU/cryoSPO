import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F
import pdb

import numpy as np

from .unet import UNet
from utils.rotation import rotate_3d_by_angles, euler_zyz_to_matrix_batch
from utils.quat import quat_mul, quat_normalize


# model =======================
class data_consistency(nn.Module):
    def __init__(self):
        super().__init__()
        self.lam = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, z_k, x0, mask):
        rhs = observe(x0, mask) + self.lam * z_k
        kspace = torch.fft.fftn(rhs, dim=[1, 2, 3], norm="ortho")  # convert into k-space
        kspace_u = kspace / (mask * mask + self.lam)
        rec = torch.fft.ifftn(kspace_u, dim=[1, 2, 3], norm="ortho")
        
        return rec.real

class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return F.relu(x + self.net(x))

class rotation_policy(nn.Module):
    def __init__(self, noise_dim=8, out_dim=4, hidden_dim=256):
        super().__init__()
        self.noise_dim = noise_dim
        self.out_dim = out_dim

        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )


        self.low, self.high = -180.0, 180.0

    def forward(self, z, dq):
        x = self.net(z)

        if self.out_dim == 4:
            x = quat_normalize(x)
            if dq is not None:
                x = quat_mul(dq, x)
                x = quat_normalize(x)
            x = self.quat_to_euler_zyz(x, degrees=True)
        else:
            x = x.clamp(self.low, self.high)
        
        return x


    def quat_to_euler_zyz(self, q, degrees: bool = True, eps: float = 1e-8):
       
        assert q.shape[-1] == 4, "the last dimension of q should be 4"

        w, x, y, z = q.unbind(dim=-1)

        beta = torch.acos(
            torch.clamp(1 - 2 * (x * x + y * y), -1.0 + eps, 1.0 - eps)
        )

        sin_beta = torch.sin(beta)
        sin_small = torch.abs(sin_beta) < eps

        alpha = torch.atan2(y * z + w * x, w * y - x * z)
        gamma = torch.atan2(y * z - w * x, w * y + x * z)

        alpha_sing = torch.atan2(2 * (w * z + x * y), 1 - 2 * (z * z + x * x))
        gamma_sing = torch.zeros_like(alpha_sing)

        alpha = torch.where(sin_small, alpha_sing, alpha)
        gamma = torch.where(sin_small, gamma_sing, gamma)

        euler = torch.stack([alpha, beta, gamma], dim=-1)

        if degrees:
            euler = euler * (180.0 / np.pi)

        return euler


class MoDL(nn.Module):
    def __init__(self, cfg):
        """
        :n_layers: number of layers
        :k_iters: number of iterations
        """
        super().__init__()
        self.k_iters = cfg.model_param.k

        # Backbone
        self.dw = UNet(1, 1, filter_base=cfg.model_param.channels, batch_norm=cfg.model_param.batchnorm, dropout=cfg.model_param.dropout)

        # Data Consistency
        self.dc = data_consistency()

        # Rotation Policy
        self.scheme = cfg.policy_param.scheme
        assert self.scheme in ["uniform", "spo", "spoc"]

        if self.scheme == "spoc":
            self.rp = rotation_policy(cfg.policy_param.spoc_z_dim, 4)

        self.cropsize = cfg.train_data.cropsize


    def forward(self, x0, mask_wedge, state="eval", noise=None, z=None, q=None):
        """
        :x0: zero-filled reconstruction (b, z, y, x) - float32
        :mask: sampling mask (b, z, y, x) - bool
        """

        if state == "train":
            z = z.to(x0.device)

            if self.scheme == 'spoc':
                rotation = self.rp(z, q)
            else:
                rotation = z
            R = euler_zyz_to_matrix_batch(rotation)

            b1 = rotate_3d_by_angles(x0, R)
            b1 = crop_center(b1, [self.cropsize, self.cropsize, self.cropsize])
            
            b0 = observe(b1, mask_wedge)
            if noise is not None:
                noise = noise.to(x0.device)
                b0 = b0 + noise
            x_k = b0.clone()

        elif state == "eval":
            b0 = x0
            x_k = b0.clone()
            
        elif state == "pretrain":
            rotation = self.rp(z, q)
            R = euler_zyz_to_matrix_batch(rotation)
            return R, rotation
        else:
            raise NotImplementedError("state {} not implemented".format(state))


        # MoDL Denoiser
        for k in range(self.k_iters):
            z_k = self.dw(x_k.unsqueeze(1)).squeeze(1)
            x_k = self.dc(z_k, b0, mask_wedge)
        
        if state == "train":
            return x_k, b0, b1.detach(), R
        else:
            return x_k
    

def observe(x, mask):
    k = torch.fft.fftn(x, dim=(1,2,3))
    k_u = k * mask
    b = torch.fft.ifftn(k_u, dim=(1,2,3))
    b = b.real

    return b

def crop_center(img, crop_size):

    assert len(crop_size) <= img.dim(), "crop_size length should be less than or equal to img dimensions"
    crop_dims = list(range(-len(crop_size), 0))

    crop_center = [img.shape[ii] // 2 for ii in crop_dims]

    slices = []
    for dim, center, size in zip(crop_dims, crop_center, crop_size):
        start = int(center - size // 2)
        end = int(center + size // 2)
        slices.append(slice(start, end))

    img_cropped = img[(..., *slices)]

    return img_cropped

