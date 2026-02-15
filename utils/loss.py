import torch
import torch.nn.functional as F
import math

from .rotation import rotate_3d_by_angles, pairwise_angles_from_R



def diversity_repulsion_loss(
    pairwise_angles: torch.Tensor,
    mode: str = "hinge",          
    tau_deg: float = 60.0,      
    p: float = 2.0,             
    margin_deg: float = 45.0,   
    reduce: str = "mean",       
    eps: float = 1e-6
) -> torch.Tensor:

    N = pairwise_angles.shape[0]
    triu = torch.triu(torch.ones(N, N, dtype=torch.bool, device=pairwise_angles.device), diagonal=1)
    d = pairwise_angles[triu]  # (M,)

    if mode == "exp":
        tau = math.radians(tau_deg)
        val = torch.exp(-(d ** 2) / (tau ** 2 + 1e-12))
    elif mode == "power":
        val = 1.0 / (d + eps) ** p
    elif mode == "hinge":
        m = math.radians(margin_deg)
        val = torch.relu(m - d) ** 2
    else:
        raise ValueError("mode should be one of {'hinge','exp','power'}")

    if reduce == "mean":
        return val.mean() if val.numel() > 0 else torch.zeros([], device=pairwise_angles.device)
    elif reduce == "sum":
        return val.sum()
    else:
        raise ValueError("reduce should be one of {'mean','sum'}")
    


def compute_div_loss(R, margin=45.0, mode='hinge'):
    assert mode in ['hinge', 'exp', 'power'], "mode must be 'hinge', 'exp', 'power'"
    D = pairwise_angles_from_R(R)
    loss = diversity_repulsion_loss(D, mode=mode, margin_deg=margin)

    return loss

def compute_cov_loss(mask, R, c=0.2, mode='relu'):

    mask_rot = rotate_3d_by_angles(mask, R)
    overlap_ratio = (mask_rot * mask).sum(dim=(1,2,3)) / mask.sum(dim=(1,2,3))
    
    assert mode in ['overlap', 'relu', ''], "mode must be 'overlap' or 'relu'"
    if mode == "overlap":
        loss = 1 - overlap_ratio.mean()
    elif mode == "relu":
        loss = F.relu(c - overlap_ratio).mean()
    else:
        loss = 0
    return loss






