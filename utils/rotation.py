import numpy as np
import math
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

import pdb



def get_uniform_quaternions(n_samples):

    u1 = np.random.rand(n_samples)
    u2 = np.random.rand(n_samples)
    u3 = np.random.rand(n_samples)
    
    w = np.sqrt(1 - u1) * np.sin(2 * np.pi * u2)
    x = np.sqrt(1 - u1) * np.cos(2 * np.pi * u2)
    y = np.sqrt(u1) * np.sin(2 * np.pi * u3)
    z = np.sqrt(u1) * np.cos(2 * np.pi * u3)
    
    return np.stack([w, x, y, z], axis=-1)


def draw_sphere_surface(ax, center=(0,0,0), radius=1.0, alpha=0.05, resolution=80, color=(0.8,0.8,0.8)):
    cx, cy, cz = center
    u = np.linspace(0, 2*np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    Xs = cx + radius * np.cos(uu) * np.sin(vv)
    Ys = cy + radius * np.sin(uu) * np.sin(vv)
    Zs = cz + radius * np.cos(vv)
    ax.plot_surface(Xs, Ys, Zs, rstride=1, cstride=1, linewidth=0,
                    antialiased=True, alpha=alpha, shade=True, color=color)

def get_sampling_by_rot(rot_angles):

    rot_angles = rot_angles * (np.pi / 180.0)
    alpha = rot_angles[:, 0]
    beta = rot_angles[:, 1]
    
    x = np.sin(beta) * np.cos(alpha)
    y = np.sin(beta) * np.sin(alpha)
    z = np.cos(beta)
    
    return x, y, z

def plot_rotation_distribution(rotation: np.ndarray, dis_value: np.ndarray, rot_path: str, 
                               save_fig: bool = True):

    x, y, z = get_sampling_by_rot(rotation)
    
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    draw_sphere_surface(ax, center=(0,0,0), radius=1.0, alpha=0.1)
    ax.scatter(x, y, z, c=dis_value, s=4, label='Arccos ZYZ Sampling', alpha=0.6, cmap='viridis')   


    r = 1.0
    n_meridians = 16
    n_parallels = 8

    u = np.linspace(0, 2*np.pi, n_meridians * 20)
    v = np.linspace(0, np.pi, n_parallels * 20)

    U, V = np.meshgrid(u, v)
    Xs = r * np.cos(U) * np.sin(V)
    Ys = r * np.sin(U) * np.sin(V)
    Zs = r * np.cos(V)


    ax.plot_wireframe(
        Xs, Ys, Zs,
        color='gray',
        rstride=20, cstride=20,
        linewidth=2.0,
        alpha=0.4
    )
    # ==========================================

    ax.view_init(elev=60, azim=0)    
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_axis_off()

    plt.tight_layout()
    if save_fig:
        plt.savefig(rot_path, dpi=200)
    else:
        plt.show()


# ---------- Rotation Utilities ----------

def euler_zyz_to_matrix_batch(angles: torch.Tensor) -> torch.Tensor:
    """
    ZYZ 欧拉角到旋转矩阵（批量）
    angles_rad: (B,3) 弧度，[rot, tilt, psi]，依次为 z, y, z
    返回:       (B,3,3)  R = Rz(psi) @ Ry(tilt) @ Rz(rot)
    """
    assert angles.dim() == 2 and angles.size(1) == 3
    angles_rad = angles * np.pi / 180.0
    rot, tilt, psi = angles_rad[:, 0], angles_rad[:, 1], angles_rad[:, 2]

    c1, s1 = torch.cos(rot),   torch.sin(rot)    # z-1
    c2, s2 = torch.cos(tilt), torch.sin(tilt)  # y
    c3, s3 = torch.cos(psi),   torch.sin(psi)    # z-2

    # Rz(rot)
    Rz1 = torch.stack([
        torch.stack([ c1, -s1, torch.zeros_like(c1)], dim=-1),
        torch.stack([ s1,  c1, torch.zeros_like(c1)], dim=-1),
        torch.stack([torch.zeros_like(c1), torch.zeros_like(c1), torch.ones_like(c1)], dim=-1),
    ], dim=-2)

    # Ry(tilt)
    Ry = torch.stack([
        torch.stack([ c2, torch.zeros_like(c2),  s2], dim=-1),
        torch.stack([torch.zeros_like(c2), torch.ones_like(c2), torch.zeros_like(c2)], dim=-1),
        torch.stack([-s2, torch.zeros_like(c2),  c2], dim=-1),
    ], dim=-2)

    # Rz(psi)
    Rz2 = torch.stack([
        torch.stack([ c3, -s3, torch.zeros_like(c3)], dim=-1),
        torch.stack([ s3,  c3, torch.zeros_like(c3)], dim=-1),
        torch.stack([torch.zeros_like(c3), torch.zeros_like(c3), torch.ones_like(c3)], dim=-1),
    ], dim=-2)

    R = Rz2 @ Ry @ Rz1
    return R

def rotate_3d_by_angles(vols, R, mode='bilinear', padding_mode='zeros', align_corners=True):

    device, dtype = vols.device, vols.dtype
    B, N = vols.shape[0], vols.shape[1]
    vols_in = vols.unsqueeze(1)

    R_inv = R.transpose(1, 2)

    theta = torch.zeros((B, 3, 4), device=device, dtype=dtype)
    # theta = torch.zeros((B, 3, 4))
    theta[:, :, :3] = R_inv
    size = (B, 1, N, N, N)
    grid = F.affine_grid(theta, size=size, align_corners=align_corners)
    out  = F.grid_sample(vols_in, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
    return out.squeeze(1)

def pairwise_angles_from_R(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:

    Rt = R.transpose(-1, -2)
    rel = Rt[:, None] @ R[None, :]                # (N,N,3,3)
    tr = rel[...,0,0] + rel[...,1,1] + rel[...,2,2]
    cos_t = ((tr - 1.0) * 0.5).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.arccos(cos_t)
    theta = theta - torch.diag_embed(torch.diagonal(theta, dim1=-2, dim2=-1))  # zero diag

    return theta

def rotation_symmetry_mask(shape: list, ang_min: float, ang_max: float) -> torch.Tensor:
    
    x, y, z = shape
    mask = np.zeros((x, y, z), np.int8)
    c1 = -1/math.tan(ang_min/180*np.pi)
    c2 = -1/math.tan(ang_max/180*np.pi)

    line1 = lambda a: c1*(a-x/2)+z/2
    line2 = lambda a: c2*(a-x/2)+z/2

    center = (x/2, y/2, z/2)
    radius = min(x, y, z)/2

    for a in range(x):
        for b in range(z):
            if (line1(a) <= b and line2(a) <= b) or (line1(a) >= b and line2(a) >= b):   # original
                for c in range(y):
                    dist = np.sqrt((a-center[0])**2 + (b-center[1])**2 + (c-center[2])**2)
                    if dist <= radius:
                        mask[a, c, b] = 1

    return mask

# ---------- Plotting Helpers ----------

def marching_cubes_surface(volume, level=0.5):
    try:
        from skimage import measure  # type: ignore
        verts, faces, _, _ = measure.marching_cubes(volume, level=level, spacing=(1.0, 1.0, 1.0))
        return verts, faces
    except Exception:
        return None

def normalize_for_colormap(values):
    v = values.astype(np.float64)
    v_min = np.nanmin(v)
    v_max = np.nanmax(v)
    if not np.isfinite(v_min) or not np.isfinite(v_max) or v_max == v_min:
        normed = np.zeros_like(v, dtype=np.float64)
    else:
        normed = (v - v_min) / (v_max - v_min)
    return normed

def downsample_topk(idx_coords, weights, k):
    """Return up to k points by descending weight (stable)."""
    n = idx_coords.shape[0]
    if n <= k:
        return idx_coords, weights
    # argsort descending by weights, break ties by random permutation for fairness
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    # stable sort by (-weights, perm)
    order = np.lexsort((perm, -weights))
    sel = order[:k]
    return idx_coords[sel], weights[sel]

def set_equal_aspect_3d(ax, X, Y, Z):
    max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max()
    mid_x = (X.max()+X.min()) * 0.5
    mid_y = (Y.max()+Y.min()) * 0.5
    mid_z = (Z.max()+Z.min()) * 0.5
    ax.set_xlim(mid_x - 0.5*max_range, mid_x + 0.5*max_range)
    ax.set_ylim(mid_y - 0.5*max_range, mid_y + 0.5*max_range)
    ax.set_zlim(mid_z - 0.5*max_range, mid_z + 0.5*max_range)


def fit_sphere_from_mask(mask):

    pts = np.argwhere(mask)  # (z,y,x)
    if pts.size == 0:
        raise RuntimeError("mask should contain some positive voxels")

    cz, cy, cx = pts.mean(axis=0)
    dz = pts[:,0] - cz
    dy = pts[:,1] - cy
    dx = pts[:,2] - cx
    r = np.median(np.sqrt(dx*dx + dy*dy + dz*dz))
    return (cx, cy, cz), float(r)



def draw_axis_gizmo(ax, center, length=20.0, lw=2.0, arrow_ratio=0.25, label_off=1.15):

    cx, cy, cz = center


    ax.quiver(cx, cy, cz, 1, 0, 0, length=length, normalize=False,
              arrow_length_ratio=arrow_ratio, linewidth=lw, color="#e74c3c")
    ax.text(cx + label_off*length, cy, cz, "x", fontsize=10, color="#e74c3c", zorder=10)

    ax.quiver(cx, cy, cz, 0, 1, 0, length=length, normalize=False,
              arrow_length_ratio=arrow_ratio, linewidth=lw, color="#2ecc71")
    ax.text(cx, cy + label_off*length, cz, "y", fontsize=10, color="#2ecc71", zorder=10)

    ax.quiver(cx, cy, cz, 0, 0, 1, length=length, normalize=False,
              arrow_length_ratio=arrow_ratio, linewidth=lw, color="#3498db")
    ax.text(cx, cy, cz + label_off*length, "z", fontsize=10, color="#3498db", zorder=10)


if __name__ == "__main__":

    N = 20000
    cropsize = 64
    theta = torch.rand(N) * 360
    phi = torch.acos(2 * torch.rand(N) - 1) / np.pi * 180
    psi = torch.rand(N) * 360

    rotation = torch.stack([theta, phi, psi], dim=-1)

   

    R = euler_zyz_to_matrix_batch(rotation)
    D = pairwise_angles_from_R(R).cpu().numpy()
    dis_value = (D < np.pi/10).mean(axis=1)
    
    mask = rotation_symmetry_mask([cropsize, cropsize, cropsize], -10, 10)
    mask = torch.from_numpy(mask).unsqueeze(0).repeat(N,1,1,1).float()
    mask_rot = rotate_3d_by_angles(mask, R)
    overlap_ratio = (mask_rot * mask).sum(dim=(1,2,3)) / mask.sum(dim=(1,2,3))

    rotation = rotation[overlap_ratio > 0.15]
    dis_value = dis_value[overlap_ratio > 0.15]

    plot_rotation_distribution(rotation, dis_value, rot_path="rotation_distribution.png")
