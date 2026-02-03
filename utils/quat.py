import torch
import numpy as np


def quat_normalize(q, eps: float = 1e-8):

        norm = torch.linalg.norm(q, dim=-1, keepdim=True)
        return q / (norm + eps)

def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Hamilton product: q = q1 ⊗ q2
    q1, q2: (...,4) in (w,x,y,z)
    """
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)

    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return torch.stack([w, x, y, z], dim=-1)


def sample_delta_q_so3_gaussian(shape,
                                sigma: float,
                                device="cpu",
                                dtype=torch.float32) -> torch.Tensor:

    omega = torch.randn((*shape, 3), device=device, dtype=dtype) * np.deg2rad(sigma)
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True)  # (...,1)

    half = 0.5 * theta


    small = theta < 1e-8
    sin_half_over_theta = torch.where(
        small,
        0.5 - (theta * theta) / 48.0,   # sin(half)/theta ≈ 1/2 - theta^2/48
        torch.sin(half) / theta
    )

    delta_w = torch.cos(half)              # (...,1)
    delta_xyz = omega * sin_half_over_theta  # (...,3)

    delta_q = torch.cat([delta_w, delta_xyz], dim=-1)  # (...,4)
    delta_q = quat_normalize(delta_q)
    return delta_q


def left_multiply_quaternion(q: torch.Tensor,
                             delta_q: torch.Tensor,
                             normalize: bool = True,
                             random_sign: bool = False) -> torch.Tensor:

    q_new = quat_mul(delta_q, q)

    if normalize:
        q_new = quat_normalize(q_new)

    if random_sign:
        sign = torch.where(
            torch.rand(q_new.shape[:-1] + (1,), device=q_new.device, dtype=q_new.dtype) > 0.5,
            1.0, -1.0
        )
        q_new = q_new * sign

    return q_new


def quat_to_euler_zyz(q, degrees: bool = False, eps: float = 1e-8):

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


def get_sampling_by_rot(rot_angles):

    alpha = rot_angles[:, 0]
    beta = rot_angles[:, 1]
    
    x = np.sin(beta) * np.cos(alpha)
    y = np.sin(beta) * np.sin(alpha)
    z = np.cos(beta)
    
    return x, y, z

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

if __name__ == "__main__":
    B = 5000
    sigma = 10.0 
    delta_q = sample_delta_q_so3_gaussian((B,), sigma=sigma, device="cpu")
    delta_eular = quat_to_euler_zyz(delta_q, degrees=False)
    print(delta_eular.numpy())
    x, y, z = get_sampling_by_rot(delta_eular.numpy())
    
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    draw_sphere_surface(ax, center=(0,0,0), radius=1.0, alpha=0.05)
    # ax.scatter(x_policy, y_policy, z_policy, c=rot_angles_policy[:, 2], s=4, label='Learned Policy Sampling', alpha=0.8)
    ax.scatter(x, y, z, s=4, label='Arccos ZYZ Sampling', alpha=0.5)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_axis_off()

    plt.tight_layout()
    plt.show()

