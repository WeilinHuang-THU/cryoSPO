import os
import numpy as np
import mrcfile
from tqdm import tqdm
import math
import pdb


def generate_dataset(cfg, img_path, tgt_path):
    
    ang = cfg.common.ang
    if tgt_path is None:
        tgt_path = img_path

    if img_path[-4:] == ".mrc":
        data_name = img_path.split('/')[-1].split('.mrc')[0]
    elif img_path[-4:] == ".rec":
        data_name = img_path.split('/')[-1].split('.rec')[0]
    else:
        raise ValueError("The file format should be '.mrc' or '.rec'.")
    
    # Generate training and update inference mask
    mask_wedge = gen_wedge_mask_shape(cfg.train_data.cropsize, cfg.train_data.cropsize, cfg.train_data.cropsize, ang[0], ang[1])
    patch_size_entend = int(np.ceil(cfg.train_data.cropsize * np.sqrt(3) / 8) * 8)
    mask_wedge_extend = gen_wedge_mask_shape(patch_size_entend, patch_size_entend, patch_size_entend, ang[0], ang[1])


    # Read tomogram and ground truth
    with mrcfile.open(img_path, permissive=True) as tomo:
        img = -tomo.data.copy()
    with mrcfile.open(tgt_path, permissive=True) as tomo:
        tgt = -tomo.data.copy()

    if cfg.common.norm == "minMax" or cfg.common.norm == "meanStd":
        img = normalize(img, cfg.common.norm)
        tgt = normalize(tgt, cfg.common.norm)
    
    img_out_path = os.path.join(cfg.common.tmp_path, '{}_img.npy'.format(data_name))
    mask_out_path = os.path.join(cfg.common.tmp_path, '{}_mask.npy'.format(data_name))
    mask_entend_out_path = os.path.join(cfg.common.tmp_path, '{}_mask_extend.npy'.format(data_name))

    np.save(img_out_path, np.stack([img, tgt]))
    np.save(mask_out_path, mask_wedge)
    np.save(mask_entend_out_path, mask_wedge_extend)
    
    return img_out_path



def normalize(img, mode, cut=4, pmin=4.0, pmax=96.0, axis=None, clip=False, eps=1e-20):
    centerRegion = img[cut:-cut, cut:-cut, cut:-cut]
    if mode == "minMax":
        """Percentile-based image normalization."""
        mi = np.percentile(centerRegion, pmin, axis=axis, keepdims=True)
        ma = np.percentile(centerRegion, pmax, axis=axis, keepdims=True)
        out = (img - mi) / (ma - mi + eps)   
        if clip:
            out = np.clip(out, 0, 1)
    elif mode == "meanStd":
        out = (img - centerRegion.mean()) / centerRegion.std()
    else:
        raise ValueError("The mode should be 'minMax' or 'meanStd'.")
    out = out.astype(np.float32)
    return out

def gen_wedge_mask_shape(x, y, z, ang_min, ang_max):
    '''
    Generate columnar mask (circle in z,x) with missing wedge
    cutoff is 2 times the frequency
    origin distance = x // 2 * cutoff * 2
    '''

    mask = np.zeros((x, y, z), np.int8)
    c1 = -1/math.tan(ang_min/180*np.pi)
    c2 = -1/math.tan(ang_max/180*np.pi)

    line1 = lambda a: c1*(a-x/2)+z/2
    line2 = lambda a: c2*(a-x/2)+z/2

    for a in range(x):
        for b in range(z):
            if (line1(a) <= b and line2(a) <= b) or (line1(a) >= b and line2(a) >= b):   # original
                mask[a, :, b] = 1
    mask = np.fft.fftshift(mask, axes=[0, 1, 2])
    return mask

def observe(x, mask):
    k = np.fft.fftn(x, axes=[0, 1, 2], norm="ortho")
    k_u = k * mask
    b = np.fft.ifftn(k_u, axes=[0, 1, 2], norm="ortho")
    return b.real