import numpy as np
from multiprocessing import Pool
from skimage.transform import iradon


def simulate_noise(ang, size=1000, threads=32):
    angles = np.arange(ang[0], ang[1], 2)
    sinograms = np.random.normal(size=(size,int(size*1.4),len(angles)))
    
    angles = np.reshape(angles, [1, 1, -1]).repeat(size, axis=0)
    sinograms = np.concatenate([sinograms, angles], axis=1)
        
    start=int(size*0.2)
    with Pool(threads) as p:
        res = p.map(part_iradon_nofilter, sinograms)
    iradon_image = np.rot90(np.array(list(res), dtype=np.float32)[:,start:start+size,start:start+size], k=1 , axes=(0,1))
    return iradon_image

def part_iradon_nofilter(args):
    sinograms = args[:-1, :]
    angles = args[-1, :]
    output = iradon(sinograms, angles, filter=None)
    return output