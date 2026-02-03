import numpy as np
from ..prepare_data import observe

import pdb


class ObserveTransform(object):
    def __init__(self):
        pass

    def __call__(self, img, tgt, mask_extend, rotations, distribution):        
        img = observe(img, mask_extend) + observe(tgt, 1 - mask_extend)

        index = np.random.choice(range(len(rotations)), p=distribution)

        rand_rot = rotations[index][0]
        rand_tilt = rotations[index][1]
        rand_psi = rotations[index][2]

        rot = np.array([rand_rot, rand_tilt, rand_psi, index])

        return img, rot
