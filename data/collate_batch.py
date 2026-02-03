import numpy as np


class TrainBatchCollator(object):
    """
    From a list of samples from the dataset,
    returns the batched images and targets.
    This should be passed to the DataLoader
    """

    def __init__(self, size_divisible=0):
        self.size_divisible = size_divisible

    def __call__(self, batch):
        transposed_batch = list(zip(*batch))

        img = np.stack(transposed_batch[0])
        rot = np.stack(transposed_batch[1])
        mask_wedge = np.stack(transposed_batch[2])

        return img, rot, mask_wedge

class UpdateBatchCollator(object):
    """
    From a list of samples from the dataset,
    returns the batched images and targets.
    This should be passed to the DataLoader
    """

    def __init__(self, size_divisible=0):
        self.size_divisible = size_divisible

    def __call__(self, batch):
        transposed_batch = list(zip(*batch))
        
        img = np.stack(transposed_batch[0])
        tgt = np.stack(transposed_batch[1])
        mask_wedge = np.stack(transposed_batch[2])
        img_path = np.stack(transposed_batch[3])

        return img, tgt, mask_wedge, img_path


class TestBatchCollator(object):
    """
    From a list of samples from the dataset,
    returns the batched images and targets.
    This should be passed to the DataLoader
    """

    def __init__(self, size_divisible=0):
        self.size_divisible = size_divisible

    def __call__(self, batch):
        transposed_batch = list(zip(*batch))
        
        img = np.stack(transposed_batch[0])
        coords = np.stack(transposed_batch[1])

        return img, coords
