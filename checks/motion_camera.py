"""Use the paper's affine displacement definition on development clips only."""
import numpy as np
import torch

from splitv.camera_motion import clip_motion
from .motion_cache import ROOT
from .motion_features import development
from .ucf_details import CAMERA


if __name__=="__main__":
    torch.set_num_threads(3)
    with np.load(CAMERA) as z:
        threshold = np.nanquantile(z["train_cam"],2/3)
    offsets = [clip_motion(x)[0].numpy() for i in range(16) for x in development("ucf101",i).split(8)]
    np.savez_compressed(ROOT/"camera_train.npz",displacement=np.concatenate(offsets),high=threshold)
