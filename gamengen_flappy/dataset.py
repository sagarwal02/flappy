import os, glob, random, math, numpy as np
from typing import Tuple, List, Dict
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

def load_episode(path: str):
    ep = np.load(path)
    frames = ep["frames"]    # (T, H, W, 3) uint8
    actions = ep["actions"]  # (T,) int
    return frames, actions

class FlappyEpisodeDataset(Dataset):
    """
    Teacher-forcing pairs (context frames & action tokens -> next frame) from saved episodes.
    VAE encoding happens in the training loop (so we can consistently apply SD's scaling).
    """
    def __init__(self, data_dir: str, image_size: int = 128,
                 context_frames: int = 4, action_horizon: int = 16,
                 cond_drop_prob: float = 0.1):
        super().__init__()
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npz episodes in {data_dir}")
        self.context = context_frames
        self.action_horizon = action_horizon
        self.cond_drop_prob = cond_drop_prob

        self.to_tensor = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size), interpolation=Image.BICUBIC),
            transforms.ToTensor(),  # [0,1]
        ])

    def __len__(self):
        # approximate length as sum of (T - context - 1) over episodes; here we sample online
        return 1000000  # virtually infinite sampler

    def __getitem__(self, idx):
        # sample a random episode and a valid time index
        ep_path = random.choice(self.files)
        frames, actions = load_episode(ep_path)
        T = len(frames)
        if T <= self.context + 1:
            return self.__getitem__(idx)  # resample

        t = random.randint(self.context, T - 2)  # predict frame at t+1
        # slice frames
        ctx_imgs = frames[t - self.context + 1 : t + 1]  # K frames ending at t
        target_img = frames[t + 1]

        # slice actions (last L steps ending at t); pad left with 0 (noop)
        L = self.action_horizon
        start_a = max(0, t - L + 1)
        pad = L - (t - start_a + 1)
        act_seq = actions[start_a : t + 1]
        if pad > 0:
            act_seq = np.concatenate([np.zeros(pad, dtype=np.int64), act_seq])
        assert len(act_seq) == L

        # random conditional drop for CFG-like training (drop context with prob p)
        use_ctx = (random.random() > self.cond_drop_prob)
        ctx_imgs_tensor = torch.stack([self.to_tensor(img) for img in ctx_imgs]) if use_ctx else None

        # convert to tensors
        target_tensor = self.to_tensor(target_img)  # (3,H,W)
        act_tensor = torch.from_numpy(act_seq.astype(np.int64))  # (L,)

        sample = {
            "context_imgs": ctx_imgs_tensor,  # (K,3,H,W) or None
            "target_img": target_tensor,      # (3,H,W)
            "actions": act_tensor,            # (L,)
            "use_context": torch.tensor(1 if use_ctx else 0, dtype=torch.int64),
        }
        return sample
