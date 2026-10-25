



import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T


class MartensiteToBoundaryDataset(Dataset):
    def __init__(self, input_dir, target_dir, image_size=256,
                 augment=True, boundary_threshold=128):
        





        
        self.input_paths = sorted([
            os.path.join(input_dir, f) for f in os.listdir(input_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
        ])
        self.target_paths = sorted([
            os.path.join(target_dir, f) for f in os.listdir(target_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
        ])

        assert len(self.input_paths) == len(self.target_paths), \
            f"Input/target count mismatch: {len(self.input_paths)} vs {len(self.target_paths)}"

        self.image_size = image_size
        self.augment = augment
        self.threshold = boundary_threshold

        
        self.input_transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3)
        ])

    def __len__(self):
        return len(self.input_paths)

    def __getitem__(self, idx):
        
        inp = Image.open(self.input_paths[idx]).convert("RGB")

        
        tgt = Image.open(self.target_paths[idx]).convert("L")
        tgt = tgt.resize((self.image_size, self.image_size), Image.NEAREST)  
        tgt_arr = np.array(tgt)

        
        
        
        binary = (tgt_arr < self.threshold).astype(np.float32)

        
        if self.augment:
            inp, binary = self._augment(inp, binary)

        inp_tensor = self.input_transform(inp)  # [3,H,W] in [-1,1]
        tgt_tensor = torch.from_numpy(binary).unsqueeze(0)  # [1,H,W] in {0,1}

        return inp_tensor, tgt_tensor

    def _augment(self, inp_pil, tgt_arr):
        







        if random.random() < 0.5:
            inp_pil = inp_pil.transpose(Image.FLIP_LEFT_RIGHT)
            tgt_arr = np.fliplr(tgt_arr).copy()

        if random.random() < 0.5:
            inp_pil = inp_pil.transpose(Image.FLIP_TOP_BOTTOM)
            tgt_arr = np.flipud(tgt_arr).copy()

        k = random.randint(0, 3)
        if k > 0:
            inp_pil = inp_pil.rotate(90 * k)
            tgt_arr = np.rot90(tgt_arr, k).copy()

        return inp_pil, tgt_arr



def compute_boundary_ratio(target_dir, threshold=128):
    
    paths = [os.path.join(target_dir, f) for f in os.listdir(target_dir)
             if f.lower().endswith(('.png', '.jpg', '.tif'))]
    total_pos, total_pix = 0, 0
    for p in paths:
        arr = np.array(Image.open(p).convert("L"))
        total_pos += (arr < threshold).sum()
        total_pix += arr.size
    ratio = total_pos / total_pix
    print(f"Boundary pixel ratio: {ratio:.4f} ({ratio * 100:.2f}%)")
    print(f"Recommended FOCAL_ALPHA = {1 - ratio:.2f}")
    return ratio


if __name__ == "__main__":
    
    compute_boundary_ratio("./data/train/austenite_boundary")