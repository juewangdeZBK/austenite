








import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import Config
from models import UNetGenerator
from utils import load_checkpoint


def make_cosine_window(patch_size=256, overlap=128):
    w = np.ones(patch_size, dtype=np.float32)
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, overlap, dtype=np.float32)))
    w[:overlap] = ramp
    w[-overlap:] = ramp[::-1]
    return np.outer(w, w).astype(np.float32)


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


@torch.no_grad()
def predict_patch_tta(gen, x, use_tta=True):
    


    if not use_tta:
        prob = gen(x)
        return torch.logit(prob.clamp(1e-6, 1 - 1e-6))

    aug_ops = [
        (lambda z: z, lambda z: z),
        (lambda z: torch.flip(z, dims=[3]), lambda z: torch.flip(z, dims=[3])),      
        (lambda z: torch.flip(z, dims=[2]), lambda z: torch.flip(z, dims=[2])),      
        (lambda z: torch.flip(z, dims=[2, 3]), lambda z: torch.flip(z, dims=[2, 3])) 
    ]

    logit_sum = 0
    for fwd, inv in aug_ops:
        prob = gen(fwd(x))
        prob = inv(prob)
        logit = torch.logit(prob.clamp(1e-6, 1 - 1e-6))
        logit_sum = logit_sum + logit

    return logit_sum / len(aug_ops)


def postprocess_probability(prob_map, low_thr=0.35, high_thr=0.55,
                            close_radius=1, thin=True, line_width=1):
    






    try:
        from skimage.filters import apply_hysteresis_threshold
        from skimage.morphology import (binary_closing, binary_dilation,
                                         disk, thin as sk_thin)

        binary = apply_hysteresis_threshold(prob_map, low_thr, high_thr)

        if close_radius > 0:
            binary = binary_closing(binary, footprint=disk(close_radius))

        if thin:
            binary = sk_thin(binary)

        
        if line_width is not None and line_width > 1:
            
            
            if not thin:
                binary = sk_thin(binary)
            
            radius = max(1, (int(line_width) - 1) // 2)
            binary = binary_dilation(binary, footprint=disk(radius))

        return binary.astype(np.uint8)

    except ImportError:
        print("⚠ scikit-image is not installed; falling back to a single threshold. Install with: pip install scikit-image")
        binary = (prob_map > high_thr).astype(np.uint8)

        
        if line_width is not None and line_width > 1:
            try:
                from scipy.ndimage import binary_dilation as ndi_dilation
                radius = max(1, (int(line_width) - 1) // 2)
                size = 2 * radius + 1
                structure = np.ones((size, size), dtype=bool)
                binary = ndi_dilation(binary.astype(bool),
                                      structure=structure).astype(np.uint8)
            except ImportError:
                print("⚠ scipy is also not installed; unable to adjust line width.")
        return binary


def inference_large_smooth(
    input_image_path,
    checkpoint_path,
    output_path="./results/v3/big_boundary.png",
    patch_size=256,
    overlap=128,
    low_threshold=0.35,
    high_threshold=0.55,
    use_tta=True,
    close_radius=1,
    thin=True,
    line_width=1,        
    show=True
):
    cfg = Config()
    device = cfg.DEVICE

    gen = UNetGenerator(
        in_channels=cfg.IN_CHANNELS,
        out_channels=cfg.OUT_CHANNELS,
        features=cfg.FEATURES_GEN,
        image_size=patch_size
    ).to(device)
    load_checkpoint(checkpoint_path, gen, device=device)
    gen.eval()

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize([0.5] * cfg.IN_CHANNELS, [0.5] * cfg.IN_CHANNELS)
    ])

    
    big_img = Image.open(input_image_path).convert("RGB")
    W, H = big_img.size
    print(f"Large image size: {W} × {H}")

    stride = patch_size - overlap
    assert stride > 0, "overlap must be smaller than patch_size"

    pad_W = 0 if W <= patch_size else \
        ((W - patch_size + stride - 1) // stride) * stride + patch_size - W
    pad_H = 0 if H <= patch_size else \
        ((H - patch_size + stride - 1) // stride) * stride + patch_size - H

    if pad_W > 0 or pad_H > 0:
        arr = np.array(big_img)
        arr = np.pad(arr, ((0, pad_H), (0, pad_W), (0, 0)), mode='reflect')
        big_img_pad = Image.fromarray(arr)
    else:
        big_img_pad = big_img

    Wp, Hp = big_img_pad.size
    xs = list(range(0, Wp - patch_size + 1, stride))
    ys = list(range(0, Hp - patch_size + 1, stride))
    print(f"Patch grid: {len(ys)} × {len(xs)} = {len(xs) * len(ys)}")

    logit_acc = np.zeros((Hp, Wp), dtype=np.float32)
    weight_acc = np.zeros((Hp, Wp), dtype=np.float32)
    feather = make_cosine_window(patch_size, overlap)

    with torch.no_grad():
        pbar = tqdm(total=len(xs) * len(ys), desc="Inference")
        for upper in ys:
            for left in xs:
                patch = big_img_pad.crop((left, upper, left + patch_size, upper + patch_size))
                x = transform(patch).unsqueeze(0).to(device)

                logit = predict_patch_tta(gen, x, use_tta=use_tta)
                logit_np = logit.squeeze().cpu().numpy()

                logit_acc[upper:upper + patch_size, left:left + patch_size] += logit_np * feather
                weight_acc[upper:upper + patch_size, left:left + patch_size] += feather
                pbar.update(1)
        pbar.close()

    logit_map = logit_acc / np.maximum(weight_acc, 1e-8)
    logit_map = logit_map[:H, :W]
    prob_map = sigmoid_np(logit_map)

    binary = postprocess_probability(
        prob_map,
        low_thr=low_threshold,
        high_thr=high_threshold,
        close_radius=close_radius,
        thin=thin,
        line_width=line_width      
    )

    
    display = ((1 - binary) * 255).astype(np.uint8)
    output_img = Image.fromarray(display, mode='L')

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    output_img.save(output_path)
    print(f"✓ Saved: {output_path}  (line width={line_width})")

    prob_vis = (prob_map * 255).astype(np.uint8)
    Image.fromarray(prob_vis, mode='L').save(
        os.path.splitext(output_path)[0] + "_prob.png"
    )

    if show:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(big_img)
        axes[0].set_title("Input")
        axes[0].axis("off")

        axes[1].imshow(prob_map, cmap='hot', vmin=0, vmax=1)
        axes[1].set_title("Probability Map")
        axes[1].axis("off")

        axes[2].imshow(output_img, cmap='gray')
        axes[2].set_title(f"Boundary\n(low={low_threshold}, high={high_threshold}, lw={line_width})")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(os.path.splitext(output_path)[0] + "_compare.png", dpi=100)
        plt.show()

    return output_img


if __name__ == "__main__":
    inference_large_smooth(
        input_image_path="./original_images/1.bmp",
        checkpoint_path="./checkpoints_stable_v3/stable_best.pth",
        output_path="./results/v3/big_boundary_smooth.png",
        patch_size=256,
        overlap=128,
        low_threshold=0.35,
        high_threshold=0.55,
        use_tta=True,
        close_radius=1,
        thin=True,
        line_width=5,      
        show=True
    )