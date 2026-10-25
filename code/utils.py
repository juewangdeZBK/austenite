


import os
import torch


def save_checkpoint(model, optimizer, epoch, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
    }, filename)
    print(f"✓ Saved: {filename}")


def load_checkpoint(filename, model, optimizer=None, device="cuda"):
    ckpt = torch.load(filename, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    if optimizer and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    print(f"✓ Loaded: {filename}")
    return ckpt.get("epoch", 0)



@torch.no_grad()
def evaluate_boundary(gen, val_loader, device, threshold=0.5):
    


    gen.eval()
    tp = fp = fn = tn = 0

    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        pred = (gen(x) > threshold).float()  # [B,1,H,W] 0/1

        tp += ((pred == 1) & (y == 1)).sum().item()
        fp += ((pred == 1) & (y == 0)).sum().item()
        fn += ((pred == 0) & (y == 1)).sum().item()
        tn += ((pred == 0) & (y == 0)).sum().item()

    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)

    metrics = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'accuracy': accuracy
    }
    gen.train()
    return metrics


def print_metrics(metrics, prefix=""):
    print(f"{prefix}P={metrics['precision']:.3f}  "
          f"R={metrics['recall']:.3f}  "
          f"F1={metrics['f1']:.3f}  "
          f"IoU={metrics['iou']:.3f}")