


import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')  


class TrainingVisualizer:
    

    def __init__(self, save_dir="./results/training_vis",
                 use_tensorboard=False, log_dir="./runs"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, "samples"), exist_ok=True)
        os.makedirs(os.path.join(save_dir, "curves"), exist_ok=True)

        
        self.history = {
            'epoch': [],
            'D_loss': [], 'G_gan': [],
            'bce': [], 'dice': [], 'l1': [],
            'val_epoch': [],
            'precision': [], 'recall': [], 'f1': [], 'iou': []
        }

        # TensorBoard
        self.use_tb = use_tensorboard
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir)
                print(f"✓ TensorBoard logs: {log_dir}")
            except ImportError:
                print("⚠ TensorBoard is not installed; skipping. Install with: pip install tensorboard")
                self.use_tb = False

    
    @torch.no_grad()
    def visualize_samples(self, gen, val_loader, device, epoch,
                          num_samples=4, threshold=0.5):
        


        gen.eval()

        
        samples = []
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            prob = gen(x)  # [B,1,H,W] in [0,1]

            for i in range(min(x.size(0), num_samples - len(samples))):
                samples.append({
                    'input': x[i].cpu(),
                    'gt': y[i].cpu(),
                    'prob': prob[i].cpu(),
                })
            if len(samples) >= num_samples:
                break

        
        n = len(samples)
        fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
        if n == 1:
            axes = axes.reshape(1, -1)

        for i, s in enumerate(samples):
            
            inp = (s['input'] * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()
            gt = s['gt'].squeeze().numpy()  # [H,W] in {0,1}
            prob = s['prob'].squeeze().numpy()  # [H,W] in [0,1]
            binary = (prob > threshold).astype(np.float32)  # [H,W] in {0,1}

            
            gt_show = 1 - gt
            binary_show = 1 - binary

            axes[i, 0].imshow(inp)
            axes[i, 0].set_title("Input (IPF)" if i == 0 else "")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(gt_show, cmap='gray', vmin=0, vmax=1)
            axes[i, 1].set_title("Ground Truth" if i == 0 else "")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(prob, cmap='hot', vmin=0, vmax=1)
            axes[i, 2].set_title("Probability" if i == 0 else "")
            axes[i, 2].axis("off")

            axes[i, 3].imshow(binary_show, cmap='gray', vmin=0, vmax=1)
            axes[i, 3].set_title(f"Predicted (thr={threshold})" if i == 0 else "")
            axes[i, 3].axis("off")

        plt.suptitle(f"Epoch {epoch}", fontsize=14, y=1.00)
        plt.tight_layout()

        save_path = os.path.join(self.save_dir, "samples", f"epoch_{epoch:04d}.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"  💾 Visualization saved: {save_path}")

        
        if self.use_tb:
            for i, s in enumerate(samples):
                inp_t = (s['input'] * 0.5 + 0.5).clamp(0, 1)
                self.writer.add_image(f"sample_{i}/input", inp_t, epoch)
                self.writer.add_image(f"sample_{i}/gt", s['gt'], epoch)
                self.writer.add_image(f"sample_{i}/prob", s['prob'], epoch)

        gen.train()

    
    def update_train(self, epoch, D_loss, G_gan, bce, dice, l1):
        self.history['epoch'].append(epoch)
        self.history['D_loss'].append(D_loss)
        self.history['G_gan'].append(G_gan)
        self.history['bce'].append(bce)
        self.history['dice'].append(dice)
        self.history['l1'].append(l1)

        if self.use_tb:
            self.writer.add_scalar('Loss/D', D_loss, epoch)
            self.writer.add_scalar('Loss/G_gan', G_gan, epoch)
            self.writer.add_scalar('Loss/BCE', bce, epoch)
            self.writer.add_scalar('Loss/Dice', dice, epoch)
            self.writer.add_scalar('Loss/L1', l1, epoch)

    def update_val(self, epoch, metrics):
        self.history['val_epoch'].append(epoch)
        self.history['precision'].append(metrics['precision'])
        self.history['recall'].append(metrics['recall'])
        self.history['f1'].append(metrics['f1'])
        self.history['iou'].append(metrics['iou'])

        if self.use_tb:
            for k, v in metrics.items():
                self.writer.add_scalar(f'Val/{k}', v, epoch)

    
    def plot_loss_curves(self):
        if len(self.history['epoch']) < 2:
            return

        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        epochs = self.history['epoch']

        # D loss
        axes[0, 0].plot(epochs, self.history['D_loss'], 'b-', label='D')
        axes[0, 0].set_title('Discriminator Loss')
        axes[0, 0].set_xlabel('Epoch');
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)

        # G gan loss
        axes[0, 1].plot(epochs, self.history['G_gan'], 'r-', label='G_GAN')
        axes[0, 1].set_title('Generator GAN Loss')
        axes[0, 1].set_xlabel('Epoch');
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)

        # BCE
        axes[0, 2].plot(epochs, self.history['bce'], 'g-', label='BCE')
        axes[0, 2].set_title('Focal BCE Loss')
        axes[0, 2].set_xlabel('Epoch');
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].grid(True, alpha=0.3)

        # Dice
        axes[1, 0].plot(epochs, self.history['dice'], 'm-', label='Dice')
        axes[1, 0].set_title('Dice Loss')
        axes[1, 0].set_xlabel('Epoch');
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)

        # L1
        axes[1, 1].plot(epochs, self.history['l1'], 'c-', label='L1')
        axes[1, 1].set_title('L1 Loss')
        axes[1, 1].set_xlabel('Epoch');
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].grid(True, alpha=0.3)

        
        axes[1, 2].plot(epochs, self.history['D_loss'], 'b-', label='D', alpha=0.7)
        axes[1, 2].plot(epochs, self.history['G_gan'], 'r-', label='G_GAN', alpha=0.7)
        axes[1, 2].plot(epochs, self.history['dice'], 'm-', label='Dice', alpha=0.7)
        axes[1, 2].set_title('All Losses')
        axes[1, 2].set_xlabel('Epoch');
        axes[1, 2].set_ylabel('Loss')
        axes[1, 2].legend();
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, "curves", "loss_curves.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()

    
    def plot_metric_curves(self):
        if len(self.history['val_epoch']) < 2:
            return

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        epochs = self.history['val_epoch']

        ax.plot(epochs, self.history['precision'], 'b-o', label='Precision', markersize=4)
        ax.plot(epochs, self.history['recall'], 'r-s', label='Recall', markersize=4)
        ax.plot(epochs, self.history['f1'], 'g-^', label='F1', markersize=4, linewidth=2)
        ax.plot(epochs, self.history['iou'], 'm-d', label='IoU', markersize=4, linewidth=2)

        ax.set_title('Validation Metrics', fontsize=14)
        ax.set_xlabel('Epoch');
        ax.set_ylabel('Score')
        ax.set_ylim(0, 1)
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)

        
        best_idx = np.argmax(self.history['f1'])
        best_epoch = epochs[best_idx]
        best_f1 = self.history['f1'][best_idx]
        ax.annotate(f'Best F1={best_f1:.3f}\n@epoch {best_epoch}',
                    xy=(best_epoch, best_f1),
                    xytext=(best_epoch, best_f1 - 0.15),
                    fontsize=10, ha='center',
                    arrowprops=dict(arrowstyle='->', color='green'))

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, "curves", "val_metrics.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()

    def close(self):
        if self.use_tb:
            self.writer.close()