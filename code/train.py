


import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm

from config import Config
from models import UNetGenerator, Discriminator
from dataset import MartensiteToBoundaryDataset
from losses import BoundaryGANLoss
from utils import save_checkpoint, load_checkpoint, evaluate_boundary, print_metrics
from visualizer import TrainingVisualizer


def main(resume_from=None):
    cfg = Config()
    device = cfg.DEVICE
    print(f"Using device: {device}")

    
    train_set = MartensiteToBoundaryDataset(
        input_dir=cfg.TRAIN_INPUT_DIR,
        target_dir=cfg.TRAIN_TARGET_DIR,
        image_size=cfg.IMAGE_SIZE,
        augment=True,
        boundary_threshold=cfg.BOUNDARY_THRESHOLD
    )
    val_set = MartensiteToBoundaryDataset(
        input_dir=cfg.VAL_INPUT_DIR,
        target_dir=cfg.VAL_TARGET_DIR,
        image_size=cfg.IMAGE_SIZE,
        augment=False,
        boundary_threshold=cfg.BOUNDARY_THRESHOLD
    )

    train_loader = DataLoader(
        train_set, batch_size=cfg.BATCH_SIZE,
        shuffle=True, num_workers=cfg.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.BATCH_SIZE,
        shuffle=False, num_workers=cfg.NUM_WORKERS, pin_memory=True
    )

    
    vis_train_loader = DataLoader(
        train_set, batch_size=cfg.VIS_NUM_SAMPLES,
        shuffle=False, num_workers=0, pin_memory=True
    )

    print(f"Training set: {len(train_set)}  Validation set: {len(val_set)}")

    
    gen = UNetGenerator(
        in_channels=cfg.IN_CHANNELS,
        out_channels=cfg.OUT_CHANNELS,
        features=cfg.FEATURES_GEN,
        image_size=cfg.IMAGE_SIZE
    ).to(device)

    disc = Discriminator(
        in_channels_x=cfg.IN_CHANNELS,
        in_channels_y=cfg.OUT_CHANNELS,
        features=cfg.FEATURES_DISC
    ).to(device)

    
    opt_G = Adam(gen.parameters(), lr=cfg.LR_G, betas=(cfg.BETA1, cfg.BETA2))
    opt_D = Adam(disc.parameters(), lr=cfg.LR_D, betas=(cfg.BETA1, cfg.BETA2))

    bce_logits = nn.BCEWithLogitsLoss()
    boundary_loss = BoundaryGANLoss(
        w_bce=cfg.W_BCE,
        w_dice=cfg.W_DICE,
        w_l1=cfg.W_L1,
        w_cldice=cfg.W_CLDICE,
        alpha=cfg.FOCAL_ALPHA,
        gamma=cfg.FOCAL_GAMMA,
        use_input_guide=cfg.USE_INPUT_GUIDE,
        input_guide_gain=cfg.INPUT_GUIDE_GAIN,
        input_guide_threshold=cfg.INPUT_GUIDE_THRESHOLD,
        input_guide_gamma=cfg.INPUT_GUIDE_GAMMA,
        input_guide_blur=cfg.INPUT_GUIDE_BLUR,
        input_guide_neg_ratio=cfg.INPUT_GUIDE_NEG_RATIO
    )

    
    visualizer = TrainingVisualizer(
        save_dir=cfg.VIS_DIR,
        use_tensorboard=cfg.USE_TENSORBOARD,
        log_dir=cfg.TB_LOG_DIR
    )

    
    start_epoch = 0
    if resume_from:
        start_epoch = load_checkpoint(resume_from, gen, opt_G, device) + 1
        disc_path = resume_from.replace('gen_', 'disc_')
        if os.path.exists(disc_path):
            load_checkpoint(disc_path, disc, opt_D, device)

    
    best_f1 = 0.0

    
    print("\n--- Initial state visualization ---")
    visualizer.visualize_samples(
        gen, val_loader, device, epoch=0,
        num_samples=cfg.VIS_NUM_SAMPLES,
        threshold=cfg.INFER_THRESHOLD
    )

    for epoch in range(start_epoch, cfg.NUM_EPOCHS):
        gen.train()
        disc.train()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.NUM_EPOCHS}")
        epoch_losses = {'D': 0, 'G_gan': 0, 'bce': 0, 'dice': 0, 'l1': 0, 'cldice': 0}

        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            
            with torch.no_grad():
                y_fake = gen(x)
            D_real = disc(x, y)
            D_fake = disc(x, y_fake)
            loss_D = 0.5 * (
                    bce_logits(D_real, torch.ones_like(D_real)) +
                    bce_logits(D_fake, torch.zeros_like(D_fake))
            )
            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            
            y_fake = gen(x)
            D_fake = disc(x, y_fake)
            loss_G_gan = bce_logits(D_fake, torch.ones_like(D_fake))
            loss_G_bdy, loss_dict = boundary_loss(y_fake, y, x)
            loss_G = cfg.LAMBDA_GAN * loss_G_gan + cfg.LAMBDA_BDY * loss_G_bdy
            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            epoch_losses['D'] += loss_D.item()
            epoch_losses['G_gan'] += loss_G_gan.item()
            epoch_losses['bce'] += loss_dict['bce']
            epoch_losses['dice'] += loss_dict['dice']
            epoch_losses['l1'] += loss_dict['l1']
            epoch_losses['cldice'] += loss_dict['cldice']

            pbar.set_postfix({
                'D': f"{loss_D.item():.3f}",
                'G': f"{loss_G_gan.item():.3f}",
                'Dice': f"{loss_dict['dice']:.3f}"
            })

        
        n = len(train_loader)
        avg = {k: v / n for k, v in epoch_losses.items()}
        print(f"[Epoch {epoch + 1}] "
              f"D={avg['D']:.3f}  G_gan={avg['G_gan']:.3f}  "
              f"BCE={avg['bce']:.3f}  Dice={avg['dice']:.3f}  "
              f"L1={avg['l1']:.3f}  ClDice={avg['cldice']:.3f}")

        visualizer.update_train(
            epoch + 1, avg['D'], avg['G_gan'], avg['bce'], avg['dice'], avg['l1']
        )

        if (epoch + 1) % cfg.CURVE_UPDATE_EVERY == 0:
            visualizer.plot_loss_curves()

        
        if (epoch + 1) % cfg.VAL_EVERY == 0:
            metrics = evaluate_boundary(gen, val_loader, device,
                                        threshold=cfg.INFER_THRESHOLD)
            print_metrics(metrics, prefix="  [Val] ")

            visualizer.update_val(epoch + 1, metrics)
            visualizer.plot_metric_curves()

            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                save_checkpoint(gen, opt_G, epoch,
                                os.path.join(cfg.CHECKPOINT_DIR, "gen_best.pth"))
                save_checkpoint(disc, opt_D, epoch,
                                os.path.join(cfg.CHECKPOINT_DIR, "disc_best.pth"))
                print(f"  ★ New best F1={best_f1:.3f}")

        
        if (epoch + 1) % cfg.VIS_EVERY == 0:
            print(f"  🎨 Generating visualization for Epoch {epoch + 1}...")

            
            visualizer.visualize_samples(
                gen, val_loader, device, epoch=epoch + 1,
                num_samples=cfg.VIS_NUM_SAMPLES,
                threshold=cfg.INFER_THRESHOLD
            )

            
            if cfg.VIS_TRAIN_SAMPLES:
                original_dir = visualizer.save_dir
                visualizer.save_dir = cfg.VIS_TRAIN_DIR
                os.makedirs(os.path.join(cfg.VIS_TRAIN_DIR, "samples"), exist_ok=True)

                visualizer.visualize_samples(
                    gen, vis_train_loader, device, epoch=epoch + 1,
                    num_samples=cfg.VIS_NUM_SAMPLES,
                    threshold=cfg.INFER_THRESHOLD
                )

                visualizer.save_dir = original_dir

        
        if (epoch + 1) % cfg.SAVE_EVERY == 0:
            save_checkpoint(gen, opt_G, epoch,
                            os.path.join(cfg.CHECKPOINT_DIR, f"gen_epoch_{epoch + 1}.pth"))
            save_checkpoint(disc, opt_D, epoch,
                            os.path.join(cfg.CHECKPOINT_DIR, f"disc_epoch_{epoch + 1}.pth"))

    
    print(f"\n{'=' * 50}")
    print(f"Training complete! Best F1: {best_f1:.3f}")
    print(f"{'=' * 50}")

    visualizer.plot_loss_curves()
    visualizer.plot_metric_curves()
    visualizer.visualize_samples(
        gen, val_loader, device, epoch=cfg.NUM_EPOCHS,
        num_samples=cfg.VIS_NUM_SAMPLES,
        threshold=cfg.INFER_THRESHOLD
    )
    visualizer.close()

    print(f"\nVisualization results saved:")
    print(f"  📁 {cfg.VIS_DIR}/          (Validation set)")
    if cfg.VIS_TRAIN_SAMPLES:
        print(f"  📁 {cfg.VIS_TRAIN_DIR}/     (Training set)")


if __name__ == "__main__":
    main(resume_from=None)