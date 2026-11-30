"""
Training script for Structure-Preserving Conditional VAE (SP-CVAE).

Stage 2 in the Progressive Improvement Ladder:
- Adds normalized Sobel Edge Loss (lambda_edge = 0.5) to Baseline CVAE.
- Purely non-adversarial: 100% stable optimization with zero risk of GAN collapse.
- Directly resolves the VAE median blurriness bottleneck along structural boundaries.
- Can warm-start from baseline milestone (baseline_it10000.pt) or train from scratch.
- Produces an immediately usable high-quality model for the application (sp_cvae_G.pt).
"""

import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.cvae import CVAE
from src.config import load_config
from src.dataset import PatchDataset
from src.degradation import degrade
from src.losses import kl_loss, SobelEdge, edge_loss
from src.checkpointing import save_checkpoint, load_checkpoint
from src.logging_utils import TrainingMonitor


def validate_sp(
    G: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    sobel: SobelEdge,
    max_samples: int = 400
):
    """Computes validation PSNR, L1, and Sobel edge error under prior mode (z = 0)."""
    G.eval()
    total_l1 = 0.0
    total_mse = 0.0
    total_edge = 0.0
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            hr = batch.to(device, non_blocking=True).float() / 255.0
            lr = degrade(hr)
            sr, _, _ = G(lr)
            sr_quant = (sr.clamp(0.0, 1.0) * 255.0).round() / 255.0

            mse = F.mse_loss(sr_quant, hr, reduction="none").flatten(1).mean(1)
            l1 = F.l1_loss(sr_quant, hr, reduction="none").flatten(1).mean(1)
            e_loss = edge_loss(sobel, sr_quant, hr)

            total_mse += mse.sum().item()
            total_l1 += l1.sum().item()
            total_edge += e_loss.item() * hr.shape[0]
            count += hr.shape[0]
            if count >= max_samples:
                break

    mean_mse = total_mse / count
    mean_l1 = total_l1 / count
    mean_edge = total_edge / count
    psnr = min(100.0, 10.0 * torch.log10(torch.tensor(1.0 / max(mean_mse, 1e-10))).item())
    G.train()
    return {
        "val_l1": round(mean_l1, 5),
        "val_psnr": round(psnr, 2),
        "val_edge": round(mean_edge, 5)
    }


def train_sp_cvae(config_path: str = "configs/default.yaml", patches_dir: str = None):
    cfg = load_config(config_path)
    sp_cfg = cfg.get("sp_cvae", cfg.get("baseline"))
    m_cfg = cfg["model"]
    d_cfg = cfg["dataset"]

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    # Patch paths
    p_dir = patches_dir or d_cfg.get("patches_dir", "dataset/patches")
    train_npy = os.path.join(p_dir, "train_patches.npy")
    val_npy = os.path.join(p_dir, "val_patches.npy")

    if not os.path.exists(train_npy):
        raise FileNotFoundError(f"Train patch bank not found at {train_npy}. Run src/make_patches.py first.")

    train_dataset = PatchDataset(train_npy, is_train=True, crop_size=d_cfg["hr_patch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=sp_cfg["batch_size"],
        shuffle=True,
        num_workers=d_cfg.get("num_workers", 2),
        pin_memory=d_cfg.get("pin_memory", True),
        drop_last=True
    )

    val_loader = None
    if os.path.exists(val_npy):
        val_dataset = PatchDataset(val_npy, is_train=False, crop_size=d_cfg["hr_patch_size"])
        val_loader = DataLoader(val_dataset, batch_size=sp_cfg["batch_size"], shuffle=False, num_workers=1)

    # Initialize model, optimizer, GradScaler, Sobel filter
    G = CVAE(zc=m_cfg["zc"], c=m_cfg["c"], n_blocks=m_cfg["n_blocks"]).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=sp_cfg["lr"], betas=tuple(sp_cfg["betas"]))
    scalerG = torch.cuda.amp.GradScaler(enabled=(sp_cfg["amp"] and device.type == "cuda"))
    sobel = SobelEdge().to(device)

    # Checkpoint directories
    chk_dir = sp_cfg.get("checkpoint_dir", "checkpoints/sp_cvae")
    local_chk_dir = sp_cfg.get("local_checkpoint_dir", "checkpoints/sp_cvae")
    os.makedirs(chk_dir, exist_ok=True)
    os.makedirs(local_chk_dir, exist_ok=True)

    last_pt = os.path.join(chk_dir, "last.pt")
    start_iteration = 0
    best_psnr = 0.0

    # Resume or warm-start
    if os.path.exists(last_pt):
        print(f"Resuming SP-CVAE training from checkpoint: {last_pt}")
        chk = load_checkpoint(last_pt, G, optG, scalerG, device=str(device))
        start_iteration = chk["iteration"]
        best_psnr = chk.get("best_psnr", 0.0)
        print(f"Resumed at iteration {start_iteration} with best PSNR: {best_psnr:.2f} dB")
    else:
        warmstart_path = sp_cfg.get("warmstart_checkpoint", "")
        alt_warmstart = os.path.join(
            cfg.get("baseline", {}).get("local_checkpoint_dir", "checkpoints/baseline"),
            "baseline_it10000.pt"
        )
        target_path = warmstart_path if os.path.exists(warmstart_path) else alt_warmstart
        if os.path.exists(target_path):
            print(f"Warm-starting SP-CVAE from baseline milestone: {target_path}")
            load_checkpoint(target_path, G, device=str(device))
        else:
            print(f"[Info] Warmstart milestone not found at {target_path}. Training SP-CVAE from scratch.")

    # Logging monitor
    log_file = "results/logs/sp_cvae.csv"
    os.makedirs("results/logs", exist_ok=True)
    fieldnames = ["iteration", "step_time", "L_pix", "L_edge", "L_KL", "beta_t", "val_l1", "val_psnr", "val_edge"]
    monitor = TrainingMonitor(log_file, fieldnames)

    data_iter = iter(train_loader)
    total_iters = sp_cfg["total_iterations"]
    warmup_steps = sp_cfg["kl_warmup_steps"]
    beta_kl = sp_cfg["beta_kl"]
    lambda_edge = sp_cfg.get("lambda_edge", 0.5)

    print(f"Beginning SP-CVAE (Edge-Preserving) training: {start_iteration} -> {total_iters} iterations...")
    G.train()

    for it in range(start_iteration + 1, total_iters + 1):
        monitor.tic()
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        hr = batch.to(device, non_blocking=True).float() / 255.0
        lr = degrade(hr)

        # Dynamic KL warm-up
        beta_t = min(beta_kl, beta_kl * (it / float(warmup_steps)))

        optG.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(sp_cfg["amp"] and device.type == "cuda")):
            sr, mu, logvar = G(lr, hr)
            l_pix = F.l1_loss(sr.float(), hr)
            l_edge = edge_loss(sobel, sr, hr)
            l_kl = kl_loss(mu, logvar)
            loss_G = l_pix + lambda_edge * l_edge + beta_t * l_kl

        scalerG.scale(loss_G).backward()
        # Gradient clipping to ensure utmost stability
        if sp_cfg["amp"] and device.type == "cuda":
            scalerG.unscale_(optG)
        torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=5.0)

        scalerG.step(optG)
        scalerG.update()

        metrics = {
            "L_pix": round(l_pix.item(), 5),
            "L_edge": round(l_edge.item(), 5),
            "L_KL": round(l_kl.item(), 5),
            "beta_t": round(beta_t, 6)
        }

        # Regular logging
        if it % sp_cfg["log_interval"] == 0 or it == 1:
            monitor.log_step(it, metrics, print_console=(it % 500 == 0 or it == 1))

        # Validation
        if val_loader is not None and (it % sp_cfg["val_interval"] == 0 or it == total_iters):
            val_results = validate_sp(G, val_loader, device, sobel)
            metrics.update(val_results)
            monitor.log_step(it, metrics, print_console=True)

            val_psnr = val_results["val_psnr"]
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_path = os.path.join(chk_dir, "best.pt")
                local_best = os.path.join(local_chk_dir, "best.pt")
                save_checkpoint(best_path, it, G, optG, scalerG, best_psnr=best_psnr, config=cfg)
                save_checkpoint(local_best, it, G, optG, scalerG, best_psnr=best_psnr, config=cfg)
                print(f"[✓] New best validation PSNR: {best_psnr:.2f} dB (Saved best.pt)")

        # Periodic checkpointing
        if it % sp_cfg["save_interval"] == 0 or it == total_iters:
            save_checkpoint(last_pt, it, G, optG, scalerG, best_psnr=best_psnr, config=cfg)
            save_checkpoint(os.path.join(local_chk_dir, "last.pt"), it, G, optG, scalerG, best_psnr=best_psnr, config=cfg)

    monitor.close()

    # Automatically export stripped generator weights for direct app deployment
    export_path = "checkpoints/sp_cvae_G.pt"
    os.makedirs("checkpoints", exist_ok=True)
    clean_dict = {
        "state_dict": G.state_dict(),
        "iteration": total_iters,
        "best_psnr": best_psnr,
        "config": cfg
    }
    torch.save(clean_dict, export_path)
    print(f"[✓] SP-CVAE training completed! Exported deployment model: {export_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Structure-Preserving CVAE")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--patches_dir", type=str, default=None)
    args = parser.parse_args()
    train_sp_cvae(args.config, args.patches_dir)
