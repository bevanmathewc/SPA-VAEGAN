
"""
Training script for SPA-VAEGAN (Structure-Preserving Adaptive VAE-GAN).

Warm-starts from the Baseline CVAE 10,000-step checkpoint.
Trains for 20,000 iterations with:
- Conditional PatchGAN Discriminator with Spectral Normalization & Hinge Loss
- Sobel Edge Structure Loss (lambda_e = 0.5)
- Dynamic Gradient-Ratio Adaptive Adversarial Weighting (delta = 0.1)
- Strict D/G gradient isolation
- LPIPS, PSNR and L1 validation
"""

import argparse
import os
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False

from models.cvae import CVAE
from models.discriminator import PatchDiscriminator

from src.config import load_config
from src.dataset import PatchDataset
from src.degradation import degrade
from src.losses import kl_loss, SobelEdge, edge_loss
from src.adaptive_weight import AdaptiveWeightTracker
from src.checkpointing import save_checkpoint, load_checkpoint
from src.logging_utils import TrainingMonitor


# =============================================================
# VALIDATION
# =============================================================

def validate_spa(
    G: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    lpips_model: torch.nn.Module = None,
    max_samples: int = 400
):
    """
    Computes validation PSNR, L1 and LPIPS under prior mode (z = 0).
    """

    G.eval()
    if lpips_model is not None:
        lpips_model.eval()

    total_l1 = 0.0
    total_mse = 0.0
    total_lpips = 0.0
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            hr = batch.to(
                device,
                non_blocking=True
            ).float() / 255.0

            lr = degrade(hr)

            # Prior-mode inference
            sr, _, _ = G(lr)

            sr_clamped = sr.float().clamp(0.0, 1.0)

            # Quantized output for PSNR and L1
            sr_quant = (
                sr_clamped * 255.0
            ).round() / 255.0

            mse = F.mse_loss(
                sr_quant,
                hr,
                reduction="none"
            ).flatten(1).mean(1)

            l1 = F.l1_loss(
                sr_quant,
                hr,
                reduction="none"
            ).flatten(1).mean(1)

            total_mse += mse.sum().item()
            total_l1 += l1.sum().item()

            if lpips_model is not None:
                lpips_value = lpips_model(
                    sr_clamped * 2.0 - 1.0,
                    hr * 2.0 - 1.0
                ).flatten(1).mean(1)
                total_lpips += lpips_value.sum().item()

            count += hr.shape[0]

            if count >= max_samples:
                break

    if count == 0:
        raise RuntimeError("Validation loader contains no samples.")

    mean_mse = total_mse / count
    mean_l1 = total_l1 / count
    mean_lpips = (total_lpips / count) if lpips_model is not None else 0.0

    psnr = min(
        100.0,
        10.0 * torch.log10(
            torch.tensor(
                1.0 / max(mean_mse, 1e-10)
            )
        ).item()
    )

    G.train()

    return {
        "val_l1": mean_l1,
        "val_psnr": psnr,
        "val_lpips": mean_lpips
    }


# =============================================================
# MAIN TRAINING FUNCTION
# =============================================================

def train_spa_vaegan(
    config_path: str = "configs/default.yaml",
    patches_dir: str = None
):

    # ---------------------------------------------------------
    # 1. Load configuration and select device
    # ---------------------------------------------------------

    cfg = load_config(config_path)

    s_cfg = cfg["spa_vaegan"]
    m_cfg = cfg["model"]
    d_cfg = cfg["dataset"]

    torch.manual_seed(cfg["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using compute device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---------------------------------------------------------
    # 2. Initialize LPIPS validation model (if available)
    # ---------------------------------------------------------

    lpips_model = None
    if HAS_LPIPS:
        try:
            print("Initializing LPIPS validation model...")
            lpips_model = lpips.LPIPS(net="alex").to(device)
            lpips_model.eval()
            for p in lpips_model.parameters():
                p.requires_grad_(False)
            print("LPIPS model initialized successfully.")
        except Exception as e:
            print(f"[Warning] Failed to initialize LPIPS: {e}. Skipping LPIPS validation.")
            lpips_model = None
    else:
        print("[Info] lpips package not installed. Continuing with PSNR and L1 validation.")

    # ---------------------------------------------------------
    # 3. Load patch datasets
    # ---------------------------------------------------------

    p_dir = patches_dir or d_cfg.get(
        "patches_dir",
        "dataset/patches"
    )

    train_npy = os.path.join(
        p_dir,
        "train_patches.npy"
    )

    val_npy = os.path.join(
        p_dir,
        "val_patches.npy"
    )

    if not os.path.exists(train_npy):
        raise FileNotFoundError(
            f"Train patch bank not found at {train_npy}. "
            "Run src/make_patches.py first."
        )

    train_dataset = PatchDataset(
        train_npy,
        is_train=True,
        crop_size=d_cfg["hr_patch_size"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=s_cfg["batch_size"],
        shuffle=True,
        num_workers=d_cfg.get("num_workers", 2),
        pin_memory=d_cfg.get("pin_memory", True),
        drop_last=True
    )

    val_loader = None

    if os.path.exists(val_npy):

        val_dataset = PatchDataset(
            val_npy,
            is_train=False,
            crop_size=d_cfg["hr_patch_size"]
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=s_cfg["batch_size"],
            shuffle=False,
            num_workers=1
        )

    else:
        print("[Warning] Validation patch bank not found.")

    # ---------------------------------------------------------
    # 4. Initialize generator and discriminator
    # ---------------------------------------------------------

    G = CVAE(
        zc=m_cfg["zc"],
        c=m_cfg["c"],
        n_blocks=m_cfg["n_blocks"]
    ).to(device)

    D = PatchDiscriminator(
        in_channels=6
    ).to(device)

    optG = torch.optim.Adam(
        G.parameters(),
        lr=s_cfg["lr_G"],
        betas=tuple(s_cfg["betas_G"])
    )

    optD = torch.optim.Adam(
        D.parameters(),
        lr=s_cfg["lr_D"],
        betas=tuple(s_cfg["betas_D"])
    )

    scalerG = torch.cuda.amp.GradScaler(
        enabled=(s_cfg["amp"] and device.type == "cuda")
    )

    scalerD = torch.cuda.amp.GradScaler(
        enabled=(s_cfg["amp"] and device.type == "cuda")
    )

    sobel = SobelEdge().to(device)

    # ---------------------------------------------------------
    # 5. Initialize adaptive weight tracker
    # ---------------------------------------------------------

    weight_tracker = AdaptiveWeightTracker(
        delta=s_cfg["delta"],
        lambda_max=s_cfg["lambda_max"],
        eps=s_cfg["eps_adv"]
    )

    # ---------------------------------------------------------
    # 6. Checkpoint directories
    # ---------------------------------------------------------

    chk_dir = s_cfg.get(
        "checkpoint_dir",
        "checkpoints/spa_vaegan"
    )

    local_chk_dir = s_cfg.get(
        "local_checkpoint_dir",
        "checkpoints/spa_vaegan"
    )

    os.makedirs(chk_dir, exist_ok=True)
    os.makedirs(local_chk_dir, exist_ok=True)

    last_pt = os.path.join(
        chk_dir,
        "last.pt"
    )

    start_iteration = 0
    best_psnr = 0.0

    # ---------------------------------------------------------
    # 7. Warm-start or resume training
    # ---------------------------------------------------------

    if os.path.exists(last_pt):

        print(
            f"Resuming SPA-VAEGAN from checkpoint: {last_pt}"
        )

        chk = load_checkpoint(
            last_pt,
            G,
            optG,
            scalerG,
            D,
            optD,
            scalerD,
            device=str(device)
        )

        start_iteration = chk["iteration"]

        best_psnr = chk.get(
            "best_psnr",
            0.0
        )

        weight_tracker.lam = chk.get("lam")

        print(
            f"Resumed at iteration {start_iteration} "
            f"with lambda: {weight_tracker.lam}"
        )

    else:
        # Candidate warmstarts in order of preference:
        # 1. SP-CVAE best (Edge-Preserving CVAE)
        # 2. Configured warmstart path
        # 3. Baseline 10k milestone
        candidates = [
            s_cfg.get("warmstart_checkpoint", ""),
            os.path.join(cfg.get("sp_cvae", {}).get("local_checkpoint_dir", "checkpoints/sp_cvae"), "best.pt"),
            s_cfg.get("alt_warmstart_checkpoint", ""),
            os.path.join(cfg.get("baseline", {}).get("local_checkpoint_dir", "checkpoints/baseline"), "baseline_it10000.pt"),
            os.path.join(cfg.get("baseline", {}).get("local_checkpoint_dir", "checkpoints/baseline"), "best.pt")
        ]

        target_path = next((p for p in candidates if p and os.path.exists(p)), None)

        if target_path:
            print(f"Initializing SPA-VAEGAN generator from warmstart milestone: {target_path}")
            load_checkpoint(target_path, G, device=str(device))
        else:
            print("[Warning] No warmstart milestone found. Initializing SPA-VAEGAN from scratch.")

    # ---------------------------------------------------------
    # 8. Initialize training monitor
    # ---------------------------------------------------------

    log_file = "results/logs/spa_vaegan.csv"

    monitor = TrainingMonitor(
        log_file,
        [
            "iteration",
            "step_time",
            "L_pix",
            "L_edge",
            "L_adv",
            "L_D",
            "D_real",
            "D_fake",
            "lambda_t",
            "raw_lambda",
            "norm_rec",
            "norm_adv",
            "val_l1",
            "val_psnr",
            "val_lpips"
        ]
    )

    # ---------------------------------------------------------
    # 9. Training configuration
    # ---------------------------------------------------------

    data_iter = iter(train_loader)

    total_iters = s_cfg["total_iterations"]

    lam_e = s_cfg["lambda_edge"]
    beta_kl = s_cfg["beta_kl"]

    amp = (
        s_cfg["amp"]
        and device.type == "cuda"
    )

    print(
        f"Beginning SPA-VAEGAN adversarial training: "
        f"{start_iteration} -> {total_iters} iterations..."
    )

    G.train()
    D.train()

    # ---------------------------------------------------------
    # 10. Main training loop
    # ---------------------------------------------------------

    for it in range(
        start_iteration + 1,
        total_iters + 1
    ):

        monitor.tic()

        try:
            batch = next(data_iter)

        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        hr = batch.to(
            device,
            non_blocking=True
        ).float() / 255.0

        lr = degrade(hr)

        lr_up = F.interpolate(
            lr,
            scale_factor=4,
            mode="bicubic",
            align_corners=False
        )

        # -----------------------------------------------------
        # Generator forward pass
        # -----------------------------------------------------

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=amp
        ):

            sr, mu, logvar = G(lr, hr)

        # -----------------------------------------------------
        # 10A. Discriminator update
        # -----------------------------------------------------

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=amp
        ):

            d_real = D(hr, lr_up)

            d_fake = D(
                sr.detach(),
                lr_up
            )

            loss_D = (
                F.relu(1.0 - d_real.float()).mean()
                +
                F.relu(1.0 + d_fake.float()).mean()
            )

        optD.zero_grad(set_to_none=True)

        if not torch.isfinite(loss_D):
            print(f"[Warning] Non-finite loss_D at iteration {it}: {loss_D.item()}. Skipping D update.")
        else:
            scalerD.scale(loss_D).backward()
            if amp:
                scalerD.unscale_(optD)
            torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=s_cfg.get("max_grad_norm", 5.0))
            scalerD.step(optD)
            scalerD.update()

        # -----------------------------------------------------
        # 10B. Generator update
        # -----------------------------------------------------

        for p in D.parameters():
            p.requires_grad_(False)

        try:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp
            ):
                l_adv = -D(
                    sr,
                    lr_up
                ).float().mean()

            l_pix = F.l1_loss(
                sr.float(),
                hr
            )

            l_edge = edge_loss(
                sobel,
                sr,
                hr
            )

            l_kl = kl_loss(
                mu,
                logvar
            )

            l_rec = (
                l_pix
                + lam_e * l_edge
            )

            # -------------------------------------------------
            # Stabilized Adversarial Weight with Warmup
            # -------------------------------------------------
            adv_warmup_steps = s_cfg.get("adv_warmup_steps", 1000)
            warmup_factor = min(1.0, max(0.0, float(it - start_iteration) / float(adv_warmup_steps)))

            if s_cfg.get("use_fixed_adv_weight", False):
                raw_val = s_cfg.get("fixed_adv_weight", 0.005)
                lam_use = raw_val * warmup_factor
                norm_rec = 0.0
                norm_adv = 0.0
            else:
                lam_use_raw, raw_val, norm_rec, norm_adv = (
                    weight_tracker.step(
                        l_rec=l_rec,
                        l_adv=l_adv,
                        ref_weight=G.dec.last.weight,
                        scaler=scalerG
                    )
                )
                # Apply warmup factor and enforce safety ceiling
                safe_cap = s_cfg.get("lambda_max", 0.02)
                lam_use = min(lam_use_raw * warmup_factor, safe_cap)

            loss_G = (
                l_rec
                + beta_kl * l_kl
                + lam_use * l_adv
            )

            optG.zero_grad(set_to_none=True)

            if not torch.isfinite(loss_G):
                print(f"[Warning] Non-finite loss_G at iteration {it}. Skipping G update.")
            else:
                scalerG.scale(loss_G).backward()
                if amp:
                    scalerG.unscale_(optG)
                torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=s_cfg.get("max_grad_norm", 5.0))
                scalerG.step(optG)
                scalerG.update()

        finally:

            # Always restore discriminator gradients.
            for p in D.parameters():
                p.requires_grad_(True)

        # -----------------------------------------------------
        # 11. Collect training metrics
        # -----------------------------------------------------

        metrics = {
            "L_pix": round(l_pix.item(), 5),
            "L_edge": round(l_edge.item(), 5),
            "L_adv": round(l_adv.item(), 5),
            "L_D": round(loss_D.item(), 5),

            "D_real": round(
                d_real.mean().item(),
                4
            ),

            "D_fake": round(
                d_fake.mean().item(),
                4
            ),

            "lambda_t": round(lam_use, 5),

            "raw_lambda": (
                round(raw_val, 5)
                if raw_val is not None
                else ""
            ),

            "norm_rec": round(norm_rec, 5),
            "norm_adv": round(norm_adv, 5)
        }

        # -----------------------------------------------------
        # 12. Regular logging
        # -----------------------------------------------------

        if (
            it % s_cfg["log_interval"] == 0
            or it == 1
        ):

            monitor.log_step(
                it,
                metrics,
                print_console=(
                    it % 500 == 0
                    or it == 1
                )
            )

        # -----------------------------------------------------
        # 13. Validation
        # -----------------------------------------------------

        if (
            val_loader is not None
            and (
                it % s_cfg["val_interval"] == 0
                or it == total_iters
            )
        ):

            val_results = validate_spa(
                G,
                val_loader,
                device,
                lpips_model
            )

            metrics.update(val_results)

            monitor.log_step(
                it,
                metrics,
                print_console=True
            )

            val_psnr = val_results["val_psnr"]

            # Current checkpoint selection: best PSNR.
            if val_psnr > best_psnr:

                best_psnr = val_psnr

                best_path = os.path.join(
                    chk_dir,
                    "best.pt"
                )

                local_best = os.path.join(
                    local_chk_dir,
                    "best.pt"
                )

                save_checkpoint(
                    best_path,
                    it,
                    G,
                    optG,
                    scalerG,
                    D,
                    optD,
                    scalerD,
                    lam=lam_use,
                    best_psnr=best_psnr,
                    config=cfg
                )

                save_checkpoint(
                    local_best,
                    it,
                    G,
                    optG,
                    scalerG,
                    D,
                    optD,
                    scalerD,
                    lam=lam_use,
                    best_psnr=best_psnr,
                    config=cfg
                )

                print(
                    f"New best validation PSNR: "
                    f"{best_psnr:.2f} dB (Saved best.pt)"
                )

        # -----------------------------------------------------
        # 14. Periodic checkpointing
        # -----------------------------------------------------

        if (
            it % s_cfg["save_interval"] == 0
            or it == total_iters
        ):

            save_checkpoint(
                last_pt,
                it,
                G,
                optG,
                scalerG,
                D,
                optD,
                scalerD,
                lam=lam_use,
                best_psnr=best_psnr,
                config=cfg
            )

            save_checkpoint(
                os.path.join(
                    local_chk_dir,
                    "last.pt"
                ),
                it,
                G,
                optG,
                scalerG,
                D,
                optD,
                scalerD,
                lam=lam_use,
                best_psnr=best_psnr,
                config=cfg
            )

    # ---------------------------------------------------------
    # 15. Finish training and export deployment model
    # ---------------------------------------------------------

    monitor.close()

    export_path = "checkpoints/spa_vaegan_G.pt"
    os.makedirs("checkpoints", exist_ok=True)
    clean_dict = {
        "state_dict": G.state_dict(),
        "iteration": total_iters,
        "best_psnr": best_psnr,
        "config": cfg
    }
    torch.save(clean_dict, export_path)
    print(f"[✓] SPA-VAEGAN training completed! Exported deployment model: {export_path}")


# =============================================================
# COMMAND LINE ENTRY POINT
# =============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml"
    )

    parser.add_argument(
        "--patches_dir",
        type=str,
        default=None
    )

    args = parser.parse_args()

    train_spa_vaegan(
        args.config,
        args.patches_dir
    )
