"""
Training and Validation Engine for CardioRespNet.
Executes reproducible training experiments on the approved patient split:
- Trains on BIDMC Train partition ONLY (30 patients, 37 recordings)
- Validates on BIDMC Validation partition ONLY (8 patients, 8 recordings)
- Strictly excludes BIDMC Test and CapnoBase Benchmark from evaluation
- Evaluates Gaussian NLL, MAE, RMSE, Bias, and Uncertainty metrics
- Implements Early Stopping, Checkpoint saving, and diagnostic plot generation
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent.parent.parent / "logs" / ".matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings
from src.models.multimodal_rr_net import CardioRespNet
from src.models.loss import CardioRespMultiTaskLoss
from src.models.dataset import get_bidmc_dataloaders


class CardioRespTrainer:
    """
    Orchestrates the training, validation, checkpointing, and evaluation
    of CardioRespNet for Milestone 3B.
    """

    def __init__(
        self,
        experiment_name: str = "cardiorespnet_bidmc_v1",
        batch_size: int = 16,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 25,
        early_stopping_patience: int = 7,
        weight_rr: float = 1.0,
        weight_phase: float = 0.25,
        seed: int = 42,
        device: Optional[str] = None
    ):
        self.experiment_name = experiment_name
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.weight_rr = weight_rr
        self.weight_phase = weight_phase
        self.seed = seed

        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Output experiment directory
        self.output_dir = PROJECT_ROOT / "experiments" / self.experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._set_seed(self.seed)

        # Initialize Model, Loss, Optimizer
        self.model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2).to(self.device)
        self.criterion = CardioRespMultiTaskLoss(weight_rr=weight_rr, weight_phase=weight_phase).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max_epochs, eta_min=1e-5)

        logger.info(f"Initialized CardioRespTrainer on device: {self.device} (GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'})")
        logger.info(f"Model trainable parameters: {self.model.count_parameters():,}")
        logger.info(f"Output directory: {self.output_dir}")

    def _set_seed(self, seed: int):
        """Sets deterministic random seed."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Runs one training epoch."""
        self.model.train()
        total_loss_accum = 0.0
        rr_loss_accum = 0.0
        phase_loss_accum = 0.0
        n_batches = 0

        for batch in train_loader:
            ecg = batch["ecg"].to(self.device)
            ppg = batch["ppg"].to(self.device)
            # Targets
            batch_targets = {
                "rr_target": batch["rr_target"].to(self.device),
                "rr_mask": batch["rr_mask"].to(self.device),
                "phase_target": batch["phase_target"].to(self.device),
                "phase_mask": batch["phase_mask"].to(self.device)
            }

            self.optimizer.zero_grad()
            outputs = self.model(ecg, ppg)
            loss_dict = self.criterion(outputs, batch_targets)

            loss = loss_dict["total_loss"]
            loss.backward()

            # Gradient clipping for recurrent stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss_accum += loss.item()
            rr_loss_accum += loss_dict["rr_loss"].item()
            phase_loss_accum += loss_dict["phase_loss"].item()
            n_batches += 1

        return {
            "train_total_loss": total_loss_accum / max(1, n_batches),
            "train_rr_loss": rr_loss_accum / max(1, n_batches),
            "train_phase_loss": phase_loss_accum / max(1, n_batches)
        }

    def validate(self, val_loader: DataLoader) -> Dict[str, Any]:
        """
        Runs validation on BIDMC Validation partition only.
        Computes multi-task loss and clinical regression metrics on valid windows.
        """
        self.model.eval()
        total_loss_accum = 0.0
        rr_loss_accum = 0.0
        phase_loss_accum = 0.0
        n_batches = 0

        y_true_list = []
        y_pred_list = []
        uncertainty_list = []
        pause_flags = []
        rec_ids = []
        win_indices = []

        with torch.no_grad():
            for batch in val_loader:
                ecg = batch["ecg"].to(self.device)
                ppg = batch["ppg"].to(self.device)
                batch_targets = {
                    "rr_target": batch["rr_target"].to(self.device),
                    "rr_mask": batch["rr_mask"].to(self.device),
                    "phase_target": batch["phase_target"].to(self.device),
                    "phase_mask": batch["phase_mask"].to(self.device)
                }

                outputs = self.model(ecg, ppg)
                loss_dict = self.criterion(outputs, batch_targets)

                total_loss_accum += loss_dict["total_loss"].item()
                rr_loss_accum += loss_dict["rr_loss"].item()
                phase_loss_accum += loss_dict["phase_loss"].item()
                n_batches += 1

                # Collect metrics for valid RR windows
                pred_rr = outputs["rr_pred"].cpu().numpy().flatten()
                log_var = outputs["log_variance"].cpu().numpy().flatten()
                target_rr = batch["rr_target"].numpy().flatten()
                rr_mask = batch["rr_mask"].numpy().flatten()
                pauses = batch["pause_flag"].numpy().flatten()

                for i in range(len(rr_mask)):
                    if rr_mask[i] > 0.5:  # Valid target
                        y_true_list.append(target_rr[i])
                        y_pred_list.append(pred_rr[i])
                        # std = sqrt(exp(log_var))
                        sigma = np.sqrt(np.exp(np.clip(log_var[i], -4.0, 4.0)))
                        uncertainty_list.append(sigma)
                        pause_flags.append(pauses[i])
                        rec_ids.append(batch["record_id"][i])
                        win_indices.append(int(batch["window_index"][i]))

        y_true = np.array(y_true_list)
        y_pred = np.array(y_pred_list)
        errors = y_pred - y_true
        abs_errors = np.abs(errors)

        mae = float(np.mean(abs_errors)) if len(abs_errors) > 0 else np.nan
        rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) > 0 else np.nan
        bias = float(np.mean(errors)) if len(errors) > 0 else np.nan
        std_error = float(np.std(errors)) if len(errors) > 0 else np.nan
        mean_uncertainty = float(np.mean(uncertainty_list)) if len(uncertainty_list) > 0 else np.nan

        # Correlation
        if len(y_true) > 1 and np.std(y_true) > 1e-6 and np.std(y_pred) > 1e-6:
            pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])
        else:
            pearson_r = 0.0

        return {
            "val_total_loss": total_loss_accum / max(1, n_batches),
            "val_rr_loss": rr_loss_accum / max(1, n_batches),
            "val_phase_loss": phase_loss_accum / max(1, n_batches),
            "val_mae": mae,
            "val_rmse": rmse,
            "val_bias": bias,
            "val_std_error": std_error,
            "val_pearson_r": pearson_r,
            "val_mean_uncertainty": mean_uncertainty,
            "val_evaluated_windows": len(y_true),
            # Detailed prediction records for diagnostic plotting
            "predictions_dict": {
                "y_true": y_true,
                "y_pred": y_pred,
                "uncertainties": np.array(uncertainty_list),
                "pause_flags": np.array(pause_flags),
                "record_ids": rec_ids,
                "window_indices": win_indices
            }
        }

    def fit(self) -> Dict[str, Any]:
        """
        Executes full training pipeline with early stopping.
        """
        train_loader, val_loader, stats = get_bidmc_dataloaders(
            batch_size=self.batch_size,
            augment_train=True,
            seed=self.seed
        )

        history: List[Dict[str, Any]] = []
        best_val_mae = float("inf")
        best_epoch = 0
        patience_counter = 0
        best_val_predictions: Optional[Dict[str, Any]] = None

        start_time = time.time()
        logger.info(f"Starting training for {self.max_epochs} epochs...")

        for epoch in range(1, self.max_epochs + 1):
            t_epoch_start = time.time()
            train_metrics = self.train_epoch(train_loader)
            val_results = self.validate(val_loader)
            self.scheduler.step()

            current_lr = self.scheduler.get_last_lr()[0]
            val_mae = val_results["val_mae"]
            t_epoch_dur = time.time() - t_epoch_start

            record = {
                "epoch": epoch,
                "lr": current_lr,
                "train_total_loss": train_metrics["train_total_loss"],
                "train_rr_loss": train_metrics["train_rr_loss"],
                "train_phase_loss": train_metrics["train_phase_loss"],
                "val_total_loss": val_results["val_total_loss"],
                "val_rr_loss": val_results["val_rr_loss"],
                "val_phase_loss": val_results["val_phase_loss"],
                "val_mae": val_mae,
                "val_rmse": val_results["val_rmse"],
                "val_bias": val_results["val_bias"],
                "val_std_error": val_results["val_std_error"],
                "val_pearson_r": val_results["val_pearson_r"],
                "val_mean_uncertainty": val_results["val_mean_uncertainty"],
                "epoch_time_s": t_epoch_dur
            }
            history.append(record)

            logger.info(
                f"Epoch {epoch:02d}/{self.max_epochs:02d} [{t_epoch_dur:.1f}s] - "
                f"Train Loss: {train_metrics['train_total_loss']:.4f} | "
                f"Val Loss: {val_results['val_total_loss']:.4f} | "
                f"Val MAE: {val_mae:.2f} bpm | Val RMSE: {val_results['val_rmse']:.2f} bpm | "
                f"Val r: {val_results['val_pearson_r']:.3f}"
            )

            # Checkpoint saving based on validation MAE
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_epoch = epoch
                patience_counter = 0
                best_val_predictions = val_results["predictions_dict"]

                checkpoint_data = {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_mae": val_mae,
                    "val_rmse": val_results["val_rmse"],
                    "val_pearson_r": val_results["val_pearson_r"],
                    "config": {
                        "batch_size": self.batch_size,
                        "lr": self.lr,
                        "weight_decay": self.weight_decay,
                        "weight_rr": self.weight_rr,
                        "weight_phase": self.weight_phase,
                        "seed": self.seed
                    },
                    "dataset_stats": stats
                }
                checkpoint_path = self.output_dir / "best_checkpoint.pt"
                torch.save(checkpoint_data, checkpoint_path)
                logger.info(f"--> Saved new best model checkpoint (Val MAE: {val_mae:.2f} bpm) to {checkpoint_path}")
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    logger.info(f"Early stopping triggered at epoch {epoch} (no improvement for {self.early_stopping_patience} epochs).")
                    break

        total_train_time = time.time() - start_time
        logger.info(f"Training completed in {total_train_time:.1f}s. Best epoch: {best_epoch} with Val MAE: {best_val_mae:.2f} bpm.")

        # Save History CSV
        df_history = pd.DataFrame(history)
        history_csv_path = self.output_dir / "training_history.csv"
        df_history.to_csv(history_csv_path, index=False)

        # Save Configuration
        config_path = self.output_dir / "training_config.json"
        config_data = {
            "experiment_name": self.experiment_name,
            "architecture": "CardioRespNet",
            "seed": self.seed,
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "weight_rr": self.weight_rr,
            "weight_phase": self.weight_phase,
            "max_epochs": self.max_epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "total_train_time_sec": total_train_time,
            "dataset_stats": stats
        }
        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2)

        # Generate Plots
        self._plot_loss_curves(df_history)
        if best_val_predictions is not None:
            self._plot_validation_diagnostics(best_val_predictions, best_val_mae)

        # Save final summary
        summary = {
            "best_epoch": best_epoch,
            "best_val_mae_bpm": best_val_mae,
            "best_val_rmse_bpm": float(df_history.loc[df_history["epoch"] == best_epoch, "val_rmse"].values[0]),
            "best_val_bias_bpm": float(df_history.loc[df_history["epoch"] == best_epoch, "val_bias"].values[0]),
            "best_val_std_error_bpm": float(df_history.loc[df_history["epoch"] == best_epoch, "val_std_error"].values[0]),
            "best_val_pearson_r": float(df_history.loc[df_history["epoch"] == best_epoch, "val_pearson_r"].values[0]),
            "total_epochs_trained": len(df_history),
            "total_time_seconds": total_train_time,
            "checkpoint_path": str(self.output_dir / "best_checkpoint.pt"),
            "dataset_stats": stats
        }
        with open(self.output_dir / "experiment_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        return summary

    def _plot_loss_curves(self, df: pd.DataFrame):
        """Generates training and validation loss curves."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Total Loss
        axes[0].plot(df["epoch"], df["train_total_loss"], label="Train Total", color="#1f77b4", lw=2)
        axes[0].plot(df["epoch"], df["val_total_loss"], label="Val Total", color="#ff7f0e", lw=2, linestyle="--")
        axes[0].set_title("Total Multi-Task Loss", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        # RR NLL Loss
        axes[1].plot(df["epoch"], df["train_rr_loss"], label="Train RR NLL", color="#2ca02c", lw=2)
        axes[1].plot(df["epoch"], df["val_rr_loss"], label="Val RR NLL", color="#d62728", lw=2, linestyle="--")
        axes[1].set_title("Continuous RR NLL Loss", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("NLL Loss")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        # Phase MSE Loss
        axes[2].plot(df["epoch"], df["train_phase_loss"], label="Train Phase MSE", color="#9467bd", lw=2)
        axes[2].plot(df["epoch"], df["val_phase_loss"], label="Val Phase MSE", color="#8c564b", lw=2, linestyle="--")
        axes[2].set_title("Auxiliary Respiratory Phase Profile MSE", fontsize=12, fontweight="bold")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("MSE Loss")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

        plt.tight_layout()
        plot_path = self.output_dir / "loss_curves.png"
        fig.savefig(plot_path, dpi=300)
        plt.close(fig)
        logger.info(f"Loss curves saved to {plot_path}")

    def _plot_validation_diagnostics(self, preds: Dict[str, Any], best_mae: float):
        """Generates validation scatter and error distribution plots."""
        y_true = preds["y_true"]
        y_pred = preds["y_pred"]
        uncertainties = preds["uncertainties"]
        errors = y_pred - y_true

        # 1. Prediction vs Reference Scatter Plot
        fig, ax = plt.subplots(figsize=(7, 7))
        scatter = ax.scatter(y_true, y_pred, c=uncertainties, cmap="viridis", alpha=0.75, edgecolors="none", s=35)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label("Predicted Uncertainty $\\sigma$ (bpm)", fontsize=10)

        # Identity line
        min_val = min(float(np.min(y_true)), float(np.min(y_pred))) - 2
        max_val = max(float(np.max(y_true)), float(np.max(y_pred))) + 2
        ax.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", lw=1.5, label="Identity ($y = x$)")
        ax.fill_between([min_val, max_val], [min_val - 2, max_val - 2], [min_val + 2, max_val + 2], color="red", alpha=0.1, label="$\\pm 2$ bpm Error Band")

        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.set_xlabel("Reference Respiratory Rate (Annotator 1, bpm)", fontsize=11)
        ax.set_ylabel("CardioRespNet Predicted RR (bpm)", fontsize=11)
        ax.set_title(f"Validation Predicted vs Reference RR (Best MAE: {best_mae:.2f} bpm)", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

        plt.tight_layout()
        scatter_path = self.output_dir / "val_predictions_scatter.png"
        fig.savefig(scatter_path, dpi=300)
        plt.close(fig)

        # 2. Error Distribution Plot
        fig, ax = plt.subplots(figsize=(8, 5))
        counts, bins, patches = ax.hist(errors, bins=25, density=True, alpha=0.6, color="#1f77b4", edgecolor="black")

        # Mean and std lines
        mean_err = np.mean(errors)
        std_err = np.std(errors)
        ax.axvline(mean_err, color="red", linestyle="--", lw=2, label=f"Bias: {mean_err:.2f} bpm")
        ax.axvline(mean_err - std_err, color="black", linestyle=":", lw=1.5, label=f"$\\pm 1\\sigma$: {std_err:.2f} bpm")
        ax.axvline(mean_err + std_err, color="black", linestyle=":", lw=1.5)

        ax.set_title("Validation Prediction Error Distribution ($\\hat{y} - y$)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Error in Respiratory Rate (bpm)", fontsize=11)
        ax.set_ylabel("Probability Density", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        dist_path = self.output_dir / "val_error_distribution.png"
        fig.savefig(dist_path, dpi=300)
        plt.close(fig)

        logger.info(f"Diagnostic plots saved to {scatter_path} and {dist_path}")


if __name__ == "__main__":
    trainer = CardioRespTrainer(
        experiment_name="cardiorespnet_bidmc_v1",
        batch_size=16,
        lr=1e-3,
        weight_decay=1e-4,
        max_epochs=20,
        early_stopping_patience=6,
        seed=42
    )
    results = trainer.fit()
    print("Training Results Summary:")
    print(json.dumps(results, indent=2))
