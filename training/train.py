import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.AlphaZero import AlphaZeroModel
from config.paths import PROCESSED_DIR, SUPERVISED_MODEL_PATH, LOGS_DIR

# Note: the earlier left-right "augmentation" was removed. It mirrored the board
# horizontally but transformed the move label with a 180-degree rotation, so half of
# the augmented samples had the wrong target. Chess is also not left-right symmetric
# once castling is involved, so no augmentation is applied.


# ===================================================================
#  STREAMING DATASET (RAM-friendly)
# ===================================================================
class ShardedIterableDataset(IterableDataset):
    def __init__(self, folder, prefix, shuffle=False, seed=None):
        self.folder = folder
        self.prefix = prefix
        self.shuffle = shuffle
        self.seed = seed

        # Търсим файлове, които започват с "train_states_" или "val_states_"
        self.state_files = sorted(
            f for f in os.listdir(folder)
            if f.startswith(f"{prefix}_states_") and f.endswith(".npy")
        )
        self.policy_files = sorted(
            f for f in os.listdir(folder)
            if f.startswith(f"{prefix}_policies_") and f.endswith(".npy")
        )
        self.value_files = sorted(
            f for f in os.listdir(folder)
            if f.startswith(f"{prefix}_values_") and f.endswith(".npy")
        )

        assert len(self.state_files) > 0, f"No files found in {folder} with prefix '{prefix}'!"
        assert len(self.state_files) == len(self.policy_files) == len(self.value_files)

        self.num_shards = len(self.state_files)
        print(f"[STREAM] Dataset '{prefix}' in '{folder}': {self.num_shards} shards found.")

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        shard_order = rng.permutation(self.num_shards) if self.shuffle else range(self.num_shards)
        for i in shard_order:
            s_path = os.path.join(self.folder, self.state_files[i])
            p_path = os.path.join(self.folder, self.policy_files[i])
            v_path = os.path.join(self.folder, self.value_files[i])

            try:
                states = np.load(s_path, mmap_mode="r")
                policies = np.load(p_path, mmap_mode="r")
                values = np.load(v_path, mmap_mode="r")
            except Exception as e:
                print(f"Skipping corrupted file {s_path}: {e}")
                continue

            # Positions inside a shard are stored game by game; shuffle them so a
            # batch is not made of consecutive moves from the same few games.
            order = rng.permutation(states.shape[0]) if self.shuffle else range(states.shape[0])
            for j in order:
                # NHWC -> CHW
                s = torch.tensor(
                    states[j].transpose(2, 0, 1),
                    dtype=torch.float32
                )

                pi_idx = int(np.argmax(policies[j]))
                p = torch.tensor(pi_idx, dtype=torch.long)
                v = torch.tensor(values[j], dtype=torch.float32)

                yield s, p, v


# ===================================================================
# TRAINING LOOP
# ===================================================================
def main():
    parser = argparse.ArgumentParser()
    # Стандартната директория е project_root/data/processed
    default_data_dir = str(PROCESSED_DIR)

    parser.add_argument("--data_dir", default=default_data_dir)
    # Saved where the RL pipeline looks for its supervised starting point.
    parser.add_argument("--save", default=str(SUPERVISED_MODEL_PATH))

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    writer = SummaryWriter(log_dir=str(LOGS_DIR / "supervised_streaming"))

    # --- ТУК Е ГОЛЯМАТА ПРОМЯНА ---
    # Сочим към правилните подпапки и ползваме правилния префикс ("train", не "train_labeled")
    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    print(f"Loading Training Data from: {train_dir}")
    train_ds = ShardedIterableDataset(train_dir, "train", shuffle=True)

    print(f"Loading Validation Data from: {val_dir}")
    val_ds = ShardedIterableDataset(val_dir, "val", shuffle=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch)

    model = AlphaZeroModel().to(device)

    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Scheduler: Cosine decay
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-5
    )

    CE = nn.CrossEntropyLoss()
    MSE = nn.MSELoss()

    best_loss = float("inf")

    print("\n========================================")
    print("      TRAINING STARTED (Supervised)")
    print("========================================\n")

    for ep in range(1, args.epochs + 1):
        # ---------------- TRAIN ----------------
        model.train()
        t_loss = t_acc = batches = 0

        for s, pi_idx, v in train_loader:
            s, pi_idx, v = s.to(device), pi_idx.to(device), v.to(device)
            opt.zero_grad()

            logits, v_out = model(s)
            v_out = v_out.squeeze()

            loss_p = CE(logits, pi_idx)
            loss_v = MSE(v_out, v)
            loss = loss_p + loss_v

            loss.backward()
            opt.step()

            t_loss += loss.item()
            t_acc += (logits.argmax(1) == pi_idx).float().mean().item()
            batches += 1

            # Print progress every 100 batches to know it's alive
            if batches % 100 == 0:
                print(f"  Ep {ep} | Batch {batches} | Loss {loss.item():.4f}", end="\r")

        if batches > 0:
            t_loss /= batches
            t_acc /= batches

        # Step scheduler
        scheduler.step()

        # ---------------- VAL ----------------
        model.eval()
        v_loss = v_acc = v_batches = 0

        with torch.no_grad():
            for s, pi_idx, v in val_loader:
                s, pi_idx, v = s.to(device), pi_idx.to(device), v.to(device)

                logits, v_out = model(s)
                v_out = v_out.squeeze()

                loss_p = CE(logits, pi_idx)
                loss_v = MSE(v_out, v)
                loss = loss_p + loss_v

                v_loss += loss.item()
                v_acc += (logits.argmax(1) == pi_idx).float().mean().item()
                v_batches += 1

        if v_batches > 0:
            v_loss /= v_batches
            v_acc /= v_batches

        print(f"\n[Epoch {ep}] "
              f"Train loss={t_loss:.4f} acc={t_acc:.4f} | "
              f"Val loss={v_loss:.4f} acc={v_acc:.4f} | "
              f"LR={scheduler.get_last_lr()[0]:.6f}")

        writer.add_scalar("train/loss", t_loss, ep)
        writer.add_scalar("train/acc", t_acc, ep)
        writer.add_scalar("val/loss", v_loss, ep)
        writer.add_scalar("val/acc", v_acc, ep)

        # Save checkpoint if improved
        if v_loss < best_loss:
            best_loss = v_loss
            # Увери се, че папката съществува преди запис
            os.makedirs(os.path.dirname(args.save), exist_ok=True)
            torch.save(model.state_dict(), args.save)
            print(f"   ✓ New best model saved to {args.save}")

    writer.close()


if __name__ == "__main__":
    main()