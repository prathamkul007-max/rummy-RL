import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from meldmaster.format import load_games
from meldmaster.imitation import extract_bc_samples_many
from meldmaster.rl.policy import RummyPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("bc_data"),
                        help="Path to a single .rummyb file or a directory of batch_*.rummyb files")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/bc_mindistopp.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    if args.data.is_dir():
        batch_files = sorted(args.data.glob("batch_*.rummyb"))
        if not batch_files:
            raise FileNotFoundError(f"No batch_*.rummyb files found in {args.data}")
        games = []
        for f in batch_files:
            games.extend(load_games(f))
    else:
        games = load_games(args.data)
    samples = extract_bc_samples_many(games)
    print(f"Loaded {len(games)} games → {len(samples['actions'])} samples")

    obs   = torch.from_numpy(samples["observations"])
    masks = torch.from_numpy(samples["action_masks"])
    acts  = torch.from_numpy(samples["actions"])

    loader = DataLoader(TensorDataset(obs, masks, acts),
                        batch_size=args.batch, shuffle=True, pin_memory=(device == "cuda"))

    model = RummyPolicy(hidden_dim=args.hidden).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=args.lr)

    acc = 0.0
    for epoch in tqdm(range(args.epochs), desc="Epochs"):
        total_loss = correct = n = 0
        model.train()
        for o, m, a in tqdm(loader, desc=f"Epoch {epoch+1}", leave=False):
            o, m, a = o.to(device), m.to(device), a.to(device)
            logits = model.actor_forward(o)
            logits = model.masked_logits(logits, m)
            loss = F.cross_entropy(logits, a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(a)
            correct += (logits.argmax(-1) == a).sum().item()
            n += len(a)
        acc = correct / n
        print(f"Epoch {epoch+1}/{args.epochs}  loss={total_loss/n:.4f}  acc={acc:.1%}")
        if acc > 0.80:
            print("Early stop: acc > 80% — overfitting the teacher. Saving current weights.")
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "config": {"hidden_dim": args.hidden},
        "bc_accuracy": acc,
    }, args.out)
    print(f"Saved → {args.out}  (target acc: 65–75%)")

if __name__ == "__main__":
    main()
