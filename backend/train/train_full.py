# backend/train/train_full.py
import argparse, os, torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn, torch.optim as optim
import numpy as np
from backend.models.fusion import FusionModel

class NpzDataset(Dataset):
    def __init__(self, manifest_file):
        self.rows = [l.strip().split(',') for l in open(manifest_file)]
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        path,label = self.rows[idx]
        d = np.load(path)
        return torch.tensor(d['stats']).float(), torch.tensor(d['imgs']).float(), torch.tensor(int(label)).long()

def train(args):
    ds = NpzDataset(args.manifest)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    model = FusionModel(n_classes=args.num_classes, K=args.K)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for stats, imgs, labels in dl:
            stats = stats.to(device); imgs = imgs.to(device); labels = labels.to(device)
            logits, gates = model(stats, imgs)
            loss = loss_fn(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        avg = total_loss / len(dl)
        print(f"Epoch {epoch} avg_loss {avg:.4f}")
        # checkpoint
        ckpt = {'model': model.state_dict(), 'config': {'K': args.K, 'n_classes': args.num_classes}}
        torch.save(ckpt, os.path.join(args.output, f'ckpt_epoch{epoch}.pth'))
    # final torchscript export (CPU-friendly)
    model.eval()
    example_stats = torch.randn(1,8,4).to(device)
    example_imgs = torch.randn(1,8,1,args.input_size,args.input_size).to(device)
    traced = torch.jit.trace(model, (example_stats, example_imgs))
    traced.save(os.path.join(args.output, 'fusion_ts.pt'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--K', type=int, default=3)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--input_size', type=int, default=224)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    train(args)
