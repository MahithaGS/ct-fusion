import torch, torch.nn as nn, torch.optim as optim
from backend.models.fusion import FusionModel
import numpy as np

def generate_dummy_batch(B=2, S=8, H=224, W=224, n_classes=2):
    imgs = np.random.randn(B,S,1,H,W).astype(np.float32)
    stats = np.random.randn(B,S,4).astype(np.float32)
    labels = np.random.randint(0,n_classes,(B,))
    return torch.tensor(stats), torch.tensor(imgs), torch.tensor(labels)

def train():
    model = FusionModel(n_classes=2, K=3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    opt = optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(2):
        stats, imgs, labels = generate_dummy_batch()
        stats = stats.to(device)
        imgs = imgs.to(device)
        labels = labels.to(device)
        logits, gates = model(stats, imgs)
        loss = loss_fn(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"ep {ep} loss {loss.item():.4f}")

if __name__ == '__main__':
    train()
