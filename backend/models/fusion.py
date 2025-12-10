import torch
import torch.nn as nn
import timm

class WindowMLP(nn.Module):
    def __init__(self, in_dim=4, K=3):
        super().__init__()
        self.K = K
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, K*2)
        )
    def forward(self, stats):
        out = self.mlp(stats)
        out = out.view(-1, self.K, 2)
        return out

def diff_window(imgs, wl_ww):
    B, C, H, W = imgs.shape
    K = wl_ww.shape[1]
    imgs_k = imgs.repeat(1, K, 1, 1)
    imgs_k = imgs_k.view(B*K, C, H, W)
    return imgs_k

class FiLMAdapter(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.fc = nn.Linear(8, feat_dim*2)
    def forward(self, x, cond):
        gamma_beta = self.fc(cond).view(x.size(0), -1, 1, 1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return x * (1 + gamma) + beta

class SharedBackbone(nn.Module):
    def __init__(self, backbone_name='convnext_tiny', out_dim=384):
        super().__init__()
        self.net = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool='')
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = getattr(self.net, 'num_features', 768)
        self.fc = nn.Linear(feat_dim, out_dim)
        self.film = FiLMAdapter(out_dim)
    def forward(self, x, cond=None):
        feat = self.net.forward_features(x)
        if feat.dim()==2:
            z = self.fc(feat)
        else:
            z = self.pool(feat).flatten(1)
            z = self.fc(z)
        return z

class CrossAttentionBlock(nn.Module):
    def __init__(self, dim=384, heads=6):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
    def forward(self, q, kv):
        out, _ = self.attn(q, kv, kv)
        out = self.norm(out + q)
        out2 = self.ff(out)
        return out + out2

class GatedMIL(nn.Module):
    def __init__(self, in_dim=384, hidden=256, n_classes=2):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(in_dim, 1), nn.Sigmoid())
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes)
        )
    def forward(self, slice_embeddings):
        gates = self.gate(slice_embeddings)
        weighted = (gates * slice_embeddings).sum(dim=1) / (gates.sum(dim=1)+1e-6)
        logits = self.fc(weighted)
        return logits, gates.squeeze(-1)

class FusionModel(nn.Module):
    def __init__(self, n_classes=2, K=3):
        super().__init__()
        self.window_mlp = WindowMLP(in_dim=4, K=K)
        self.backbone = SharedBackbone('convnext_tiny', out_dim=384)
        self.cross = CrossAttentionBlock(dim=384, heads=6)
        self.mil = GatedMIL(in_dim=384, hidden=256, n_classes=n_classes)
    def forward(self, stats, imgs):
        B,S,_,_ = imgs.shape[0], imgs.shape[1], imgs.shape[2], imgs.shape[3]
        B_S = B * S
        imgs_flat = imgs.view(B_S, 1, imgs.shape[-2], imgs.shape[-1])
        stats_flat = stats.view(B_S, -1)
        wlww = self.window_mlp(stats_flat)
        imgs_k = diff_window(imgs_flat, wlww)
        emb = self.backbone(imgs_k)
        D = emb.shape[-1]
        emb = emb.view(B_S, -1, D).mean(dim=1)
        emb = emb.view(B, S, D)
        logits, gates = self.mil(emb)
        return logits, gates
