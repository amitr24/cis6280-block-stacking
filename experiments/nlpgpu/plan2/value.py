"""Progress scorer on the frozen world model's latents (the planner's scoring function, not the policy or world model).

Inputs: a normalised latent, elapsed time (count head only) and a noise level. Two predictions, ensemble of K MLPs:
  count  how many boxes the run ends with (0-4), from this latent at this time
  ttg    blocks left until all four boxes are stacked (learned from completed runs only)
"""
import torch
from torch import nn

BINS, BIN = 45, 8            # ttg classes of 8 blocks (4 s)
HORIZON = 359                # blocks per episode
SIGMA = .02                  # noise level assumed when planning


def sigma_feature(s):
    return (torch.log10(s.clamp_min(.002))+2)/1.0


def mlp(d_in, d_out, hidden, drop):
    layers, d = [], d_in
    for _ in range(3):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop)]
        d = hidden
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class Value(nn.Module):
    def __init__(self, dim=192, k=4, hidden=512, drop=.2):
        super().__init__()
        self.args = dict(dim=dim, k=k, hidden=hidden, drop=drop)
        self.count = nn.ModuleList(mlp(dim+2, 5, hidden, drop) for _ in range(k))
        self.ttg = nn.ModuleList(mlp(dim+1, BINS, hidden, drop) for _ in range(k))
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('std', torch.ones(dim))

    def norm(self, z):
        return (z.float()-self.mean)/self.std

    def logits(self, x, t, s):
        """x normalised latents (N, D); t blocks elapsed (N,); s sigma (N,) -> (K, N, 5), (K, N, BINS)"""
        f = sigma_feature(s)[:, None]
        a, b = torch.cat([x, t[:, None]/HORIZON, f], 1), torch.cat([x, f], 1)
        return torch.stack([m(a) for m in self.count]), torch.stack([m(b) for m in self.ttg])

    @torch.no_grad()
    def forward(self, z, t):
        """Raw latents (..., D) and elapsed blocks (...) -> expected count and ttg per ensemble member, (K, ...)"""
        shape = z.shape[:-1]
        x, t = self.norm(z).reshape(-1, z.shape[-1]), t.reshape(-1).float().clamp(0, HORIZON)
        c, g = self.logits(x, t, torch.full_like(t, SIGMA))
        c = (c.softmax(-1)*torch.arange(5, device=z.device)).sum(-1)
        g = (g.softmax(-1)*((torch.arange(BINS, device=z.device)+.5)*BIN)).sum(-1)
        return c.view(-1, *shape), g.view(-1, *shape)


def load_value(path, device):
    d = torch.load(path, map_location=device, weights_only=True)
    v = Value(**d['args']).to(device)
    v.load_state_dict(d['state'])
    return v.eval().requires_grad_(False)
