"""Small gradient-trained sequence models: LSTM, Transformer and a selective state-space model."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


class LSTM(nn.Module):
    def __init__(self, V, d=128, out=None):
        super().__init__()
        self.e = nn.Embedding(V, d)
        self.r = nn.LSTM(d, d, 2, batch_first=True)
        self.o = nn.Linear(d, out or V)

    def h(self, x):
        return self.r(self.e(x))[0]

    def forward(self, x):
        return self.o(self.h(x))


class Transformer(nn.Module):
    def __init__(self, V, d=128, out=None, heads=4, layers=2, T=512):
        super().__init__()
        self.e, self.p = nn.Embedding(V, d), nn.Embedding(T, d)
        l = nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, batch_first=True, norm_first=True)
        self.b = nn.TransformerEncoder(l, layers, enable_nested_tensor=False)
        self.n, self.o = nn.LayerNorm(d), nn.Linear(d, out or V)

    def h(self, x):
        T = x.shape[1]
        m = torch.triu(torch.full((T, T), -math.inf), 1)
        return self.n(self.b(self.e(x) + self.p(torch.arange(T)), mask=m, is_causal=True))

    def forward(self, x):
        return self.o(self.h(x))


class S6(nn.Module):
    """Selective state-space block (Gu and Dao), plain sequential scan."""

    def __init__(self, d, n=16, k=4):
        super().__init__()
        e = 2 * d
        self.i, self.o = nn.Linear(d, 2 * e), nn.Linear(e, d)
        self.c = nn.Conv1d(e, e, k, padding=k - 1, groups=e)
        self.x, self.dt = nn.Linear(e, 2 * n + 1), nn.Parameter(torch.zeros(e, 1))
        self.w = nn.Linear(1, e)
        self.A = nn.Parameter(torch.log(torch.arange(1, n + 1).float()).repeat(e, 1))
        self.D, self.nm, self.n = nn.Parameter(torch.ones(e)), nn.LayerNorm(d), n
        nn.init.constant_(self.w.bias, -3.0)

    def forward(self, z):
        u, g = self.i(self.nm(z)).chunk(2, -1)
        T = u.shape[1]
        u = F.silu(self.c(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, B, C = self.x(u).split([1, self.n, self.n], -1)
        dt = F.softplus(self.w(dt)).unsqueeze(-1)
        A = torch.exp(-dt * torch.exp(self.A))
        BU = dt * B.unsqueeze(2) * u.unsqueeze(-1)
        h, ys = torch.zeros_like(A[:, 0]), []
        for a, b, c in zip(A.unbind(1), BU.unbind(1), C.unsqueeze(2).unbind(1)):
            h = a * h + b
            ys.append((h * c).sum(-1))
        y = torch.stack(ys, 1) + u * self.D
        return z + self.o(y * F.silu(g))


class Mamba(nn.Module):
    def __init__(self, V, d=64, out=None, layers=2):
        super().__init__()
        self.e = nn.Embedding(V, d)
        self.b = nn.Sequential(*[S6(d) for _ in range(layers)])
        self.n, self.o = nn.LayerNorm(d), nn.Linear(d, out or V)

    def h(self, x):
        return self.n(self.b(self.e(x)))

    def forward(self, x):
        return self.o(self.h(x))


NETS = {"LSTM": LSTM, "Transformer": Transformer, "Mamba": Mamba}


def pad(seqs, fill=-1, T=None):
    T = T or max(map(len, seqs))
    X = np.full((len(seqs), T), fill)
    for i, s in enumerate(seqs):
        X[i, : min(T, len(s))] = s[:T]
    return torch.as_tensor(X)


def lm_loss(net, X):
    inp = X[:, :-1].clamp(min=0)
    return F.cross_entropy(net(inp).flatten(0, 1), X[:, 1:].flatten(), ignore_index=-1)


def fit_lm(net, seqs, steps, lr=3e-3, batch=None, rng=None, valid=None, every=25, penalty=None):
    """Adam training; with `valid`, returns the state of the best validation loss."""
    X, opt = pad(seqs), torch.optim.Adam(net.parameters(), lr)
    best, state = 1e9, None
    for t in range(steps):
        b = X if batch is None else X[torch.as_tensor(rng.choice(len(X), batch, False))]
        opt.zero_grad()
        loss = lm_loss(net, b)
        if penalty is not None:
            loss = loss + penalty(net)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if valid is not None and (t + 1) % every == 0:
            with torch.no_grad():
                v = lm_loss(net, pad(valid)).item()
            if v < best:
                best, state = v, {k: q.clone() for k, q in net.state_dict().items()}
    if state is not None:
        net.load_state_dict(state)
    return net


class EWC:
    """Elastic weight consolidation (Kirkpatrick et al., 2017): one quadratic penalty per finished
    task, weighted by the diagonal Fisher information with labels drawn from the model."""

    def __init__(self, lam, samples=8):
        self.lam, self.samples, self.mem = lam, samples, []

    def finish_task(self, net, seqs):
        X = pad(seqs)
        F2 = [torch.zeros_like(p) for p in net.parameters()]
        for _ in range(self.samples):
            for x in X:
                z = net(x[None, :-1])[0]
                y = torch.distributions.Categorical(logits=z.detach()).sample()
                net.zero_grad()
                F.cross_entropy(z, y, reduction="sum").backward()
                for f, p in zip(F2, net.parameters()):
                    if p.grad is not None:
                        f += p.grad ** 2 / (self.samples * len(X))
        net.zero_grad()
        self.mem.append((F2, [p.detach().clone() for p in net.parameters()]))

    def __call__(self, net):
        return self.lam / 2 * sum((f * (p - q) ** 2).sum() for F2, Q in self.mem
                                  for f, p, q in zip(F2, net.parameters(), Q))


@torch.no_grad()
def free_run(net, seqs, cue):
    """Greedy continuation of the first `cue` symbols; returns predictions (N, T)."""
    X = pad(seqs).clamp(min=0)
    Y = X[:, :cue]
    for _ in range(X.shape[1] - cue):
        Y = torch.cat([Y, net(Y)[:, -1].argmax(-1, keepdim=True)], 1)
    return Y.numpy()


def n_params(net):
    return sum(p.numel() for p in net.parameters())
