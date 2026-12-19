import math

import torch
import torch.nn as nn


class BranchedClassifier(nn.Module):
    def __init__(self, in_features, out_features, n_heads):
        super().__init__()
        self.in_features = in_features
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(n_heads, out_features, in_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_heads, out_features).uniform_(-bound, bound))

    def forward(self, x):
        return torch.einsum('bd,ncd->nbc', x, self.weight) + self.bias.unsqueeze(1)

    def flat(self):
        return torch.cat([self.weight.detach(), self.bias.detach().unsqueeze(-1)], dim=-1).float()


class ClassifierSWAG:
    def __init__(self, n_heads, in_features, rank, device):
        self.N, self.d, self.A = n_heads, in_features + 1, rank
        self.device = device
        self.mean = torch.zeros(self.N, 0, self.d, device=device)
        self.sq_mean = torch.zeros(self.N, 0, self.d, device=device)
        self.D = torch.zeros(self.A, self.N, 0, self.d, device=device)
        self.k = torch.zeros(0, device=device)
        self.ptr = 0

    def add_classes(self, w_new):
        c = w_new.shape[1]
        self.mean = torch.cat([self.mean, w_new], 1)
        self.sq_mean = torch.cat([self.sq_mean, w_new ** 2], 1)
        self.D = torch.cat([self.D, torch.zeros(self.A, self.N, c, self.d, device=self.device)], 2)
        self.k = torch.cat([self.k, torch.zeros(c, device=self.device)])

    @torch.no_grad()
    def sync_new(self, w):
        new = (self.k == 0).view(1, -1, 1)
        self.mean = torch.where(new, w, self.mean)
        self.sq_mean = torch.where(new, w ** 2, self.sq_mean)

    @torch.no_grad()
    def collect(self, w):
        k = self.k.view(1, -1, 1)
        self.mean = (k * self.mean + w) / (k + 1)
        self.sq_mean = (k * self.sq_mean + w ** 2) / (k + 1)
        self.k += 1
        self.D[self.ptr] = w - self.mean
        self.ptr = (self.ptr + 1) % self.A

    @torch.no_grad()
    def sample(self, n_samples, scale):
        var = torch.clamp(self.sq_mean - self.mean ** 2, min=1e-30)
        w = self.mean.unsqueeze(0) + math.sqrt(scale / 2.0) * var.sqrt().unsqueeze(0) * \
            torch.randn(n_samples, *self.mean.shape, device=self.device)
        n_col = torch.clamp(self.k, max=self.A)
        coef = torch.where(n_col >= 2, torch.sqrt(scale / (2.0 * (n_col - 1).clamp(min=1))), torch.zeros_like(n_col))
        z = torch.randn(n_samples, self.A, device=self.device)
        return w + coef.view(1, 1, -1, 1) * torch.einsum('sa,ancd->sncd', z, self.D)


def logits_from_flat(feat, w):
    return torch.einsum('bd,sncd->snbc', feat, w[..., :-1]) + w[..., -1].unsqueeze(2)


def entropy(p):
    return -(p * torch.log(p.clamp(min=1e-12))).sum(-1)


def mutual_information(probs):
    return entropy(probs.mean(0)) - entropy(probs).mean(0)
