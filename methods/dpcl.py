import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from methods.er_baseline import ER
from models.bsc import BranchedClassifier, ClassifierSWAG, logits_from_flat, mutual_information


class DPCL(ER):
    def __init__(self, args, device, train_transform):
        super().__init__(args, device, train_transform)
        self.cutmix = False

        self.use_pfi = args.use_pfi
        self.sigma_a = args.sigma_a
        self.sigma_m = args.sigma_m
        self.mix_alpha = args.mix_alpha
        self.pfi_layers = [int(v) for v in str(args.pfi_layers).split(',')]
        self.loss_ema = args.loss_ema
        self.cls_loss = torch.zeros(0, device=device)

        self.use_bsc = args.use_bsc
        self.n_heads = args.n_heads
        self.swag_period = args.swag_period
        self.swag_samples = args.swag_samples
        self.swag_scale = args.swag_scale
        self.test_scale = args.test_scale
        self.model.fc = self.make_head(1)
        self.swag = ClassifierSWAG(self.n_heads, self.model.fc.in_features, args.swag_rank, device)

        self.use_pima = args.use_pima
        self.mi_gamma = args.mi_gamma
        self.lr_omega = args.lr_omega
        self.lr_min = args.lr_min_ratio
        self.lr_max = args.lr_max_ratio
        self.lr_factor = 1.0
        self.prev_mean_H = None
        self.H = torch.zeros(self.memory_size, device=device)
        self.H_cpu = None
        self.pima_from_swag_only = bool(getattr(args, 'pima_from_swag_only', 0))
        self.n_pima_samples = getattr(args, 'n_pima_samples', 5)
        self.log_gen = torch.Generator(device=device)
        self.log_gen.manual_seed(12345)

    def make_head(self, n):
        return BranchedClassifier(self.model.fc.in_features, n, self.n_heads).to(self.device)

    def add_new_class(self, klass):
        super().add_new_class(klass)
        self.swag.add_classes(self.model.fc.flat()[:, -1:])
        self.cls_loss = torch.cat([self.cls_loss, torch.full((1,), float('nan'), device=self.device)])

    def online_train(self, samples, iterations):
        self.stream_mi = torch.zeros(len(samples), device=self.device)
        self.stream_mi_cnt = 0
        return super().online_train(samples, iterations)

    def train_iter(self, x, y, mem_idx):
        logit, loss, feat = self.model_forward(x, y)
        self.optimize(loss)
        if self.log_dyn:
            self.record_phi()
        if self.use_pima:
            self.update_history(feat, logit, mem_idx)
        if self.total_iters % self.swag_period == 0:
            self.swag.collect(self.model.fc.flat())
            if self.use_pima:
                self.adapt_lr()
        self.update_schedule()
        return logit.float().softmax(-1).mean(0).argmax(-1), loss

    def model_forward(self, x, y):
        B = x.size(0)
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            if self.use_pfi:
                k = random.choice(self.pfi_layers)
                l = self.cls_loss[y]
                s = torch.where(torch.isnan(l), torch.ones_like(l), torch.atan(l))
                mu_m, mu_a = self.sigma_m * s, self.sigma_a * s
                perm = torch.randperm(B, device=x.device)
                zeta = float(np.random.beta(self.mix_alpha, self.mix_alpha))
                mu_m, mu_a = mu_m * float(np.random.beta(2, 5)), mu_a * float(np.random.beta(2, 5))

                def mix_fn(h):
                    shp = (B,) + (1,) * (h.dim() - 1)
                    h0 = h
                    xi_m = 2 * torch.rand_like(h) - 1
                    h = (1 + mu_m.view(shp).to(h.dtype) * xi_m) * h + mu_a.view(shp).to(h.dtype) * torch.randn_like(h)
                    out = zeta * h + (1 - zeta) * h[perm]
                    if self.log_dyn:
                        with torch.no_grad():
                            n0 = h0.detach().float().flatten(1).norm(dim=1)
                            nz = (h - h0).detach().float().flatten(1).norm(dim=1)
                            pd = (h0 - h0[perm]).detach().float().flatten(1).norm(dim=1)
                            tot = (out - h0).detach().float().flatten(1).norm(dim=1)
                            same = (y == y[perm]).float()
                            diff = 1.0 - same
                            pd_diff = (pd * diff).sum() / diff.sum().clamp(min=1)
                            pd_same = (pd * same).sum() / same.sum().clamp(min=1)
                            self.dyn_pfi.append(torch.stack([
                                torch.tensor(float(k), device=h.device), torch.tensor(zeta, device=h.device),
                                s.float().mean(), mu_a.float().mean(), mu_m.float().mean(),
                                n0.mean(), nz.mean(), nz.max(), pd.mean(), pd.max(), tot.mean(), tot.max(),
                                same.mean(), pd_same, pd_diff,
                                torch.tensor(float(self.total_iters), device=h.device),
                                torch.tensor(float(self.cur_sample_num), device=h.device)]))
                    return out

                feat = self.model.features(x, k, mix_fn)
                logit = self.model.fc(feat)
                lf = logit.float().flatten(0, 1)
                loss_i = zeta * F.cross_entropy(lf, y.repeat(self.n_heads), reduction='none') + \
                    (1 - zeta) * F.cross_entropy(lf, y[perm].repeat(self.n_heads), reduction='none')
            else:
                feat = self.model.features(x)
                logit = self.model.fc(feat)
                loss_i = F.cross_entropy(logit.float().flatten(0, 1), y.repeat(self.n_heads), reduction='none')
            loss_i = loss_i.view(self.n_heads, B).mean(0)
        self.update_cls_loss(loss_i.detach(), y)
        return logit, loss_i.mean(), feat

    @torch.no_grad()
    def update_cls_loss(self, loss_i, y):
        C = self.cls_loss.numel()
        s = torch.zeros(C, device=self.device).index_add_(0, y, loss_i.float())
        c = torch.zeros(C, device=self.device).index_add_(0, y, torch.ones_like(loss_i, dtype=torch.float))
        bm = s / c.clamp(min=1)
        old = self.cls_loss
        new = torch.where(torch.isnan(old), bm, self.loss_ema * old + (1 - self.loss_ema) * bm)
        self.cls_loss = torch.where(c > 0, new, old)

    @torch.no_grad()
    def update_history(self, feat, logit, mem_idx):
        if self.use_bsc:
            self.swag.sync_new(self.model.fc.flat())
            w = self.swag.sample(1, self.swag_scale)
            probs = F.softmax(logits_from_flat(feat.detach().float(), w)[0], -1)
        elif self.pima_from_swag_only:
            self.swag.sync_new(self.model.fc.flat())
            w = self.swag.sample(self.n_pima_samples, self.swag_scale)
            probs = F.softmax(logits_from_flat(feat.detach().float(), w).flatten(0, 1), -1)
        else:
            probs = F.softmax(logit.detach().float(), -1)
        mi = mutual_information(probs)
        n = self.temp_batchsize
        self.stream_mi += mi[:n]
        self.stream_mi_cnt += 1
        if mem_idx is not None:
            idx = torch.from_numpy(np.asarray(mem_idx, dtype=np.int64)).to(self.device, non_blocking=True)
            self.H[idx] = (1 - self.mi_gamma) * self.H[idx] + self.mi_gamma * mi[n:]

    @torch.no_grad()
    def swag_dev(self, scale):
        sw = self.swag
        sw.sync_new(self.model.fc.flat())
        var = torch.clamp(sw.sq_mean - sw.mean ** 2, min=1e-30)
        z1 = torch.randn(sw.mean.shape, device=self.device, generator=self.log_gen)
        n_col = torch.clamp(sw.k, max=sw.A)
        coef = torch.where(n_col >= 2, torch.sqrt(scale / (2.0 * (n_col - 1).clamp(min=1))), torch.zeros_like(n_col))
        z2 = torch.randn(sw.A, device=self.device, generator=self.log_gen)
        return math.sqrt(scale / 2.0) * var.sqrt() * z1 + coef.view(1, -1, 1) * torch.einsum('a,ancd->ncd', z2, sw.D)

    def extra_win(self):
        n = self.swag.mean.shape[0]
        return [float(self.swag_dev(self.test_scale).norm() / math.sqrt(n)),
                float(self.swag_dev(self.swag_scale).norm() / math.sqrt(n))]

    def checkpoint_extra(self):
        sw = self.swag
        return {'swag': {'mean': sw.mean.cpu(), 'sq_mean': sw.sq_mean.cpu(), 'D': sw.D.cpu(), 'k': sw.k.cpu(),
                         'ptr': sw.ptr}, 'cls_loss': self.cls_loss.cpu()}

    def store(self, samples):
        if not self.use_pima:
            return super().store(samples)
        mi = (self.stream_mi / max(self.stream_mi_cnt, 1)).cpu().numpy()
        self.H_cpu = self.H.cpu().numpy()
        for s, v in zip(samples, mi):
            self.pima_memory(s, float(v))

    def pima_memory(self, sample, mi):
        if len(self.memory) < self.memory_size:
            j = len(self.memory)
            self.memory.replace_sample(sample)
        else:
            counts = np.array(self.memory.cls_count)
            y_hat = int(np.random.choice(np.flatnonzero(counts == counts.max())))
            idx = self.memory.cls_idx[y_hat]
            j = idx[int(np.argmin(self.H_cpu[idx]))]
            if mi <= self.H_cpu[j]:
                return
            self.memory.replace_sample(sample, j)
        self.H[j] = mi
        self.H_cpu[j] = mi

    def adapt_lr(self):
        if len(self.memory) == 0:
            return
        mean_H = float(self.H[:len(self.memory)].mean())
        if self.prev_mean_H is not None:
            self.lr_factor *= self.lr_omega if mean_H >= self.prev_mean_H else 1.0 / self.lr_omega
            self.lr_factor = min(max(self.lr_factor, self.lr_min), self.lr_max)
        self.prev_mean_H = mean_H

    def update_schedule(self, reset=False):
        if not self.use_pima:
            return super().update_schedule(reset)
        if reset:
            self.lr_factor = min(1.0, self.lr_max)
        for g in self.optimizer.param_groups:
            g['lr'] = self.lr * self.lr_factor

    @torch.no_grad()
    def predict(self, x):
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            feat = self.model.features(x)
        feat = feat.float()
        if self.use_bsc:
            self.swag.sync_new(self.model.fc.flat())
            w = self.swag.sample(self.swag_samples, self.test_scale)
            p = F.softmax(logits_from_flat(feat, w), -1).mean(0)
        else:
            p = F.softmax(self.model.fc(feat).float(), -1)
        return torch.log(p.mean(0).clamp(min=1e-12))
