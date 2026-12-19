import datetime
import json
import logging
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.resnet import build_model
from utils.data_loader import N_CLASSES, Memory, StreamBatch, TestDataset, cutmix_data

logger = logging.getLogger()


class ER:
    def __init__(self, args, device, train_transform):
        self.args = args
        self.device = device
        self.root = args.root
        self.dataset = args.dataset
        self.res_path = args.res_path
        self.train_transform = train_transform
        self.cutmix = 'cutmix' in args.transforms
        self.lr = args.lr
        self.lr_gamma = args.lr_gamma
        self.memory_size = args.memory_size
        self.online_iter = args.online_iter
        self.batch_size = args.batchsize
        self.temp_batchsize = args.temp_batchsize
        self.eval_batchsize = args.eval_batchsize
        self.eval_period = args.eval_period
        self.use_amp = bool(args.use_amp)

        self.model = build_model(args.model_name, self.dataset).to(device)
        params = [p for n, p in self.model.named_parameters() if not n.startswith('fc.')]
        self.optimizer = torch.optim.Adam(params, lr=self.lr, weight_decay=0)
        self.optimizer.add_param_group({'params': self.model.fc.parameters()})
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.memory = Memory(self.root, self.dataset, train_transform, device)

        self.exposed_classes = []
        self.temp_batch = []
        self.num_updates = 0.0
        self.total_iters = 0
        self.seen = 0
        self.cur_task = 0
        self.test_dataset = None
        self.eval_records = []
        self.eval_cls = []
        self.start_time = time.time()
        self.log_dyn = bool(getattr(args, 'log_dyn', 0))
        self.cur_sample_num = 0
        self.dyn_step = []
        self.dyn_win = []
        self.dyn_pfi = []
        self.prev_phi = None
        self.snaps = []

    def phi_flat(self):
        fc = self.model.fc
        if hasattr(fc, 'flat'):
            return fc.flat()
        return torch.cat([fc.weight.detach(), fc.bias.detach().unsqueeze(-1)], -1).float().unsqueeze(0)

    @staticmethod
    def drift(a, b):
        c = min(a.shape[1], b.shape[1])
        return (a[:, :c] - b[:, :c]).norm() / np.sqrt(a.shape[0])

    def extra_win(self):
        return [float('nan'), float('nan')]

    @torch.no_grad()
    def record_phi(self):
        phi = self.phi_flat()
        n_heads = phi.shape[0]
        d = self.drift(phi, self.prev_phi) if self.prev_phi is not None else torch.zeros((), device=phi.device)
        self.dyn_step.append(torch.stack([d, phi.norm() / np.sqrt(n_heads)]).float())
        self.dyn_step_meta = getattr(self, 'dyn_step_meta', [])
        self.dyn_step_meta.append((self.total_iters, self.cur_sample_num, phi.shape[1],
                                   self.optimizer.param_groups[0]['lr']))
        self.prev_phi = phi.clone()
        if self.total_iters % 100 == 0:
            self.snaps.append(phi.clone())
            self.snaps = self.snaps[-11:]
            d100 = float(self.drift(phi, self.snaps[-2])) if len(self.snaps) >= 2 else float('nan')
            d1000 = float(self.drift(phi, self.snaps[0])) if len(self.snaps) == 11 else float('nan')
            self.dyn_win.append([self.total_iters, self.cur_sample_num, phi.shape[1], d100, d1000,
                                 float(phi.norm() / np.sqrt(n_heads))] + self.extra_win())

    def dump_dyn(self):
        if not self.log_dyn:
            return
        out = {}
        if self.dyn_step:
            out['step'] = torch.stack(self.dyn_step).cpu().numpy()
            out['step_meta'] = np.asarray(self.dyn_step_meta, dtype=np.float64)
        if self.dyn_win:
            out['win'] = np.asarray(self.dyn_win, dtype=np.float64)
        if self.dyn_pfi:
            out['pfi'] = torch.stack(self.dyn_pfi).cpu().numpy()
        np.savez(os.path.join(self.res_path, 'dyn.npz'), **out)

    def checkpoint_extra(self):
        return {}

    def save_checkpoint(self, path):
        torch.save({'model': self.model.state_dict(), 'exposed_classes': list(self.exposed_classes),
                    'n_samples': self.cur_sample_num, 'total_iters': self.total_iters,
                    'memory_labels': list(self.memory.labels), **self.checkpoint_extra()}, path)

    def online_step(self, sample, sample_num):
        self.cur_sample_num = sample_num
        if sample['klass'] not in self.exposed_classes:
            self.add_new_class(sample['klass'])
        self.temp_batch.append(sample)
        self.num_updates += self.online_iter
        if len(self.temp_batch) == self.temp_batchsize:
            loss, acc = self.online_train(self.temp_batch, int(self.num_updates))
            self.report_training(sample_num, loss, acc)
            self.store(self.temp_batch)
            self.temp_batch = []
            self.num_updates -= int(self.num_updates)

    def add_new_class(self, klass):
        self.exposed_classes.append(klass)
        n = len(self.exposed_classes)
        head = self.make_head(n)
        if n > 1:
            with torch.no_grad():
                head.weight[..., :n - 1, :] = self.model.fc.weight
                head.bias[..., :n - 1] = self.model.fc.bias
        self.model.fc = head
        for p in self.optimizer.param_groups[1]['params']:
            self.optimizer.state.pop(p, None)
        lr = self.optimizer.param_groups[1]['lr']
        del self.optimizer.param_groups[1]
        self.optimizer.add_param_group({'params': self.model.fc.parameters(), 'lr': lr})
        self.memory.add_new_class(self.exposed_classes)
        self.update_schedule(reset=True)

    def make_head(self, n):
        return nn.Linear(self.model.fc.in_features, n).to(self.device)

    def online_train(self, samples, iterations):
        stream = StreamBatch(self.root, self.dataset, samples, self.exposed_classes, self.train_transform, self.device)
        n_mem = min(len(self.memory), self.batch_size - self.temp_batchsize)
        total_loss, correct, num_data = 0.0, 0.0, 0
        for _ in range(iterations):
            self.model.train()
            x, y, mem_idx = self.get_train_batch(stream, n_mem)
            pred, loss = self.train_iter(x, y, mem_idx)
            total_loss += loss.detach().float()
            correct += torch.sum(pred == y)
            num_data += y.size(0)
        return float(total_loss) / max(iterations, 1), float(correct) / max(num_data, 1)

    def get_train_batch(self, stream, n_mem):
        x, y = stream.get()
        mem_idx = None
        if n_mem > 0:
            xm, ym, mem_idx = self.memory.get_batch(n_mem)
            x, y = torch.cat([x, xm]), torch.cat([y, ym])
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True), mem_idx

    def train_iter(self, x, y, mem_idx):
        logit, loss = self.model_forward(x, y)
        self.optimize(loss)
        if self.log_dyn:
            self.record_phi()
        self.update_schedule()
        return logit.argmax(-1), loss

    def optimize(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.total_iters += 1

    def model_forward(self, x, y):
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            if self.cutmix and np.random.rand(1) < 0.5:
                x, ya, yb, lam = cutmix_data(x, y)
                logit = self.model(x)
                loss = lam * F.cross_entropy(logit, ya, reduction='sum') + \
                    (1 - lam) * F.cross_entropy(logit, yb, reduction='sum')
            else:
                logit = self.model(x)
                loss = F.cross_entropy(logit, y, reduction='sum')
        return logit, loss / x.size(0)

    def update_schedule(self, reset=False):
        for g in self.optimizer.param_groups:
            g['lr'] = self.lr if reset else g['lr'] * self.lr_gamma

    def store(self, samples):
        for s in samples:
            self.reservoir(s)

    def reservoir(self, sample):
        self.seen += 1
        if len(self.memory) >= self.memory_size:
            j = np.random.randint(0, self.seen)
            if j < self.memory_size:
                self.memory.replace_sample(sample, j)
        else:
            self.memory.replace_sample(sample)

    def report_training(self, sample_num, loss, acc):
        if sample_num // self.eval_period == (sample_num - self.temp_batchsize) // self.eval_period:
            return
        el = datetime.timedelta(seconds=int(time.time() - self.start_time))
        logger.info(f'Train | Sample # {sample_num} | train_loss {loss:.4f} | train_acc {acc:.4f} | '
                    f'lr {self.optimizer.param_groups[0]["lr"]:.6f} | iters {self.total_iters} | time {el}')

    @torch.no_grad()
    def predict(self, x):
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            return self.model(x).float()

    def online_evaluate(self, test_list, sample_num, end_task=False):
        if self.test_dataset is None:
            self.test_dataset = TestDataset(self.root, self.dataset, test_list)
        correct, n_data, total_loss = 0.0, 0.0, 0.0
        correct_l = torch.zeros(N_CLASSES)
        num_l = torch.zeros(N_CLASSES)
        self.model.eval()
        with torch.no_grad():
            for x, y in self.test_dataset.iterate(self.exposed_classes, self.eval_batchsize, self.device):
                score = self.predict(x)
                pred = score.argmax(-1)
                total_loss += F.cross_entropy(score, y, reduction='sum').item()
                correct += torch.sum(pred == y).item()
                n_data += y.size(0)
                num_l += torch.bincount(y.cpu(), minlength=N_CLASSES).float()
                correct_l += torch.bincount(y[y == pred].cpu(), minlength=N_CLASSES).float()
        acc, loss = correct / n_data, total_loss / n_data
        el = datetime.timedelta(seconds=int(time.time() - self.start_time))
        logger.info(f'Test | Sample # {sample_num} | test_loss {loss:.4f} | test_acc {acc:.4f} | time {el}')
        self.eval_records.append({'n_samples': sample_num, 'task': self.cur_task, 'end_task': end_task,
                                  'acc': acc, 'loss': loss, 'n_exposed': len(self.exposed_classes)})
        with open(os.path.join(self.res_path, 'anytime.json'), 'w') as fp:
            json.dump(self.eval_records, fp)
        self.eval_cls.append({'n_samples': sample_num, 'exposed': list(self.exposed_classes),
                              'cls_acc': (correct_l / (num_l + 1e-5))[:len(self.exposed_classes)].tolist()})
        with open(os.path.join(self.res_path, 'anytime_cls.json'), 'w') as fp:
            json.dump(self.eval_cls, fp)
        return {'avg_acc': acc, 'cls_acc': (correct_l / (num_l + 1e-5)).tolist()}
