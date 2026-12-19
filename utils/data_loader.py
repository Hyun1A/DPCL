import json
import os

import numpy as np
import PIL.Image
import torch
from torchvision.transforms.functional import pil_to_tensor

STATS = {
    'cifar100': ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 32),
    'cifar100_sc': ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 32),
    'imagenet100': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 224),
}
N_CLASSES = 100


def load_json(root, dataset, split, n_tasks=None, seed=None, task=None):
    name = f'{dataset}_val' if split == 'val' else f'{dataset}_split{n_tasks}_n100_m0_rand{seed}_task{task}'
    with open(os.path.join(root, 'collections', dataset, f'{name}.json')) as fp:
        return json.load(fp)


def load_uint8(root, dataset, file_name):
    raw = 'cifar100' if 'cifar100' in dataset else 'imagenet100'
    size = STATS[dataset][2]
    img = PIL.Image.open(os.path.join(root, 'datasets', raw, 'data', *file_name.split('/'))).convert('RGB')
    if img.size != (size, size):
        img = img.resize((size, size), PIL.Image.BILINEAR)
    return pil_to_tensor(img)


def augment(images, transform, device):
    return torch.stack([transform(im) for im in images]).to(device, non_blocking=True)


class TestDataset:
    def __init__(self, root, dataset, records):
        self.klass = [r['klass'] for r in records]
        self.images = torch.stack([load_uint8(root, dataset, r['file_name']) for r in records])
        self.mean, self.std = STATS[dataset][:2]

    def iterate(self, exposed_classes, batch_size, device):
        cls_index = {c: i for i, c in enumerate(exposed_classes)}
        idx = [i for i, k in enumerate(self.klass) if k in cls_index]
        labels = torch.LongTensor([cls_index[self.klass[i]] for i in idx])
        mean = torch.tensor(self.mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=device).view(1, 3, 1, 1)
        for s in range(0, len(idx), batch_size):
            x = self.images[idx[s:s + batch_size]].to(device, non_blocking=True).float().div_(255.)
            yield (x - mean) / std, labels[s:s + batch_size].to(device)


class StreamBatch:
    def __init__(self, root, dataset, samples, cls_list, transform, device):
        self.images = [load_uint8(root, dataset, s['file_name']) for s in samples]
        self.labels = torch.LongTensor([cls_list.index(s['klass']) for s in samples])
        self.transform = transform
        self.device = device

    def get(self):
        return augment(self.images, self.transform, self.device), self.labels


class Memory:
    def __init__(self, root, dataset, transform, device):
        self.root = root
        self.dataset = dataset
        self.transform = transform
        self.device = device
        self.images = []
        self.labels = []
        self.cls_dict = {}
        self.cls_count = []
        self.cls_idx = []

    def __len__(self):
        return len(self.images)

    def add_new_class(self, cls_list):
        self.cls_count.append(0)
        self.cls_idx.append([])
        self.cls_dict = {c: i for i, c in enumerate(cls_list)}

    def replace_sample(self, sample, idx=None):
        label = self.cls_dict[sample['klass']]
        img = load_uint8(self.root, self.dataset, sample['file_name'])
        self.cls_count[label] += 1
        if idx is None:
            self.cls_idx[label].append(len(self.images))
            self.images.append(img)
            self.labels.append(label)
        else:
            self.cls_count[self.labels[idx]] -= 1
            self.cls_idx[self.labels[idx]].remove(idx)
            self.cls_idx[label].append(idx)
            self.images[idx] = img
            self.labels[idx] = label

    def get_batch(self, batch_size):
        indices = np.random.choice(range(len(self.images)), size=batch_size, replace=False)
        x = augment([self.images[i] for i in indices], self.transform, self.device)
        y = torch.LongTensor([self.labels[i] for i in indices])
        return x, y, indices


def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0), device=x.device)
    W, H = x.size(2), x.size(3)
    cut = np.sqrt(1.0 - lam)
    cut_w, cut_h = int(W * cut), int(H * cut)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, y1 = np.clip(cx - cut_w // 2, 0, W), np.clip(cy - cut_h // 2, 0, H)
    x2, y2 = np.clip(cx + cut_w // 2, 0, W), np.clip(cy + cut_h // 2, 0, H)
    x[:, :, x1:x2, y1:y2] = x[index, :, x1:x2, y1:y2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    return x, y, y[index], lam
