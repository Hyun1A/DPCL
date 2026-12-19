import torch
import torch.nn as nn


def conv_bn_relu(cin, cout, k, stride=1, padding=0):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, padding, bias=False),
                         nn.BatchNorm2d(cout, eps=1e-6), nn.ReLU())


class CifarBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, downsample=None):
        super().__init__()
        self.downsample = downsample
        self.conv1 = conv_bn_relu(cin, cout, 3, stride, 1)
        self.conv2 = conv_bn_relu(cout, cout, 3, 1, 1)

    def forward(self, x):
        s = x if self.downsample is None else self.downsample(x)
        return self.conv2(self.conv1(x)) + s


class ImageNetBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv_bn_relu(cin, cout, 3, stride, 1)
        self.conv2 = conv_bn_relu(cout, cout, 3, 1, 1)
        self.downsample = downsample

    def forward(self, x):
        s = x if self.downsample is None else self.downsample(x)
        return torch.relu(self.conv2(self.conv1(x)) + s)


class ResNet(nn.Module):
    def __init__(self, depth, num_classes, imagenet):
        super().__init__()
        n_blocks = {18: [2, 2, 2, 2], 34: [3, 4, 6, 3]}[depth]
        if imagenet:
            block = ImageNetBlock
            self.stem = nn.Sequential(conv_bn_relu(3, 64, 7, 2, 3), nn.MaxPool2d(3, 2, 1))
        else:
            block = CifarBlock
            self.stem = conv_bn_relu(3, 64, 3, 1, 1)
        self.stages = nn.ModuleList()
        cin = 64
        for i, (cout, n) in enumerate(zip([64, 128, 256, 512], n_blocks)):
            stride = 1 if i == 0 else 2
            down = conv_bn_relu(cin, cout, 1, stride) if stride != 1 or cin != cout else None
            layers = [block(cin, cout, stride, down)]
            layers += [block(cout, cout) for _ in range(n - 1)]
            self.stages.append(nn.Sequential(*layers))
            cin = cout
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def features(self, x, k=-1, mix_fn=None):
        if k == 0:
            x = mix_fn(x)
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if k == i + 1:
                x = mix_fn(x)
        return self.pool(x).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))


def build_model(name, dataset, num_classes=1):
    return ResNet({'resnet18': 18, 'resnet34': 34}[name], num_classes, imagenet='imagenet' in dataset)
