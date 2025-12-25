import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torchvision.models import vgg16, VGG16_Weights, wide_resnet50_2, Wide_ResNet50_2_Weights


class perceptual_loss_vgg16(nn.Module):
    def __init__(self):
        super(perceptual_loss_vgg16, self).__init__()
        self.model = vgg16(weights=VGG16_Weights.DEFAULT).features[:30]
        self.model.eval()
        # print(self.model)
        self.model.requires_grad_(False)

    def get_features(self, input):
        features_0 = self.model[:16](input)
        features_1 = self.model[16:23](features_0)
        features_2 = self.model[23:](features_1)
        return features_0, features_1, features_2

    def forward(self, input, target, anomaly_score: bool = False):
        input_features = self.get_features(input)
        target_features = self.get_features(target)
        loss_0 = F.mse_loss(input_features[0], target_features[0], reduction='mean' if not anomaly_score else 'none')
        loss_1 = F.mse_loss(input_features[1], target_features[1], reduction='mean' if not anomaly_score else 'none')
        loss_2 = F.mse_loss(input_features[2], target_features[2], reduction='mean' if not anomaly_score else 'none')
        if anomaly_score:
            loss_0 = torch.mean(loss_0, dim=(1, 2, 3))
            loss_1 = torch.mean(loss_1, dim=(1, 2, 3))
            loss_2 = torch.mean(loss_2, dim=(1, 2, 3))
        return loss_0, loss_1, loss_2


class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        self.model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2)
        # Move the relevant model parts to the specified device
        self.conv1 = self.model.conv1
        self.bn1 = self.model.bn1
        self.relu = self.model.relu
        self.maxpool = self.model.maxpool
        self.layer1 = self.model.layer1
        self.layer2 = self.model.layer2
        self.layer3 = self.model.layer3

        # Set gradients to False for all the parts
        for param in [self.conv1, self.bn1, self.relu, self.maxpool, self.layer1, self.layer2, self.layer3]:
            param.requires_grad_(False)

        # Release the full model to save memory
        del self.model

    def get_features(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)  # Convert grayscale to 3-channel image

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        a = self.layer1(x)
        b = self.layer2(a)
        c = self.layer3(b)

        return a, b, c

    def compute_loss(self, input_features, target_features):
        cos_loss = torch.nn.CosineSimilarity()
        loss = 0
        for i in range(len(input_features)):
            loss += torch.mean(1 - cos_loss(input_features[i].view(input_features[i].shape[0], -1),
                                            target_features[i].view(target_features[i].shape[0], -1)))
        return loss

    def compute_anomaly_map(self, fs_list, ft_list, out_size=256):
        anomaly_map = np.zeros([out_size, out_size])
        for fs, ft in zip(fs_list, ft_list):
            a_map = 1 - F.cosine_similarity(fs, ft, dim=1)
            a_map = torch.unsqueeze(a_map, dim=1)
            a_map = F.interpolate(a_map, size=(out_size, out_size), mode='bilinear', align_corners=True)
            a_map = a_map[0, 0, :, :].to('cpu').detach().numpy()
            anomaly_map += a_map
        anomaly_map /= len(fs_list)  # Average the anomaly maps across all layers
        return anomaly_map

    def forward(self, input, target, compute_anomaly=False):
        input_features = self.get_features(input)
        target_features = self.get_features(target)

        if compute_anomaly:
            return self.compute_anomaly_map(input_features, target_features)
        else:
            return self.compute_loss(input_features, target_features)


def gaussian_window(size, sigma):
    """生成高斯窗口。"""
    coords = torch.arange(size, dtype=torch.float32)
    coords -= size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.view(1, 1, -1, 1) * g.view(1, 1, 1, -1)


def ssim(img1, img2, size=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    """计算两张图片之间的SSIM指数。"""
    window = gaussian_window(size, sigma).to(img1.device)
    window = window.expand(img1.shape[1], 1, size, size)
    mu1 = F.conv2d(img1, window, padding=size // 2, groups=img1.shape[1])
    mu2 = F.conv2d(img2, window, padding=size // 2, groups=img2.shape[1])

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=size // 2, groups=img1.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=size // 2, groups=img2.shape[1]) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=size // 2, groups=img1.shape[1]) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


class SSIMLoss(torch.nn.Module):
    def __init__(self, size=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
        """初始化SSIM损失函数模块。"""
        super(SSIMLoss, self).__init__()
        self.size = size
        self.sigma = sigma
        self.C1 = C1
        self.C2 = C2

    def forward(self, img1, img2):
        """计算SSIM损失。"""
        return 1 - ssim(img1, img2, size=self.size, sigma=self.sigma, C1=self.C1, C2=self.C2)


class TopologyLoss(nn.Module):
    def __init__(self):
        super().__init__()

        kernels = torch.FloatTensor([
            [[0, 1, 0], [0, -1, 0], [0, 0, 0]],  # 上
            [[0, 0, 0], [0, -1, 0], [0, 1, 0]],  # 下
            [[0, 0, 0], [1, -1, 0], [0, 0, 0]],  # 左
            [[0, 0, 0], [0, -1, 1], [0, 0, 0]],  # 右
            [[0, 0, 1], [0, -1, 0], [0, 0, 0]],  # 右上
            [[0, 0, 0], [0, -1, 0], [0, 0, 1]],  # 右下
            [[0, 0, 0], [0, -1, 0], [1, 0, 0]],  # 左下
            [[1, 0, 0], [0, -1, 0], [0, 0, 0]]  # 左上
        ])

        self.conv = nn.Conv2d(1, 8, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False)
        self.conv.weight = nn.Parameter(kernels.unsqueeze(1), requires_grad=False)

    def forward(self, x, gt):
        x = self.conv(x)
        gt = self.conv(gt)
        anomaly_map = 1 - ((F.cosine_similarity(x, gt, dim=1) + 1) / 2).mean()
        return anomaly_map

def get_lossfunc(cf,device):
    loss_funcs = nn.ModuleDict()
    for loss_func in cf['type']:
        if loss_func == 'MSELoss':
            loss_funcs[loss_func] = nn.MSELoss(**cf[loss_func]).to(device)
        elif loss_func == 'TopoloyLoss':
            loss_funcs[loss_func] = TopologyLoss().to(device)
        elif loss_func == 'PerceptualLoss':
            loss_funcs[loss_func] = PerceptualLoss().to(device)
        elif loss_func == 'SSIMLoss':
            loss_funcs[loss_func] = SSIMLoss(**cf[loss_func]).to(device)
        else:
            raise NotImplementedError(f'Loss function {loss_func} is not implemented.')
    return loss_funcs