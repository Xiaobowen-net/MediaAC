import numpy as np
import torch
import math
import torch.nn as nn
import torch.nn.modules.conv as conv
import torch.nn.functional as F
from torch import Tensor
from typing import Type, Any, Callable, Union, List, Optional
from sklearn.mixture import GaussianMixture
from loguru import logger
# from models.Memory_Module import MemoryUnit


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        try:
            nn.init.xavier_uniform_(m.weight.data)
            m.bias.data.fill_(0)
        except AttributeError:
            print("Skipping initialization of ", classname)


class encoder_block(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 conv_kernel_size: int = 3,
                 conv_padding: int = 1,
                 pool_kernel_size: int = 2,
                 pool_stride: int = 2):
        super(encoder_block, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=conv_kernel_size, padding=conv_padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=conv_kernel_size, padding=conv_padding)
        self.pool = nn.MaxPool2d(pool_kernel_size, pool_stride)

        self.apply(weights_init)

    def forward(self, x):
        skip_feature = F.relu(self.conv1(x), inplace=True)
        skip_feature = F.relu(self.conv2(skip_feature), inplace=True)
        feature = self.pool(skip_feature)

        return feature, skip_feature


class decoder_block(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 conv_kernel_size: int = 3,
                 conv_padding: int = 1,
                 transconv_kernel_size: int = 2,
                 transconv_stride: int = 2):
        super(decoder_block, self).__init__()

        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=transconv_kernel_size,
                                         stride=transconv_stride)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=conv_kernel_size, padding=conv_padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=conv_kernel_size, padding=conv_padding)

        self.apply(weights_init)

    def forward(self, x, skip_feature=None):
        feature = F.relu(self.upconv(x), inplace=True)
        feature = torch.cat([feature, skip_feature], dim=1)
        feature = F.relu(self.conv1(feature), inplace=True)
        feature = F.relu(self.conv2(feature), inplace=True)

        return feature


class Codebook(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 beta=0.25):
        super(Codebook, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(-1 / self.K, 1 / self.K)
        # self.triplet_loss = nn.TripletMarginLoss(margin=1.0, p=2)

    def forward(self, latents):
        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(self.embedding.weight ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, self.embedding.weight.t())  # [BHW x K]
        # dist = torch.matmul(F.normalize(flat_latents, dim=1), F.normalize(self.embedding.weight).t())

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]
        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), self.K, device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]
        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, self.embedding.weight)  # [BHW, D
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Compute the VQ Losses
        commitment_loss = F.mse_loss(quantized_latents.detach(), latents)
        embedding_loss = F.mse_loss(quantized_latents, latents.detach())

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1,
                                         2).contiguous(), commitment_loss * self.beta + embedding_loss  # [B x D x H x W]


class BasicBlock(nn.Module):
    # conv3*3->BN->relu->conv3*3->BN->relu->out
    #    |_________downsample__________^
    expansion: int = 1

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
            norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = norm_layer(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    # conv1*1->BN->relu->conv3*3->BN->relu->conv1*1->BN->relu->out
    #    |___________________downsample___________________^

    expansion: int = 4

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
            groups: int = 1,
            base_width: int = 64,
            dilation: int = 1,
            norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(out_channels * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(in_channels, width)
        self.bn1 = norm_layer(width)
        if stride == 2:
            self.conv2 = deconv2x2(width, width, stride, groups, dilation)
        else:
            self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, out_channels * self.expansion)
        self.bn3 = norm_layer(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class AttnBottleneck(nn.Module):
    expansion: int = 4

    def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
            groups: int = 1,
            base_width: int = 64,
            dilation: int = 1,
            norm_layer: Optional[Callable[..., nn.Module]] = None,
            attention: bool = True,
    ) -> None:
        super(AttnBottleneck, self).__init__()
        self.attention = attention
        # print("Attention:",self.attention)
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        # self.cbam = GLEAM([int(planes * self.expansion/4),
        #                   int(planes * self.expansion//2),
        #                   planes * self.expansion], 16)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        # if self.attention:
        #    x = self.cbam(x)
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


def conv3x3(in_channels: int, out_channels: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)


class AddCoords2d(nn.Module):
    def __init__(self):
        super(AddCoords2d, self).__init__()
        self.xx_channel, self.yy_channel = None, None
        self.xx_channel_, self.yy_channel_ = None, None

    def forward(self, input_tensor, pe_reduction=4):
        batch_size_shape, channel_in_shape, dim_y, dim_x = input_tensor.shape
        if self.xx_channel is None:
            device = input_tensor.device
            feature_size = dim_y // pe_reduction
            xx_ones = torch.ones([1, 1, 1, dim_x], dtype=torch.float32).to(device)
            yy_ones = torch.ones([1, 1, 1, dim_y], dtype=torch.float32).to(device)
            xx_range = (torch.arange(dim_y, dtype=torch.float32) / (dim_y - 1)).to(device)
            yy_range = (torch.arange(dim_x, dtype=torch.float32) / (dim_x - 1)).to(device)
            xx_range_ = (torch.arange(feature_size, dtype=torch.float32) / (feature_size - 1)).view(feature_size,
                                                                                                    1).repeat(1,
                                                                                                              dim_y // feature_size).flatten().to(
                device)
            yy_range_ = (torch.arange(feature_size, dtype=torch.float32) / (feature_size - 1)).view(feature_size,
                                                                                                    1).repeat(1,
                                                                                                              dim_y // feature_size).flatten().to(
                device)
            xx_range = xx_range - xx_range_
            yy_range = yy_range - yy_range_

            xx_range = xx_range[None, None, :, None]
            yy_range = yy_range[None, None, :, None]
            xx_channel = torch.matmul(xx_range, xx_ones)
            yy_channel = torch.matmul(yy_range, yy_ones)
            yy_channel = yy_channel.permute(0, 1, 3, 2)
            self.xx_channel = xx_channel * 2 - 1
            self.yy_channel = yy_channel * 2 - 1

            xx_range_ = xx_range_[None, None, :, None]
            yy_range_ = yy_range_[None, None, :, None]
            xx_channel_ = torch.matmul(xx_range_, xx_ones)
            yy_channel_ = torch.matmul(yy_range_, yy_ones)
            yy_channel_ = yy_channel_.permute(0, 1, 3, 2)
            self.xx_channel_ = xx_channel_ * 2 - 1
            self.yy_channel_ = yy_channel_ * 2 - 1

        xx_channel = self.xx_channel.repeat(batch_size_shape, 1, 1, 1)
        yy_channel = self.yy_channel.repeat(batch_size_shape, 1, 1, 1)
        xx_channel_ = self.xx_channel_.repeat(batch_size_shape, 1, 1, 1)
        yy_channel_ = self.yy_channel_.repeat(batch_size_shape, 1, 1, 1)
        out = torch.cat([input_tensor, xx_channel, xx_channel_, yy_channel, yy_channel_], dim=1)
        return out


class CoordConv2d(conv.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, r=4):
        super(CoordConv2d, self).__init__(in_channels, out_channels, kernel_size, stride, padding)
        self.r = r
        self.addcoords2d = AddCoords2d()
        self.conv = nn.Conv2d(in_channels + 4, out_channels, kernel_size, stride=stride, padding=padding,
                              bias=bias)

    def forward(self, input_tensor):
        out = self.addcoords2d(input_tensor, self.r)
        out = self.conv(out)
        return out


def deconv2x2(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.ConvTranspose2d(in_planes, out_planes, kernel_size=2, stride=stride,
                              groups=groups, bias=False, dilation=dilation)


def hard_shrink_relu(input, lambd=0., epsilon=1e-12):
    output = (F.relu(input - lambd) * input) / (torch.abs(input - lambd) + epsilon)
    return output


def gumbel_softmax(att_weight, dim, k=1):
    y = F.softmax(att_weight, dim=dim)

    thres, _ = torch.topk(y, k, dim=1, sorted=True)
    thres = thres[:, [-1]]  # N, 1

    y_hard = y.detach().clone()
    y_hard = hard_shrink_relu(y_hard, lambd=thres)  # [N,M]

    # normalize
    y_hard = F.normalize(y_hard, p=1, dim=1)  # [N,M]

    y_hard = (y_hard - y).detach() + y
    return y_hard


class MemoryQueue(nn.Module):
    def __init__(self, num_slots, slot_dim, shrink_thres=0.0025):
        super(MemoryQueue, self).__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim

        memMatrix = torch.zeros(num_slots, slot_dim)
        self.register_buffer('memMatrix', memMatrix)
        self.shrink_thres = shrink_thres
        self.ptr = nn.Parameter(torch.zeros(1, ), requires_grad=False).long()

        if self.shrink_thres > 0. and type(self.shrink_thres) is int:
            print('[memory queue] Gumbel Shrinkage activated with threshold:', self.shrink_thres)
        elif self.shrink_thres > 0. and type(self.shrink_thres) is float:
            print('[memory queue] Hard Shrinkage activated with threshold:', self.shrink_thres)

        self.values = None

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.memMatrix.size(1))
        self.memMatrix.data.uniform_(-stdv, stdv)

    def enque(self, values):
        B, D, H, W = values.shape
        values = values.permute(0, 2, 3, 1).contiguous().view(-1, D)
        self.values = values.clone().detach()

    def update(self):
        # print('???')
        if self.values is None:
            return

        # values: B, C
        values = self.values

        # only support single gpu at this stage
        B, C = values.shape

        if self.ptr + B < self.num_slots:
            self.memMatrix[self.ptr:self.ptr + B] = values
        else:
            self.memMatrix[self.ptr:] = values[:self.num_slots - self.ptr]
            offset = (self.ptr + B) % self.num_slots
            self.memMatrix[:offset] = values[self.num_slots - self.ptr:]

        self.ptr = (self.ptr + B) % self.num_slots
        self.values = None
        del self.values

    def forward(self, x):
        B, D, H, W = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(-1, D)
        # dot product
        att_weight = F.linear(input=x, weight=self.memMatrix.detach())  # [N,C] by [M,C]^T --> [N,M]

        if self.shrink_thres > 0 and type(self.shrink_thres) is int:
            att_weight = gumbel_softmax(att_weight, dim=1, k=self.shrink_thres)
        elif self.shrink_thres > 0 and type(self.shrink_thres) is float:
            att_weight = hard_shrink_relu(att_weight, lambd=self.shrink_thres)  # [N,M]
            att_weight = F.normalize(att_weight, p=1, dim=1)

        out = F.linear(att_weight, self.memMatrix.permute(1, 0).detach())  # [N,M] by [M,C]  --> [N,C]
        out = out.view(B, H, W, D).permute(0, 3, 1, 2).contiguous()
        return out


# class MemModule(nn.Module):
#     def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025):
#         super(MemModule, self).__init__()
#         self.mem_dim = mem_dim
#         self.fea_dim = fea_dim
#         self.shrink_thres = shrink_thres
#         self.memory = MemoryUnit(self.mem_dim, self.fea_dim, self.shrink_thres)
#
#     def forward(self, input):
#         B, D, H, W = input.data.shape
#
#         x = input.permute(0, 2, 3, 1)
#
#         x = x.contiguous()
#         x = x.view(-1, D)
#         #
#         y_and = self.memory(x)
#         #
#         y = y_and['output']
#         att = y_and['att']
#
#         y = y.view(B, H, W, D)
#         y = y.permute(0, 3, 1, 2).contiguous()
#         # att = att.view(s[0], s[2], s[3], self.mem_dim)
#         # att = att.permute(0, 3, 1, 2)
#
#         return y


class VectorQuantizer(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 beta=0.25):
        super(VectorQuantizer, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(-1 / self.K, 1 / self.K)
        self.triplet_loss = nn.TripletMarginLoss(margin=1.0, p=2)

    def forward(self, latents):
        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(self.embedding.weight ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, self.embedding.weight.t())  # [BHW x K]
        # dist = torch.matmul(F.normalize(flat_latents, dim=1), F.normalize(self.embedding.weight).t())

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]
        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), self.K, device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]
        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, self.embedding.weight)  # [BHW, D
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Compute the VQ Losses
        commitment_loss = F.mse_loss(quantized_latents.detach(), latents)
        embedding_loss = F.mse_loss(quantized_latents, latents.detach())

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1,
                                         2).contiguous(), commitment_loss * self.beta + embedding_loss  # [B x D x H x W]


class MemoryBookV1(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 beta=0.25,
                 mode="train"):
        super(MemoryBookV1, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.K, self.D)

        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False
        self.count = torch.zeros([self.K, 1], dtype=torch.long)
        self.max_dist = torch.zeros([self.K, 1])
        self.std = torch.zeros([self.K, self.D])
        self.mode = mode
        logger.info("MemoryBookV1 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)
        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(self.embedding.weight ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, self.embedding.weight.t())  # [BHW x K]
        # dist = torch.matmul(F.normalize(flat_latents, dim=1), F.normalize(self.embedding.weight).t())

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), self.K, device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - self.embedding.weight.data[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, self.embedding.weight)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Compute the VQ Losses
        commitment_loss = F.mse_loss(quantized_latents.detach(), latents)
        embedding_loss = F.mse_loss(quantized_latents, latents.detach())

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous(), commitment_loss * self.beta + embedding_loss
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        threshold_count = torch.log(torch.max(self.count))
        prob_count = self.count / torch.sum(self.count)

        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long)
            self.max_dist = torch.zeros([self.K, 1])
            self.std = torch.zeros([self.K, self.D])
            return

        for index in update_index:
            sample = torch.randn(self.D).to(self.std.device) / self.D * self.std[index] * prob_count[max_index] + \
                     self.embedding.weight.data[max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long)
        self.max_dist = torch.zeros([self.K, 1])
        self.std = torch.zeros([self.K, self.D])


class MemoryBookV2(nn.Module):

    # 没有vq_loss并且以max_count为中心进行随机采样
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV2, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV2 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)

        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.randn(self.D).to(self.std.device) / self.D * \
                     prob_count[max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV3(nn.Module):

    # 没有vq_loss并且以max_count为中心进行随机采样 修改采样方式。
    # sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) *self.std[max_index] / self.D * (1 - prob_count[max_index])
    # v3_1将采样的 / self.D 删掉
    # v3_2将采样的 /self.D * (1 - prob_count[max_index]) 删掉
    # v3_3将采样的 * (1 - prob_count[max_index]) 删掉
    # v3_4将采样改为 sample = self.embedding.weight.data[max_index] + torch.rand(1).to(self.std.device) * self.std[max_index] + torch.randn(self.D).to(self.std.device)
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV3, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV3 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)
        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index] / self.D * (1 - prob_count[max_index])
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV3_1(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV3_1, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV3_1 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)
        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index] * (1 - prob_count[max_index])
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV3_2(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV3_2, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV3_2 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)
        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV3_3(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV3_3, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV3_3 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)
        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index] / self.D
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV3_4(nn.Module):

    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV3_4, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV3_4 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)
        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.randn(self.D).to(self.std.device) + torch.rand(1).to(
                self.std.device) * self.std[max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV4(nn.Module):

    # 增加了更新抑制模块，防止模型只更新一个或几个项
    #           新增self.restrain = torch.ones([self.K,1])
    #           max_index = torch.argmax(self.count/self.restrain)
    #           self.restrain[max_index] = self.restrain[max_index] + 1
    #           self.restrain[update_index] = 1
    # V4_1 改为了指数衰减
    #         sort = self.count * torch.exp(self.alpha * self.restrain)
    #         max_index = torch.argmax(sort)
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV4, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.alpha = torch.tensor(-1.)
        self.threshold_count = torch.tensor(threshold)

        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.restrain = torch.ones([self.K, 1], requires_grad=False)

        self.mode = mode
        logger.info("MemoryBookV4 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)
            self.restrain = self.restrain.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)

        sort = self.count / self.restrain
        max_index = torch.argmax(sort)
        self.restrain[max_index] = self.restrain[max_index] + 1
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        self.restrain[update_index] = 1
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV4_1(nn.Module):

    # 增加了更新抑制模块，防止模型只更新一个或几个项
    #           新增self.restrain = torch.ones([self.K,1])
    #           max_index = torch.argmax(self.count/self.restrain)
    #           self.restrain[max_index] = self.restrain[max_index] + 1
    #           self.restrain[update_index] = 1
    # V4_1 改为了指数衰减
    #         sort = self.count * torch.exp(self.alpha * self.restrain)
    #         max_index = torch.argmax(sort)
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV4_1, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.alpha = torch.tensor(-1.)
        self.threshold_count = torch.tensor(threshold)

        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.restrain = torch.ones([self.K, 1], requires_grad=False)

        self.mode = mode
        logger.info("MemoryBookV4_1 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)
            self.restrain = self.restrain.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)

        sort = self.count * torch.exp(self.alpha * self.restrain)
        max_index = torch.argmax(sort)
        self.restrain[max_index] = self.restrain[max_index] + 1
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        self.restrain[update_index] = 1
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)



class MemoryBookV4_2(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV4_2, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.register_buffer('count', torch.zeros([self.K, 1], dtype=torch.long))
        self.register_buffer('max_dist', torch.zeros([self.K, 1]))
        self.register_buffer('all_dist', torch.zeros([self.K, 1]))
        self.register_buffer('std', torch.zeros([self.K, self.D]))
        self.mode = mode
        logger.info("MemoryBookV4_2 initialized", enqueue=True)
        logger.info(f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        with torch.no_grad():
            # Remove manual device management
            if self.mode == "train":
                memory_matric = self.embedding.weight
            elif self.mode == "test":
                choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
                memory_matric = self.embedding.weight[choice_index]
            else:
                raise ValueError("Mode parameter invalid")

            latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
            latents_shape = latents.shape
            flat_latents = latents.view(-1, self.D)  # [BHW x D]

            # Compute L2 distance between latents and embedding weights
            dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
                   torch.sum(memory_matric ** 2, dim=1) - \
                   2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

            # Get the encoding that has the min distance
            encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

            # Convert to one-hot encodings
            device = latents.device
            encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
            encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

            # Update status parameters
            if self.mode == "train":
                count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
                self.count += count

                # Record the furthest distance max_dist and the corresponding vector std
                max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
                max_dist = max_dist.unsqueeze(1)  # [K,1]

                self.all_dist += torch.sum(dist * encoding_one_hot, dim=0).unsqueeze(1)

                max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
                self.max_dist = max_dist.unsqueeze(1)

                update_index = update_index.nonzero().squeeze()
                max_index = max_index[update_index]
                self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

            # Quantize the latents
            quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
            quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        max_index = torch.argmax(self.all_dist)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"Updated {update_index.shape[0]} memory items", enqueue=True)
            logger.log("STATUS",
                       f"Update item {max_index} recent feature count {self.count[max_index].item()} max distance {self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"Max recent feature count: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"Max max distance: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "No updates to memory matrix", enqueue=True)
            self.count.zero_()
            self.max_dist.zero_()
            self.all_dist.zero_()
            self.std.zero_()
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D, device=self.std.device) * self.std[max_index]
            self.embedding.weight.data[index] = sample
        self.count.zero_()
        self.max_dist.zero_()
        self.all_dist.zero_()
        self.std.zero_()


class MemoryBookV5(nn.Module):
    # 以max_dist为标准，确定max_index

    # v1 将std改为 self.std[update_index] = (self.std[update_index] + flat_latents[max_index] - self.embedding.weight.data[update_index])/2
    # v2 将std 改为最远的特征点 max_dist改为映射到该点的特征点距离总和
    # v3 将std 改为最远的几个特征点求平均
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV5, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV5 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)

        max_index = torch.argmax(self.max_dist)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long)
        self.max_dist = torch.zeros([self.K, 1])
        self.std = torch.zeros([self.K, self.D])


class MemoryBookV5_1(nn.Module):
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV5_1, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV5_1 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = (self.std[update_index] + flat_latents[max_index] - self.embedding.weight.data[
                update_index]) / 2

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)

        max_index = torch.argmax(self.max_dist)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long)
            self.max_dist = torch
            self.max_dist = torch.zeros([self.K, 1])
            self.std = torch.zeros([self.K, self.D])
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV5_2(nn.Module):

    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV5_2, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV5_2 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = self.max_dist + torch.mean(dist * encoding_one_hot, dim=0).unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        # Quantize the latents
        quantized_latents = torch.matmul(encoding_one_hot, memory_matric)  # [BHW, D]
        quantized_latents = quantized_latents.view(latents_shape)  # [B x H x W x D]

        # Add the residue back to the latents
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)

        max_index = torch.argmax(self.max_dist)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV5_3(nn.Module):

    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV5_3, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV5_3 initialized", enqueue=True)
        logger.log("STATUS", f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = self.max_dist + torch.mean(dist * encoding_one_hot, dim=0).unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        att_weight = F.linear(flat_latents, memory_matric.detach())
        quantized_latents = F.linear(att_weight, memory_matric.T.detach())
        quantized_latents = quantized_latents.view(latents_shape)

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        prob_count = self.count / torch.sum(self.count)

        max_index = torch.argmax(self.max_dist / (self.count + torch.tensor(1e-8)))
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV6(nn.Module):
    # 在V4_2的基础上，将ont_hot特征选择改为了
    # att_weight = F.linear(flat_latents, memory_matric.detach())
    # quantized_latents = F.linear(att_weight, memory_matric.T.detach())
    # quantized_latents = quantized_latents.view(latents_shape)
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV6, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV6 initialized", enqueue=True)
        logger.info(f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)
            self.all_dist = self.all_dist.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            self.all_dist = self.all_dist + torch.sum(dist * encoding_one_hot, dim=0).unsqueeze(1)

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        att_weight = F.linear(flat_latents, memory_matric.detach())
        quantized_latents = F.linear(att_weight, memory_matric.T.detach())
        quantized_latents = quantized_latents.view(latents_shape)

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        max_index = torch.argmax(self.all_dist)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV6_1(nn.Module):
    # 在V4_2的基础上，将ont_hot特征选择改为了
    # att_weight = F.linear(flat_latents, memory_matric.detach())
    # quantized_latents = F.linear(att_weight, memory_matric.T.detach())
    # quantized_latents = quantized_latents.view(latents_shape)
    # v1将max_index改为了count
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV6_1, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV6_1 initialized", enqueue=True)
        logger.info(f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)
            self.all_dist = self.all_dist.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            self.all_dist = self.all_dist + torch.sum(dist * encoding_one_hot, dim=0).unsqueeze(1)

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        att_weight = F.linear(flat_latents, memory_matric.detach())
        quantized_latents = F.linear(att_weight, memory_matric.T.detach())
        quantized_latents = quantized_latents.view(latents_shape)

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        max_index = torch.argmax(self.count)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)


class MemoryBookV6_2(nn.Module):
    # 在V4_2的基础上，将ont_hot特征选择改为了
    # att_weight = F.linear(flat_latents, memory_matric.detach())
    # quantized_latents = F.linear(att_weight, memory_matric.T.detach())
    # quantized_latents = quantized_latents.view(latents_shape)
    # v1将max_index改为了count
    # v2将max_index改为了max_dist
    def __init__(self,
                 num_embeddings=50,
                 embedding_dim=256,
                 threshold: int = 5,
                 mode="train"):
        super(MemoryBookV6_2, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.weight.requires_grad = False

        self.threshold_count = torch.tensor(threshold)
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        self.mode = mode
        logger.info("MemoryBookV6_2 initialized", enqueue=True)
        logger.info(f"Matrix shape {self.K} x {self.D}", enqueue=True)

    def forward(self, latents):
        if self.count.device != latents.device:
            self.count = self.count.to(latents.device)
            self.max_dist = self.max_dist.to(latents.device)
            self.std = self.std.to(latents.device)
            self.all_dist = self.all_dist.to(latents.device)

        if self.mode == "train":
            memory_matric = self.embedding.weight.data
        elif self.mode == "test":
            choice_index = torch.nonzero(torch.gt(self.count, self.threshold_count).squeeze()).flatten()
            memory_matric = self.embedding.weight.data[choice_index]
        else:
            raise ValueError("Mode parameter invalid")

        latents = latents.permute(0, 2, 3, 1).contiguous()  # [B x D x H x W] -> [B x H x W x D]
        latents_shape = latents.shape
        flat_latents = latents.view(-1, self.D)  # [BHW x D]

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(flat_latents ** 2, dim=1, keepdim=True) + \
               torch.sum(memory_matric ** 2, dim=1) - \
               2 * torch.matmul(flat_latents, memory_matric.t())  # [BHW x K]

        # Get the encoding that has the min distance
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)  # [BHW, 1]

        # Convert to one-hot encodings
        device = latents.device
        encoding_one_hot = torch.zeros(encoding_inds.size(0), memory_matric.shape[0], device=device)
        encoding_one_hot.scatter_(1, encoding_inds, 1)  # [BHW x K]

        # update stauts parmeter
        if self.mode == "train":
            count = torch.sum(encoding_one_hot, dim=0, dtype=torch.long).unsqueeze(1)  # [k,1]
            self.count += count

            # 记录最远的距离max_dist及相对特征的向量std
            max_dist, max_index = torch.max(dist * encoding_one_hot, dim=0)
            max_dist = max_dist.unsqueeze(1)  # [K,1]

            self.all_dist = self.all_dist + torch.sum(dist * encoding_one_hot, dim=0).unsqueeze(1)

            max_dist, update_index = torch.max(torch.cat([self.max_dist, max_dist], dim=1), dim=1)
            self.max_dist = max_dist.unsqueeze(1)

            update_index = update_index.nonzero().squeeze()
            max_index = max_index[update_index]
            self.std[update_index] = flat_latents[max_index] - memory_matric[update_index]

        att_weight = F.linear(flat_latents, memory_matric.detach())
        quantized_latents = F.linear(att_weight, memory_matric.T.detach())
        quantized_latents = quantized_latents.view(latents_shape)

        return quantized_latents.permute(0, 3, 1, 2).contiguous()
        # [B x D x H x W]

    def update(self):
        logger.info("Updating embeddings...")
        max_index = torch.argmax(self.max_dist)
        update_index = torch.nonzero(torch.gt(self.threshold_count, self.count).squeeze())  # [k,1]
        if torch.any(update_index):
            logger.log("STATUS", f"threshold: {self.threshold_count}", enqueue=True)
            logger.log("STATUS", f"更新了{update_index.shape[0]}个记忆项", enqueue=True)
            logger.log("STATUS",
                       f"更新项{max_index} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item()}",
                       enqueue=True)
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}", enqueue=True)
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item()}", enqueue=True)
        else:
            logger.log("STATUS", "没有更新记忆矩阵", enqueue=True)
            self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
            self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
            self.std = torch.zeros([self.K, self.D], requires_grad=False)
            return

        for index in update_index:
            sample = self.embedding.weight.data[max_index] + torch.rand(self.D).to(self.std.device) * self.std[
                max_index]
            self.embedding.weight.data[index] = sample
        self.count = torch.zeros([self.K, 1], dtype=torch.long, requires_grad=False)
        self.max_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.all_dist = torch.zeros([self.K, 1], requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)

class MemoryBook(nn.Module):
    def __init__(self,
                 num_embeddings=400,
                 embedding_dim=2048,
                 threshold: int = 5):
        super(MemoryBook, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.requires_grad = False

        # The register buffer keeps count and threshold when the model is saved
        self.threshold = nn.Parameter(torch.full((self.K,), threshold), requires_grad=False)
        self.count = nn.Parameter(torch.zeros(self.K), requires_grad=False)
        self.all_dist = torch.zeros(self.K, requires_grad=False)
        self.max_dist = torch.zeros(self.K, requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        logger.info(f"MemoryBook initialized Matrix shape {self.K} x {self.D}", enqueue=True)

    def _apply(self, fn):
        super(MemoryBook, self)._apply(fn)

        self.all_dist = fn(self.all_dist)
        self.max_dist = fn(self.max_dist)
        self.std = fn(self.std)
        return self

    def forward(self, latents):
        with torch.no_grad():
            # Retain memory items larger than the threshold during testing
            if self.training:
                memorymetrix = self.embedding.weight.data
            else:
                memorymetrix = self.embedding.weight.data[self.count > self.threshold]
                if memorymetrix.shape[0] == 0:
                    raise "MemoryBook did not train the embedding"

            # Dimension transformation
            B, D, H, W = latents.shape
            flat_latents = latents.permute(0, 2, 3, 1).reshape(-1, D).contiguous()  # [BHW x D]

            # Compute L2 distance between latents and embedding weights
            dist = torch.cdist(flat_latents, memorymetrix, p=2)  # [BHW x K]

            # Convert to one-hot encodings
            device = latents.device
            encoding_one_hot = torch.zeros(flat_latents.shape[0], memorymetrix.shape[0], device=device)
            encoding_one_hot.scatter_(1, torch.argmin(dist, dim=1).unsqueeze(1), 1)  # [BHW x K]

            # Update stauts parmeter
            if self.training:
                self.count += torch.sum(encoding_one_hot, dim=0)
                encoding_dist = encoding_one_hot * dist  # [BHW x K]
                self.all_dist += torch.sum(encoding_dist, dim=0)
                max_dist, max_index = torch.max(encoding_dist, dim=0)  # [K]
                updates = max_dist > self.max_dist  # [K]
                if torch.any(updates):
                    self.max_dist = torch.max(self.max_dist, max_dist)
                    self.std[updates] = flat_latents[max_index[updates]] - memorymetrix[updates]

            # Replace the latents
            quantized_latents = torch.matmul(encoding_one_hot, memorymetrix)  # [BHW, D]
            quantized_latents = quantized_latents.reshape(B, H, W, D).permute(0, 3, 1,
                                                                              2).contiguous()  # [B x D x H x W]

        # Gradient return skips this module
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents  # [B x D x H x W]

    def update(self):
        logger.info("Updating embedding")
        updates = self.count < self.threshold
        max_index = torch.argmax(self.all_dist)
        num_updates = updates.sum()
        if num_updates == 0:
            logger.log("STATUS", f"| 没有记忆项更新")
        else:
            sample = self.embedding.weight.data[max_index].unsqueeze(0) + torch.rand(num_updates, self.D,
                                                                                     device=self.std.device) * \
                     self.std[max_index]
            self.embedding.weight.data[updates] = sample
            logger.log("STATUS", f"threshold {self.threshold[0].item()}")
            logger.log("STATUS", f"更新了{num_updates.item()}个记忆项")
            logger.log("STATUS",
                       f"更新项{max_index.item()} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item():.4f}")
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}")
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item():.4f}")
            logger.log("STATUS", f"max_all_dist {max(self.all_dist).item():.4f}")

        self.count.zero_()
        self.all_dist.zero_()
        self.max_dist.zero_()
        self.std.zero_()

class MemoryBookPlus(nn.Module):
    def __init__(self,
                 num_embeddings=400,
                 embedding_dim=2048,
                 threshold: int = 5):
        super(MemoryBookPlus, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.requires_grad = False

        # The register buffer keeps count and threshold when the model is saved
        self.count = nn.Parameter(torch.zeros(self.K), requires_grad=False)
        self.threshold = nn.Parameter(torch.full((self.K,), threshold), requires_grad=False)
        logger.info(f"MemoryBookPlus initialized Matrix shape {self.K} x {self.D}", enqueue=True)

    # def _apply(self, fn):
    #     super(MemoryBookPlus, self)._apply(fn)
    #     self.all_dist = fn(self.all_dist)
    #     self.max_dist = fn(self.max_dist)
    #     self.std = fn(self.std)
    #     return self

    def forward(self, latents):
        with torch.no_grad():
            # Retain memory items larger than the threshold during testing
            memorymetrix = self.embedding.weight.data

            # Dimension transformation
            B, D, H, W = latents.shape
            flat_latents = latents.permute(0, 2, 3, 1).reshape(-1, D).contiguous()  # [BHW x D]

            # Compute L2 distance between latents and embedding weights
            dist = torch.cdist(flat_latents, memorymetrix, p=2)  # [BHW x K]

            # Convert to one-hot encodings
            device = latents.device
            encoding_one_hot = torch.zeros(flat_latents.shape[0], memorymetrix.shape[0], device=device)
            encoding_one_hot.scatter_(1, torch.argmin(dist, dim=1).unsqueeze(1), 1)  # [BHW x K]

            # Update stauts parmeter
            if self.training:
                self.count += torch.sum(encoding_one_hot, dim=0)
                encoding_dist = torch.sum(encoding_one_hot * dist,dim=1)  # [BHW]
                prob = F.sigmoid(encoding_dist)
                w = torch.poisson(prob)
                if w.sum()>=10:
                    embedding_item = torch.mean(flat_latents * w.unsqueeze(1), dim=0)
                    update_index = torch.argmin(self.count)
                    self.embedding.weight.data[update_index] = embedding_item
                else:
                    logger.info(f"没有记忆项更新")
                self.count.zero_()

            # Replace the latents
            quantized_latents = torch.matmul(encoding_one_hot, memorymetrix)  # [BHW, D]
            quantized_latents = quantized_latents.reshape(B, H, W, D).permute(0, 3, 1, 2).contiguous()  # [B x D x H x W]

        # Gradient return skips this module
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents  # [B x D x H x W]

    # def update(self):
    #     logger.info("Updating embedding")
    #     updates = self.count < self.threshold
    #     max_index = torch.argmax(self.all_dist)
    #     num_updates = updates.sum()
    #     if num_updates == 0:
    #         logger.log("STATUS", f"| 没有记忆项更新")
    #     else:
    #         sample = self.embedding.weight.data[max_index].unsqueeze(0) + torch.rand(num_updates, self.D,
    #                                                                                  device=self.std.device) * \
    #                  self.std[max_index]
    #         self.embedding.weight.data[updates] = sample
    #         logger.log("STATUS", f"threshold {self.threshold[0].item()}")
    #         logger.log("STATUS", f"更新了{num_updates.item()}个记忆项")
    #         logger.log("STATUS",
    #                    f"更新项{max_index.item()} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item():.4f}")
    #         logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}")
    #         logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item():.4f}")
    #         logger.log("STATUS", f"max_all_dist {max(self.all_dist).item():.4f}")
    #
    #     self.count.zero_()
    #     self.all_dist.zero_()
    #     self.max_dist.zero_()
    #     self.std.zero_()


class MemoryBookAnomaly(nn.Module):
    def __init__(self,
                 num_embeddings=400,
                 embedding_dim=2048,
                 threshold: int = 5):
        super(MemoryBookAnomaly, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(0, 1)
        self.embedding.requires_grad = False

        # The register buffer keeps count and threshold when the model is saved
        self.threshold = nn.Parameter(torch.full((self.K,), threshold), requires_grad=False)
        self.count = nn.Parameter(torch.zeros(self.K), requires_grad=False)
        self.all_dist = torch.zeros(self.K, requires_grad=False)
        self.max_dist = torch.zeros(self.K, requires_grad=False)
        self.std = torch.zeros([self.K, self.D], requires_grad=False)
        logger.info(f"MemoryBookAnomaly initialized Matrix shape {self.K} x {self.D}", enqueue=True)

    def _apply(self, fn):
        super(MemoryBookAnomaly, self)._apply(fn)

        self.all_dist = fn(self.all_dist)
        self.max_dist = fn(self.max_dist)
        self.std = fn(self.std)
        return self

    def forward(self, latents, label):
        with torch.no_grad():
            # Retain memory items larger than the threshold during testing
            if self.training:
                memorymetrix = self.embedding.weight.data
            else:
                memorymetrix = self.embedding.weight.data[self.count > self.threshold]
                if memorymetrix.shape[0] == 0:
                    raise "MemoryBook did not train the embedding"

            # Dimension transformation
            B, D, H, W = latents.shape
            flat_latents = latents.permute(0, 2, 3, 1).reshape(-1, D).contiguous()  # [BHW x D]

            # Compute L2 distance between latents and embedding weights
            dist = torch.cdist(flat_latents, memorymetrix, p=2)  # [BHW x K]

            # Convert to one-hot encodings
            device = latents.device
            encoding_one_hot = torch.zeros(flat_latents.shape[0], memorymetrix.shape[0], device=device)
            encoding_one_hot.scatter_(1, torch.argmin(dist, dim=1).unsqueeze(1), 1)  # [BHW x K]

            # Update stauts parmeter
            if self.training:
                mask = label.unsqueeze(1).repeat(1, H * W).flatten()
                mask = torch.where(mask == 0)[0]
                self.count += torch.sum(encoding_one_hot[mask], dim=0)
                encoding_dist = encoding_one_hot[mask] * dist[mask]  # [BHW x K]
                self.all_dist += torch.sum(encoding_dist, dim=0)
                max_dist, max_index = torch.max(encoding_dist, dim=0)  # [K]
                updates = max_dist > self.max_dist  # [K]
                if torch.any(updates):
                    self.max_dist = torch.max(self.max_dist, max_dist)
                    self.std[updates] = flat_latents[mask][max_index[updates]] - memorymetrix[updates]

            # Replace the latents
            quantized_latents = torch.matmul(encoding_one_hot, memorymetrix)  # [BHW, D]
            quantized_latents = quantized_latents.reshape(B, H, W, D).permute(0, 3, 1,
                                                                              2).contiguous()  # [B x D x H x W]

        # Gradient return skips this module
        quantized_latents = latents + (quantized_latents - latents).detach()

        return quantized_latents  # [B x D x H x W]

    def update(self):
        logger.info("Updating embedding")
        updates = self.count < self.threshold
        max_index = torch.argmax(self.all_dist)
        num_updates = updates.sum()
        if num_updates == 0:
            logger.log("STATUS", f"| 没有记忆项更新")
        else:
            sample = self.embedding.weight.data[max_index].unsqueeze(0) + torch.rand(num_updates, self.D,
                                                                                     device=self.std.device) * \
                     self.std[max_index]
            self.embedding.weight.data[updates] = sample
            logger.log("STATUS", f"threshold {self.threshold[0].item()}")
            logger.log("STATUS", f"更新了{num_updates.item()}个记忆项")
            logger.log("STATUS",
                       f"更新项{max_index.item()} 最近特征数{self.count[max_index].item()} 最远距离{self.max_dist[max_index].item():.4f}")
            logger.log("STATUS", f"最大最近特征数: {max(self.count).item()}")
            logger.log("STATUS", f"最大最远距离: {max(self.max_dist).item():.4f}")
            logger.log("STATUS", f"max_all_dist {max(self.all_dist).item():.4f}")

        self.count.zero_()
        self.all_dist.zero_()
        self.max_dist.zero_()
        self.std.zero_()


class ConnectivityLayer(nn.Module):
    # 增加8个方向的连通性并进行压缩
    def __init__(self, in_channels=1, out_channels=3):
        super(ConnectivityLayer, self).__init__()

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

        self.to_one = nn.Conv2d(in_channels,1,kernel_size=1,stride=1,bias=False)
        self.conv = nn.Conv2d(in_channels, 8, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False)
        self.conv.weight = nn.Parameter(kernels.unsqueeze(1), requires_grad=False)
        self.conv1 = nn.ConvTranspose2d(in_channels + 8, out_channels, kernel_size=(1, 1), stride=(1, 1), bias=False)

    def forward(self, x):
        skip = x
        if x.shape[1] != 1:
            x = self.to_one(x)
        x = torch.cat([skip, self.conv(x)], dim=1)
        x = F.leaky_relu_(self.conv1(x))
        return x


def make_window(x, N):
    """
    将输入张量x从形状(B, C, W, H)切割为形状(B*N**2, C, W/N, H/N)

    参数:
        x (torch.Tensor): 输入张量，形状为 (B, C, W, H)
        N (int): 每个维度上的窗口数量，总窗口数为 N**2

    返回:
        torch.Tensor: 重排后的张量，形状为 (B*N**2, C, W/N, H/N)
    """
    B, C, W, H = x.shape
    assert W % N == 0 or H % N == 0, "W和H必须能被N整除。"

    window_size_w = W // N
    window_size_h = H // N

    windows_w = x.unfold(2, window_size_w, window_size_w)
    windows_h = windows_w.unfold(3, window_size_h, window_size_h)

    windows = windows_h.permute(0, 2, 4, 1, 3, 5).reshape(B * N ** 2, C, window_size_w, window_size_h)

    return windows


def window_reverse(x, N, original_W, original_H):
    """
    将输入张量x从形状(B*N**2, C, W/N, H/N)恢复到形状(B, C, W, H)

    参数:
        x (torch.Tensor): 输入张量，形状为 (B*N**2, C, W/N, H/N)
        N (int): 每个维度上的窗口数量，总窗口数为 N**2
        original_W (int): 原始张量的宽度 W
        original_H (int): 原始张量的高度 H

    返回:
        torch.Tensor: 恢复后的张量，形状为 (B, C, W, H)
    """

    B = x.size(0) // (N ** 2)
    C = x.size(1)

    window_size_w = original_W // N
    window_size_h = original_H // N

    x = x.view(B, N, N, C, window_size_w, window_size_h)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, N * window_size_w, N * window_size_h)

    return x


class ReceptiveField(torch.nn.Module):
    def __init__(self, size: int = 39, pad: int = 19):
        super(ReceptiveField, self).__init__()
        self.conv = nn.Conv2d(1, 1, kernel_size=size, stride=1, padding=pad, bias=False)
        self.conv.weight.data = torch.ones_like(self.conv.weight, requires_grad=False)

    def forward(self, x):
        print(self.conv(x).shape)
        return self.conv(x).flatten() == 0


# 自定义学习率调度器
class LRScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, n_fixed, total_epochs, initial_lr=0.01, final_lr=0.001, last_epoch=-1):
        self.n_fixed = n_fixed
        self.total_epochs = total_epochs
        self.initial_lr = initial_lr
        self.final_lr = final_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.n_fixed:
            return [self.initial_lr for _ in self.optimizer.param_groups]
        else:
            decay_epoch = self.last_epoch - self.n_fixed
            decay_epochs = self.total_epochs - self.n_fixed
            decay_factor = decay_epoch / decay_epochs
            current_lr = self.initial_lr * (1 - decay_factor) + self.final_lr * decay_factor
            return [current_lr for _ in self.optimizer.param_groups]

def position_embedding(size, N):
    x = torch.linspace(0, 1, size)
    y = torch.linspace(0, 1, size)

    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')

    flattened_x = grid_x.flatten()
    flattened_y = grid_y.flatten()
    flattened_grid = torch.stack([flattened_x, flattened_y], dim=1)
    flattened_grid = flattened_grid.repeat(N, 1)
    return flattened_grid


class PositionalEmbedding(nn.Module):
    def __init__(self, size, N):
        super(PositionalEmbedding, self).__init__()
        self.postion_embedding = position_embedding(size, N)

    def forward(self, position):
        w = F.softmax(torch.cdist(self.postion_embedding, position, p=2), dim=1)
        pos = self.postion_embedding
        return w, pos

if __name__ == "__main__":
    B, C, W, H = 2, 3, 256, 256
    x = torch.randn(B, 1, W, H)
    model = ConnectivityLayer(1, 64)
    print(model(x))
    model = ConnectivityLayer(C, 64)
    x = torch.randn(B, C, W, H)
    print(model(x))
