import torch
import torch.nn as nn
from torch import Tensor
from model.utils import MemoryQueue, Codebook, BasicBlock, Bottleneck, conv3x3, conv1x1, CoordConv2d, deconv2x2
from typing import Type, Any, Callable, Union, List, Optional
import torch.nn.functional as F
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights


class VQ_layer(nn.Module):
    #   vq：
    #   x0->conv3*3->BN->relu->conv3*3->BN->relu->conv3*3->BN->relu---v
    #   x1->conv3*3->BN->relu->conv3*3->BN->relu------------------------>block->out
    #   x2->conv3*3->BN->relu-----------------------------------------^
    #    |-->vq-------------------------------------------------------^
    #   not vq：
    #   x0->conv3*3->BN->relu->conv3*3->BN->relu--v
    #   x1->conv3*3->BN->relu------------------------>block->out
    #   x2----------------------------------------^

    def __init__(self,
                 block: Type[Union[BasicBlock, Bottleneck]],
                 layers: int,
                 vq: bool,
                 groups: int = 1,
                 width_per_group: int = 64,
                 norm_layer: Optional[Callable[..., nn.Module]] = None,
                 k: int = 200,
                 ):
        super(VQ_layer, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.groups = groups
        self.base_width = width_per_group
        self.in_channels = 256 * block.expansion
        self.dilation = 1
        self.vq = vq
        self.catwidth = 1024 + (16 + 16 + 16) * block.expansion if self.vq else 1024 * 3
        self.bn_layer = self._make_layer(block, 512, layers, stride=2)

        if self.vq:
            print("You are running a VQ Version")
            self.relu = nn.ReLU(inplace=True)

            self.conv1_r = conv3x3(64 * block.expansion, 16 * block.expansion)
            self.bn1_r = norm_layer(16 * block.expansion)
            self.conv2_r = conv3x3(128 * block.expansion, 16 * block.expansion)
            self.bn2_r = norm_layer(16 * block.expansion)
            self.conv3_r = conv3x3(256 * block.expansion, 16 * block.expansion)
            self.bn3_r = norm_layer(16 * block.expansion)

            self.conv1 = conv3x3((16 + 0) * block.expansion, 16 * block.expansion, 2)
            self.bn1 = norm_layer(16 * block.expansion)
            self.conv2 = conv3x3(16 * block.expansion, 16 * block.expansion, 2)
            self.bn2 = norm_layer(16 * block.expansion)
            self.conv3 = conv3x3((0 + 16) * block.expansion, 16 * block.expansion, 2)
            self.bn3 = norm_layer(16 * block.expansion)
            self.conv4 = conv1x1((256) * block.expansion, 256 * block.expansion, 1)
            self.bn4 = norm_layer(256 * block.expansion)

            # todo sru
            # self.sru3 = SRU(1024,256)
            # self.vq1 = VectorQuantizer(400, 256)
            # self.vq2 = VectorQuantizer(400, 512)
            self.vq3 = Codebook(k, 1024)
        else:
            self.conv1 = conv3x3((64) * block.expansion, 128 * block.expansion, 2)
            self.bn1 = norm_layer(128 * block.expansion)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = conv3x3(128 * block.expansion, 256 * block.expansion, 2)
            self.bn2 = norm_layer(256 * block.expansion)
            self.conv3 = conv3x3((128) * block.expansion, 256 * block.expansion, 2)
            self.bn3 = norm_layer(256 * block.expansion)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block: Type[Union[BasicBlock, Bottleneck]], planes: int, blocks: int,
                    stride: int = 1, dilate: bool = False) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.in_channels != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.catwidth, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.catwidth, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.in_channels = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        l1, l2, l3 = x[0], x[1], x[2]
        if self.vq:
            loss1, loss2 = 0, 0
            l3_, loss3 = self.vq3(l3)

            l1 = self.relu(self.bn1_r(self.conv1_r(l1)))
            l2 = self.relu(self.bn2_r(self.conv2_r(l2)))
            l3 = self.relu(self.bn3_r(self.conv3_r(l3)))

            l1_ = self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(l1))))))
            l2_ = self.relu(self.bn3(self.conv3(l2)))

            feature = torch.cat([l1_, l2_, l3, l3_], 1)
        else:
            l1 = self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(l1))))))
            l2 = self.relu(self.bn3(self.conv3(l2)))
            feature = torch.cat([l1, l2, l3], 1)
        output = self.bn_layer(feature)

        if self.vq:
            return output.contiguous(), loss1 + loss2 + loss3
        else:
            return output.contiguous(), 0


class OffsetNet(torch.nn.Module):

    def __init__(self, gamma=1, n_channel=3, bn=True):
        super(OffsetNet, self).__init__()

        self.gamma = gamma

        class ResBlock(nn.Module):
            def __init__(self, in_channels, out_channels, mid_channels=None, bn=False):
                super(ResBlock, self).__init__()
                if mid_channels is None:
                    mid_channels = out_channels

                layers = [
                    nn.ReLU(),
                    nn.Conv2d(in_channels, mid_channels,
                              kernel_size=3, stride=1, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(mid_channels, out_channels,
                              kernel_size=1, stride=1, padding=0)
                ]
                if bn:
                    layers.insert(2, nn.BatchNorm2d(out_channels))
                self.convs = nn.Sequential(*layers)

            def forward(self, x):
                return x + self.convs(x)

        self.conv_offset1 = nn.Sequential(
            CoordConv2d(n_channel, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            CoordConv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv_offset2 = nn.Sequential(
            ResBlock(64, 64, bn=bn),
            nn.BatchNorm2d(64),
        )
        self.conv_offset3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )
        self.conv_offset4 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )
        self.conv_offset3_ = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )
        self.conv_offset4_ = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

        class Smooth_Loss(nn.Module):
            def __init__(self, channels=2, ks=7, alpha=1):
                super(Smooth_Loss, self).__init__()
                self.alpha = alpha
                self.ks = ks
                filter = torch.FloatTensor([[-1 / (ks ** 2 - 1)] * ks] * ks).cuda()
                filter[ks // 2, ks // 2] = 1

                self.filter = filter.view(1, 1, ks, ks).repeat(1, channels, 1, 1)

            def forward(self, gen_frames):
                gen_frames = nn.functional.pad(gen_frames, (self.ks // 2, self.ks // 2, self.ks // 2, self.ks // 2))
                smooth = nn.functional.conv2d(gen_frames, self.filter).abs()

                return (smooth ** self.alpha).mean()

        self.loss_smooth2 = Smooth_Loss(ks=3)
        self.loss_smooth1 = Smooth_Loss(ks=3)
        self.scale1 = 2 * 8 / 256
        self.scale2 = 2 * 3 / 256

    def forward(self, x, test=False):
        bs, c, w, h = x.size()

        x1 = self.conv_offset1(x)
        x2 = torch.cat([self.conv_offset2(x1), x1], dim=1)
        offset1 = self.conv_offset4(x2) * self.scale1
        offset2 = self.conv_offset3(x2) * self.scale2
        offset1_ = self.conv_offset4_(x2) * self.scale1
        offset2_ = self.conv_offset3_(x2) * self.scale2

        offset1 = F.interpolate(offset1, (w, h), mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
        offset2 = F.interpolate(offset2, (w, h), mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
        offset1_ = F.interpolate(offset1_, (w, h), mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
        offset2_ = F.interpolate(offset2_, (w, h), mode='bilinear', align_corners=True).permute(0, 2, 3, 1)

        gridY = torch.linspace(-1, 1, steps=h).view(1, -1, 1, 1).expand(bs, w, h, 1)
        gridX = torch.linspace(-1, 1, steps=w).view(1, 1, -1, 1).expand(bs, w, h, 1)
        grid = torch.cat((gridX, gridY), dim=3).type(torch.float32).cuda()
        grid1 = torch.clamp(offset1 + grid, min=-1, max=1)
        grid2 = torch.clamp(offset2 + grid, min=-1, max=1)
        grid1_ = torch.clamp(offset1_ + grid, min=-1, max=1)
        grid2_ = torch.clamp(offset2_ + grid, min=-1, max=1)

        out1 = F.grid_sample(x, grid1, align_corners=True)
        out2 = F.grid_sample(out1, grid2, align_corners=True)

        if test:
            return out2, (offset1 ** 2).sum(dim=-1) ** 0.5, (offset2 ** 2).sum(dim=-1) ** 0.5, (offset1_ ** 2).sum(
                dim=-1) ** 0.5, (offset2_ ** 2).sum(dim=-1) ** 0.5, grid1_, grid2_, grid2
        else:
            transposed = F.grid_sample(F.grid_sample(out2, grid2_, align_corners=True), grid1_, align_corners=True)

            offset_loss = ((offset1 ** 2).sum(dim=-1) ** 0.5).mean() + ((offset2 ** 2).sum(dim=-1) ** 0.5).mean() + \
                          self.loss_smooth1(offset1.permute(0, 3, 1, 2)) + self.loss_smooth2(
                offset2.permute(0, 3, 1, 2)) + \
                          self.loss_smooth1(offset1_.permute(0, 3, 1, 2)) + self.loss_smooth2(
                offset2_.permute(0, 3, 1, 2)) + \
                          F.mse_loss(transposed, x) * self.gamma

            return out1, out2, offset_loss


class Encoder(torch.nn.Module):
    # wide_resnet50_2 model modification

    def __init__(self):
        super(Encoder, self).__init__()

        self.model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2)
        self.conv1 = self.model.conv1
        self.bn1 = self.model.bn1
        self.relu = self.model.relu
        self.maxpool = self.model.maxpool

        self.layer1 = self.model.layer1
        self.layer2 = self.model.layer2
        self.layer3 = self.model.layer3

        del self.model

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        a = self.layer1(x)
        b = self.layer2(a)
        c = self.layer3(b)

        return [a, b, c]


class Decoder(torch.nn.Module):

    def __init__(
            self,
            block: Type[Union[BasicBlock, Bottleneck]],
            layers: List[int],
            groups: int = 1,
            width_per_group: int = 64 * 2
    ):
        super(Decoder, self).__init__()

        self.dilation = 1
        self.inplanes = 512 * block.expansion
        self.groups = groups
        self.base_width = width_per_group

        self._norm_layer = nn.BatchNorm2d

        self.layers = nn.ModuleDict()
        self.layers['4'] = self._make_layer(block, 256, layers[0], stride=2)
        self.layers['3'] = self._make_layer(block, 128, layers[1], stride=2)
        self.layers['2'] = self._make_layer(block, 64, layers[2], stride=2)
        self.layers['1'] = self._make_layer(block, 3, layers[3], stride=2)
        self.layers['0'] = nn.Sequential(
            nn.Conv2d(12, 6, kernel_size=(1, 1), stride=(1, 1), bias=False),
            nn.BatchNorm2d(6, eps=1e-05, momentum=0.1),
            nn.ConvTranspose2d(6, 3, kernel_size=(2, 2), stride=(2, 2), bias=False),
            nn.BatchNorm2d(3, eps=1e-05, momentum=0.1),
            nn.Conv2d(3, 1, kernel_size=(1, 1), stride=(1, 1), bias=False),
            nn.ReLU(inplace=True)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block: Type[Union[BasicBlock, Bottleneck]], planes: int, blocks: int,
                    stride: int = 1, dilate: bool = False) -> nn.Sequential:
        norm_layer = self._norm_layer
        upsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            upsample = nn.Sequential(
                deconv2x2(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, upsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        for layer in self.layers:
            x = layer(x)

        return x


class EncoderV1(torch.nn.Module):
    # wide_resnet50_2 model modification

    def __init__(self):
        super(Encoder, self).__init__()

        self.model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2)
        self.conv1 = self.model.conv1
        self.bn1 = self.model.bn1
        self.relu = self.model.relu
        self.maxpool = self.model.maxpool

        self.layer1 = self.model.layer1
        self.layer2 = self.model.layer2
        self.layer3 = self.model.layer3

        del self.model

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        a = self.layer1(x)
        b = self.layer2(a)
        c = self.layer3(b)

        return [a, b, c]


if __name__ == '__main__':
    from model.utils import AttnBottleneck

    torch.cuda.set_device("cuda:1")
    encoder = Encoder()
    print(encoder)
    vq = VQ_layer(AttnBottleneck, 3, vq=True, k=400)
    decoder = Decoder(Bottleneck, [3, 4, 6, 3])
    print(decoder)
    encoder = encoder.cuda()
    vq = vq.cuda()
    decoder = decoder.cuda()
    for i in range(5):
        img = torch.randn([16, 3, 256, 256]).cuda()
        inputs = encoder(img)
        vq_, vq_loss = vq(inputs)
        outputs = decoder(vq_)
        # for module in vq.modules():
        #     if isinstance(module, MemoryQueue):
        #         module.enque(inputs[2])
        #         module.update()
        # print(img_.shape)
        print(inputs[0].shape, inputs[1].shape, inputs[2].shape)
        print(outputs.shape)
        # print(vq)
        # print(vq_loss.item())
        # print(outputs[0].shape, outputs[1].shape, outputs[2].shape)
    vq.vq3.update()
