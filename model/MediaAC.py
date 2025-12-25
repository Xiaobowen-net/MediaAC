import torchvision.models
import torch.nn as nn
from model.base import Decoder
from model import utils


class MediaAC(nn.Module):
    def __init__(self, cf):
        super().__init__()

        self.encoder = cf['use_encoder_layers']
        self.tpl = cf['use_topology_layers']
        self.memory = cf['use_memory_layers']

        self.encoder_layers = nn.ModuleDict()
        encoder_params = cf['encoder']
        encoder = getattr(torchvision.models, encoder_params['type'])(weights=encoder_params['weights'])
        upper_layer = 0
        for idx, layer in enumerate(self.encoder):
            if 0 not in self.tpl and idx == 0:
                encoder.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            encoder_layer = nn.Sequential(*(list(encoder.children())[upper_layer:layer]))
            upper_layer = layer
            self.encoder_layers[str(idx)] = encoder_layer

        self.tpl_layers = nn.ModuleDict()
        tpl_params = cf['topology']
        for idx, layer in enumerate(self.tpl):
            in_channels = tpl_params['in_channels'][idx]
            out_channels = tpl_params['out_channels'][idx]
            self.tpl_layers[str(layer)] = getattr(utils, tpl_params['type'])(in_channels, out_channels)

        decoder_params = cf['decoder']
        self.decoder = Decoder(utils.Bottleneck, decoder_params['layers'])

        memory_params = cf['memory']
        self.memory_layers = nn.ModuleDict()
        for idx, layer in enumerate(self.memory):
            size = memory_params['size'][idx]
            dim = memory_params['dim'][idx]
            threshold = memory_params['threshold'][idx]
            memory_layer = getattr(utils, memory_params['type'])(size, dim, threshold)
            self.memory_layers[str(layer)] = memory_layer

    def forward(self, x):
        memory_outputs = {}

        for idx, encoder in self.encoder_layers.items():
            int_idx = int(idx)
            if int_idx in self.tpl:
                x = self.tpl_layers[idx](x)
            x = encoder(x)
            if int_idx in self.memory:
                memory_outputs[int_idx] = self.memory_layers[idx](x)
        for idx in self.decoder.layers:
            if idx in self.memory:
                x = self.decoder.layers[idx](x + memory_outputs[idx])
            else:
                x = self.decoder.layers[idx](x)
        return x

    def update_memory(self):
        for layer in self.memory_layers.values():
            layer.update()
