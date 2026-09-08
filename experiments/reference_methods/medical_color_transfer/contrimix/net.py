"""
ContriMix: Scalable stain color augmentation for domain generalization without domain labels in digital pathology
Network Architecture

Adapted from: https://gitlab.com/huutan86/intraminibatch_permutation_drit
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from typing import Tuple

class TransmittanceToAbsorbance(nn.Module):
    """Converts transmittance (RGB) to absorbance (OD) using Beer-Lambert law.
    
    Official implementation uses log10 and clips absorbance to [-0.2, 6.0].
    """
    # Constants from official implementation
    _MIN_ABSORBANCE_VALUE = -0.2
    _MAX_ABSORBANCE_VALUE = 6.0
    
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Beer-Lambert law: OD = -log10(I)
        # Using log10 as per official implementation
        absorbance = -torch.log10(x)
        return torch.clamp(absorbance, self._MIN_ABSORBANCE_VALUE, self._MAX_ABSORBANCE_VALUE)

class AbsorbanceToTransmittance(nn.Module):
    """Converts absorbance (OD) to transmittance (RGB).
    
    Official implementation uses 10^(-absorbance) and clips absorbance before conversion.
    """
    # Constants from official implementation
    _MIN_ABSORBANCE_VALUE = -0.2
    _MAX_ABSORBANCE_VALUE = 6.0
    
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Clip absorbance before conversion (as per official implementation)
        x = torch.clamp(x, self._MIN_ABSORBANCE_VALUE, self._MAX_ABSORBANCE_VALUE)
        # I = 10^(-OD) - inverse of log10
        return torch.pow(10.0, -x)

class Initializer:
    """Weight initializer matching official ContriMix implementation.
    
    Official uses NORMAL initialization with gain=0.02 for Conv2d/Linear,
    and constant initialization (weight=1, bias=0) for BatchNorm2d.
    """
    def __init__(self, init_type='normal', gain=0.02):
        self.init_type = init_type
        self.gain = gain

    def __call__(self, model):
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if self.init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, self.gain)
                elif self.init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                # Official: constant initialization for BatchNorm
                nn.init.constant_(m.weight.data, 1.0)
                nn.init.constant_(m.bias.data, 0.0)
        return model

# -----------------------------------------------------------------------------
# Core Blocks (_contrimix_core.py)
# -----------------------------------------------------------------------------

class LeakyReLUConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, enable_spectral_normalization: bool = False, enable_instance_norm: bool = False) -> None:
        super().__init__()
        conv2d_layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, padding_mode="reflect", bias=True)
        if enable_spectral_normalization:
            conv2d_layer = spectral_norm(conv2d_layer)
        layers = [conv2d_layer]
        if enable_instance_norm:
            layers.append(nn.InstanceNorm2d(out_channels, affine=False))
        layers.append(nn.LeakyReLU(inplace=True))
        self._model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._model(x)

class ReLUInstNorm2dConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int) -> None:
        super().__init__()
        self._model = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, padding_mode="reflect", bias=True),
            nn.InstanceNorm2d(num_features=out_channels, affine=False),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._model(x)

class ResInstNorm2dConv2d(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self._model = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, padding_mode="reflect", bias=True),
            nn.InstanceNorm2d(in_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, padding_mode="reflect", bias=True),
            nn.InstanceNorm2d(in_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._model(x)

class Downsampling2xkWithSkipConnection(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self._forward_block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, padding_mode="reflect", bias=True),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, padding_mode="reflect", bias=True),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self._skip_block = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_block(x) + self._skip_block(x)

# -----------------------------------------------------------------------------
# Encoders & Generator (_encoder_decoder.py)
# -----------------------------------------------------------------------------

class AttributeEncoder(nn.Module):
    """Estimates the stain matrix."""
    def __init__(self, in_channels: int, num_stain_vectors: int, k: int = 4) -> None:
        super().__init__()
        self.needs_y_input: bool = False
        self._num_stain_vectors = num_stain_vectors
        self._three_times_k_sqr = 3 * k**2
        out_channels = self._num_stain_vectors * self._three_times_k_sqr

        model = nn.Sequential(
                nn.Conv2d(in_channels=in_channels, out_channels=16, kernel_size=4, stride=2, padding=1, padding_mode="reflect", bias=True),
                Downsampling2xkWithSkipConnection(in_channels=16, out_channels=32),
                Downsampling2xkWithSkipConnection(in_channels=32, out_channels=64),
                Downsampling2xkWithSkipConnection(in_channels=64, out_channels=128),
                Downsampling2xkWithSkipConnection(in_channels=128, out_channels=256),
                Downsampling2xkWithSkipConnection(in_channels=256, out_channels=512),
                nn.AdaptiveAvgPool2d(output_size=(1, 1)),
                nn.Conv2d(in_channels=512, out_channels=out_channels, kernel_size=1, stride=1, padding=0, bias=True),
                nn.LayerNorm([out_channels, 1, 1], eps=1e-5),
                nn.LeakyReLU(inplace=False),
            )
        self._model = Initializer(init_type='normal')(model)

    def forward(self, ims: torch.Tensor) -> torch.Tensor:
        x1 = self._model(ims)
        x2 = x1.view(x1.size(0), self._three_times_k_sqr, self._num_stain_vectors)
        return x2


class ContentEncoder(nn.Module):
    """Defines the architecture for the content encoder."""
    def __init__(self, in_channels: int, num_stain_vectors: int = 32, k: int = 4, output_logits: bool = False) -> None:
        super().__init__()
        self.needs_y_input: bool = False
        
        if k == 4:
            models = [
                LeakyReLUConv2d(in_channels=in_channels, out_channels=16, kernel_size=7, stride=1, padding=3),
                ReLUInstNorm2dConv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
                ReLUInstNorm2dConv2d(in_channels=32, out_channels=num_stain_vectors, kernel_size=3, stride=2, padding=1),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
            ]
        elif k == 2:
            models = [
                LeakyReLUConv2d(in_channels=in_channels, out_channels=16, kernel_size=7, stride=1, padding=3),
                ReLUInstNorm2dConv2d(in_channels=16, out_channels=num_stain_vectors, kernel_size=3, stride=2, padding=1),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
            ]
        else:
            models = [
                LeakyReLUConv2d(in_channels=in_channels, out_channels=8, kernel_size=3, stride=1, padding=1),
                ReLUInstNorm2dConv2d(in_channels=8, out_channels=num_stain_vectors, kernel_size=3, stride=1, padding=1),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
                ResInstNorm2dConv2d(in_channels=num_stain_vectors),
            ]

        if not output_logits:
            models.append(nn.LeakyReLU(inplace=True))

        self._model = Initializer(init_type='normal')(nn.Sequential(*models))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._model(x)


class AbsorbanceImGenerator(nn.Module):
    """Computes the product between the content and the attribute."""
    def __init__(self, k: int=4, input_zc_logits: bool = False) -> None:
        super().__init__()
        self._input_zc_logits: bool = input_zc_logits
        self.needs_y_input: bool = True
        self._shuffle_layer = torch.nn.PixelShuffle(upscale_factor=k)
        if k == 4:
            self._conv = LeakyReLUConv2d(in_channels=3, out_channels=3, kernel_size=7, stride=1, padding=3)
        elif k == 2:
            self._conv = LeakyReLUConv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        else:
            self._conv = None
        
        # Initialize conv if exists
        if self._conv:
             Initializer(init_type='normal')(self._conv)

    def forward(self, z_c: torch.Tensor, z_a: torch.Tensor, sum_all_channels: bool = True) -> torch.Tensor:
        if self._input_zc_logits:
            z_c = nn.functional.softmax(z_c, dim=1)

        # z_c: [B, num_stain, H, W]
        # z_a: [B, 3*k*k, num_stain]
        
        if z_c.size(1) != z_a.size(2):
           # Typically z_c: [B, 16, H, W], z_a: [B, 48, 16] if k=4
           # Ensure dims match
           if z_c.size(1) != z_a.size(2):
               raise ValueError(f"Size mismatch z_c ({z_c.size()}) and z_a ({z_a.size()})")

        num_rows, num_cols = z_c.size(2), z_c.size(3)
        z_c_flat = z_c.view(z_c.size(0), z_c.size(1), -1) # [B, num_stain, H*W]
        
        if sum_all_channels:
            # x = Z_a * Z_c
            # [B, 3*k*k, num_stain] x [B, num_stain, H*W] -> [B, 3*k*k, H*W]
            x = torch.bmm(z_a, z_c_flat)
            x = x.view(x.size(0), x.size(1), num_rows, num_cols)
            # x: [B, 3*k^2, H, W]
            
            # Pixel shuffle (upscale by k)
            # [B, 3*k^2, H, W] -> [B, 3, H*k, W*k]
            out = self._shuffle_layer(x)
            
            if self._conv is not None:
                return self._conv(out)
            else:
                return out
        else:
             # Not typically used for general style transfer
             pass
             
class ContriMixModel(nn.Module):
    """
    Wrapper for ContriMix components.
    """
    def __init__(self, num_attr_vectors=16, downsampling_factor=4):
        super().__init__()
        self.cont_enc = ContentEncoder(in_channels=3, num_stain_vectors=num_attr_vectors, k=downsampling_factor)
        self.attr_enc = AttributeEncoder(in_channels=3, num_stain_vectors=num_attr_vectors, k=downsampling_factor)
        self.im_gen = AbsorbanceImGenerator(k=downsampling_factor)
        
        self.trans_to_abs = TransmittanceToAbsorbance()
        self.abs_to_trans = AbsorbanceToTransmittance()

    def forward(self, content, style=None):
        # Used for inference style transfer
        # 1. To Absorbance
        content_abs = self.trans_to_abs(content)
        style_abs = self.trans_to_abs(style) if style is not None else content_abs.clone()
        
        # 2. Encode
        z_c = self.cont_enc(content_abs)
        z_a = self.attr_enc(style_abs)
        
        # 3. Generate (Mix)
        out_abs = self.im_gen(z_c, z_a)
        
        # 4. To Transmittance
        out = self.abs_to_trans(out_abs)
        return out
