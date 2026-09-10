"""
xAILab Bamberg
University of Bamberg

@description:
EFDM (Exact Feature Distribution Matching) network architecture
Based on: https://github.com/YBZh/EFDM/tree/main/ArbitraryStyleTransfer
"""

import torch
import torch.nn as nn
import numpy as np
from skimage.exposure import match_histograms


def calc_mean_std(feat, eps=1e-5):
    """
    Calculate channel-wise mean and std for feature maps.
    
    Args:
        feat: Feature maps of shape (N, C, H, W)
        eps: Small value for numerical stability
        
    Returns:
        Tuple of (mean, std) each of shape (N, C, 1, 1)
    """
    size = feat.size()
    assert len(size) == 4, "Feature maps must be 4D (N, C, H, W)"
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


def adaptive_instance_normalization(content_feat, style_feat):
    """
    AdaIN: Adaptive Instance Normalization.
    
    Matches mean and variance between content and style features.
    
    Args:
        content_feat: Content feature tensor (N, C, H, W)
        style_feat: Style feature tensor (N, C, H, W)
        
    Returns:
        Normalized content features with style statistics (N, C, H, W)
    """
    assert content_feat.size()[:2] == style_feat.size()[:2]
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)

    normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized_feat * style_std.expand(size) + style_mean.expand(size)


def adaptive_mean_normalization(content_feat, style_feat):
    """
    AdaMean: Adaptive Mean Normalization.
    
    Matches only the mean between content and style features.
    
    Args:
        content_feat: Content feature tensor (N, C, H, W)
        style_feat: Style feature tensor (N, C, H, W)
        
    Returns:
        Mean-normalized content features (N, C, H, W)
    """
    assert content_feat.size()[:2] == style_feat.size()[:2]
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)

    normalized_feat = content_feat - content_mean.expand(size)
    return normalized_feat + style_mean.expand(size)


def adaptive_std_normalization(content_feat, style_feat):
    """
    AdaStd: Adaptive Std Normalization.
    
    Matches only the standard deviation between content and style features.
    
    Args:
        content_feat: Content feature tensor (N, C, H, W)
        style_feat: Style feature tensor (N, C, H, W)
        
    Returns:
        Std-normalized content features (N, C, H, W)
    """
    assert content_feat.size()[:2] == style_feat.size()[:2]
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)

    normalized_feat = content_feat / content_std.expand(size)
    return normalized_feat * style_std.expand(size)


def exact_feature_distribution_matching(content_feat, style_feat):
    """
    EFDM: Exact Feature Distribution Matching via Sort-Matching.
    
    Matches the exact empirical distribution of features by sorting and matching CDFs.
    This is the core EFDM algorithm that outperforms AdaIN by matching all moments.
    
    Reference:
        Zhang et al. "Exact Feature Distribution Matching for Arbitrary Style Transfer 
        and Domain Generalization." CVPR 2022.
    
    Args:
        content_feat: Content feature tensor (N, C, H, W)
        style_feat: Style feature tensor (N, C, H, W)
        
    Returns:
        Feature-matched content tensor (N, C, H, W)
    """
    assert content_feat.size() == style_feat.size()
    B, C, W, H = content_feat.size(0), content_feat.size(1), content_feat.size(2), content_feat.size(3)
    
    # Sort content and style features to get their CDFs
    value_content, index_content = torch.sort(content_feat.view(B, C, -1))
    value_style, _ = torch.sort(style_feat.view(B, C, -1))
    
    # Get inverse index to restore original positions
    inverse_index = index_content.argsort(-1)
    
    # Match distributions: replace content values with style values at same quantile
    # Using detach() to avoid gradient flow through matched values
    new_content = content_feat.view(B, C, -1) + (
        value_style.gather(-1, inverse_index) - content_feat.view(B, C, -1).detach()
    )
    
    return new_content.view(B, C, W, H)


def histogram_matching(content_feat, style_feat):
    """
    HM: Histogram Matching using scikit-image.
    
    Applies exact histogram matching using scikit-image implementation.
    Slower than EFDM but provides baseline comparison.
    
    Args:
        content_feat: Content feature tensor (N, C, H, W)
        style_feat: Style feature tensor (N, C, H, W)
        
    Returns:
        Histogram-matched content tensor (N, C, H, W)
    """
    assert content_feat.size() == style_feat.size()
    B, C, W, H = content_feat.size(0), content_feat.size(1), content_feat.size(2), content_feat.size(3)
    
    x_view = content_feat.view(-1, W, H)
    image1_temp = match_histograms(
        np.array(x_view.detach().clone().cpu().float().transpose(0, 2)),
        np.array(style_feat.view(-1, W, H).detach().clone().cpu().float().transpose(0, 2)),
        channel_axis=2
    )
    image1_temp = torch.from_numpy(image1_temp).float().to(content_feat.device).transpose(0, 2).view(B, C, W, H)
    
    return content_feat + (image1_temp - content_feat).detach()


# Decoder network - mirrors VGG encoder in reverse
decoder = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 256, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 128, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 64, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)

# VGG-19 encoder (first layers up to relu4_1)
vgg = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, (3, 3)),
    nn.ReLU(),  # relu1-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),  # relu1-2
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 128, (3, 3)),
    nn.ReLU(),  # relu2-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),  # relu2-2
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 256, (3, 3)),
    nn.ReLU(),  # relu3-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),  # relu3-2
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),  # relu3-3
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),  # relu3-4
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 512, (3, 3)),
    nn.ReLU(),  # relu4-1, this is the last layer used
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu4-2
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu4-3
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu4-4
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu5-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu5-2
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu5-3
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU()  # relu5-4
)


class EFDMNet(nn.Module):
    """
    Complete EFDM network for style transfer.
    
    Combines VGG encoder, EFDM/AdaIN transformation, and decoder.
    Supports multiple style transfer methods: efdm, adain, adamean, adastd, hm.
    
    Architecture:
        - VGG encoder (pretrained on ImageNet)
        - 4 encoder stages: relu1_1, relu2_1, relu3_1, relu4_1
        - EFDM or other matching method
        - Symmetric decoder (trainable)
    
    Args:
        encoder: VGG encoder network
        decoder: Decoder network
        style: Style transfer method ('efdm', 'adain', 'adamean', 'adastd', 'hm')
    """
    
    def __init__(self, encoder, decoder, style='efdm'):
        super(EFDMNet, self).__init__()
        enc_layers = list(encoder.children())
        
        # Split encoder into 4 stages for multi-level style loss
        self.enc_1 = nn.Sequential(*enc_layers[:4])   # input -> relu1_1
        self.enc_2 = nn.Sequential(*enc_layers[4:11])  # relu1_1 -> relu2_1
        self.enc_3 = nn.Sequential(*enc_layers[11:18]) # relu2_1 -> relu3_1
        self.enc_4 = nn.Sequential(*enc_layers[18:31]) # relu3_1 -> relu4_1
        
        self.decoder = decoder
        self.mse_loss = nn.MSELoss()
        self.style = style
        
        # Fix encoder weights (pretrained VGG)
        for name in ['enc_1', 'enc_2', 'enc_3', 'enc_4']:
            for param in getattr(self, name).parameters():
                param.requires_grad = False
    
    def encode_with_intermediate(self, input):
        """
        Encode input and return intermediate features.
        
        Returns:
            List of [relu1_1, relu2_1, relu3_1, relu4_1] features
        """
        results = [input]
        for i in range(4):
            func = getattr(self, 'enc_{:d}'.format(i + 1))
            results.append(func(results[-1]))
        return results[1:]
    
    def encode(self, input):
        """
        Encode input to relu4_1 features only.
        
        Returns:
            relu4_1 features
        """
        for i in range(4):
            input = getattr(self, 'enc_{:d}'.format(i + 1))(input)
        return input
    
    def calc_content_loss(self, input, target):
        """
        Calculate content loss (MSE between features).
        
        Args:
            input: Generated features
            target: Target content features
            
        Returns:
            Content loss scalar
        """
        assert input.size() == target.size()
        assert target.requires_grad is False
        return self.mse_loss(input, target)
    
    def calc_style_loss(self, input, target):
        """
        Calculate style loss based on selected method.
        
        For EFDM: MSE between sorted features (CDF matching)
        For AdaIN: MSE between mean and std
        For others: Respective matching criteria
        
        Args:
            input: Generated features
            target: Target style features
            
        Returns:
            Style loss scalar
        """
        assert input.size() == target.size()
        assert target.requires_grad is False
        
        input_mean, input_std = calc_mean_std(input)
        target_mean, target_std = calc_mean_std(target)
        
        if self.style == 'adain':
            return self.mse_loss(input_mean, target_mean) + \
                   self.mse_loss(input_std, target_std)
        
        elif self.style == 'adamean':
            return self.mse_loss(input_mean, target_mean)
        
        elif self.style == 'adastd':
            return self.mse_loss(input_std, target_std)
        
        elif self.style == 'efdm':
            # EFDM loss: match sorted feature distributions
            B, C, W, H = input.size(0), input.size(1), input.size(2), input.size(3)
            value_content, index_content = torch.sort(input.view(B, C, -1))
            value_style, index_style = torch.sort(target.view(B, C, -1))
            inverse_index = index_content.argsort(-1)
            return self.mse_loss(input.view(B, C, -1), value_style.gather(-1, inverse_index))
        
        elif self.style == 'hm':
            # Histogram matching loss
            B, C, W, H = input.size(0), input.size(1), input.size(2), input.size(3)
            x_view = input.view(-1, W, H)
            image1_temp = match_histograms(
                np.array(x_view.detach().clone().cpu().float().transpose(0, 2)),
                np.array(target.view(-1, W, H).detach().clone().cpu().float().transpose(0, 2)),
                channel_axis=2
            )
            image1_temp = torch.from_numpy(image1_temp).float().to(input.device).transpose(0, 2).view(B, C, W, H)
            return self.mse_loss(input.reshape(B, C, -1), image1_temp.reshape(B, C, -1))
        
        else:
            raise NotImplementedError(f"Style method '{self.style}' not implemented")
    
    def forward(self, content, style, alpha=1.0):
        """
        Forward pass for training.
        
        Encodes content and style, applies transformation, decodes, and computes losses.
        
        Args:
            content: Content images (B, 3, H, W)
            style: Style images (B, 3, H, W)
            alpha: Style strength (default: 1.0)
            
        Returns:
            Tuple of (content_loss, style_loss)
        """
        assert 0 <= alpha <= 1
        
        # Encode style at multiple levels
        style_feats = self.encode_with_intermediate(style)
        
        # Encode content to deepest level
        content_feat = self.encode(content)
        
        # Apply style transformation based on method
        if self.style == 'adain':
            t = adaptive_instance_normalization(content_feat, style_feats[-1])
        elif self.style == 'adamean':
            t = adaptive_mean_normalization(content_feat, style_feats[-1])
        elif self.style == 'adastd':
            t = adaptive_std_normalization(content_feat, style_feats[-1])
        elif self.style == 'efdm':
            t = exact_feature_distribution_matching(content_feat, style_feats[-1])
        elif self.style == 'hm':
            t = histogram_matching(content_feat, style_feats[-1])
        else:
            raise NotImplementedError(f"Style method '{self.style}' not implemented")
        
        # Blend transformed features with content
        t = alpha * t + (1 - alpha) * content_feat
        
        # Decode to image
        g_t = self.decoder(t)
        
        # Compute losses at multiple levels
        g_t_feats = self.encode_with_intermediate(g_t)
        
        # Content loss: final layer should match content
        loss_c = self.calc_content_loss(g_t_feats[-1], content_feat)
        
        # Style loss: all layers should match style statistics
        loss_s = self.calc_style_loss(g_t_feats[0], style_feats[0])
        for i in range(1, 4):
            loss_s += self.calc_style_loss(g_t_feats[i], style_feats[i])
        
        return loss_c, loss_s
