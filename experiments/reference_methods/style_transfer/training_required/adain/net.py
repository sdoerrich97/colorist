"""
xAILab Bamberg
University of Bamberg

@description:
AdaIN (Adaptive Instance Normalization) network architecture
Based on the official PyTorch implementation
"""

import torch
import torch.nn as nn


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
    Adaptive Instance Normalization (AdaIN).
    Aligns the mean and variance of content features to match style features.
    
    Args:
        content_feat: Content feature maps (N, C, H, W)
        style_feat: Style feature maps (N, C, H, W)
        
    Returns:
        Normalized feature maps (N, C, H, W)
    """
    assert content_feat.size()[:2] == style_feat.size()[:2], \
        "Content and style features must have same batch size and channels"
    
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)

    # Normalize content features
    normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    
    # Apply style statistics
    return normalized_feat * style_std.expand(size) + style_mean.expand(size)


# Decoder network - mirrors encoder structure in reverse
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

# VGG-19 encoder (first few layers up to relu4_1)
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


class AdaINNet(nn.Module):
    """
    Complete AdaIN network for training and inference.
    Consists of:
    - VGG encoder (fixed, pre-trained)
    - AdaIN layer
    - Decoder (trainable)
    """
    
    def __init__(self, encoder, decoder):
        super(AdaINNet, self).__init__()
        
        # Split encoder into intermediate layers
        enc_layers = list(encoder.children())
        self.enc_1 = nn.Sequential(*enc_layers[:4])   # input -> relu1_1
        self.enc_2 = nn.Sequential(*enc_layers[4:11])  # relu1_1 -> relu2_1
        self.enc_3 = nn.Sequential(*enc_layers[11:18]) # relu2_1 -> relu3_1
        self.enc_4 = nn.Sequential(*enc_layers[18:31]) # relu3_1 -> relu4_1
        
        self.decoder = decoder
        self.mse_loss = nn.MSELoss()

        # Freeze encoder parameters
        for name in ['enc_1', 'enc_2', 'enc_3', 'enc_4']:
            for param in getattr(self, name).parameters():
                param.requires_grad = False

    def encode_with_intermediate(self, input):
        """Extract features from all intermediate layers (relu1_1 to relu4_1)."""
        results = [input]
        for i in range(4):
            func = getattr(self, 'enc_{:d}'.format(i + 1))
            results.append(func(results[-1]))
        return results[1:]

    def encode(self, input):
        """Extract features from final encoder layer (relu4_1)."""
        for i in range(4):
            input = getattr(self, 'enc_{:d}'.format(i + 1))(input)
        return input

    def calc_content_loss(self, input, target):
        """Calculate content loss (MSE between feature maps)."""
        assert input.size() == target.size()
        assert target.requires_grad is False
        return self.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        """Calculate style loss (MSE of mean and std statistics)."""
        assert input.size() == target.size()
        assert target.requires_grad is False
        input_mean, input_std = calc_mean_std(input)
        target_mean, target_std = calc_mean_std(target)
        return self.mse_loss(input_mean, target_mean) + \
               self.mse_loss(input_std, target_std)

    def forward(self, content, style, alpha=1.0):
        """
        Forward pass for training.
        
        Args:
            content: Content images (N, 3, H, W)
            style: Style images (N, 3, H, W)
            alpha: Style strength (0=content only, 1=full stylization)
            
        Returns:
            Tuple of (content_loss, style_loss)
        """
        assert 0 <= alpha <= 1, "Alpha must be in [0, 1]"
        
        # Encode style at all levels for multi-level style loss
        style_feats = self.encode_with_intermediate(style)
        
        # Encode content to relu4_1
        content_feat = self.encode(content)
        
        # Apply AdaIN
        t = adaptive_instance_normalization(content_feat, style_feats[-1])
        t = alpha * t + (1 - alpha) * content_feat

        # Decode
        g_t = self.decoder(t)
        
        # Encode generated image for loss computation
        g_t_feats = self.encode_with_intermediate(g_t)

        # Content loss (at relu4_1 level)
        loss_c = self.calc_content_loss(g_t_feats[-1], t)
        
        # Style loss (at all levels: relu1_1, relu2_1, relu3_1, relu4_1)
        loss_s = self.calc_style_loss(g_t_feats[0], style_feats[0])
        for i in range(1, 4):
            loss_s += self.calc_style_loss(g_t_feats[i], style_feats[i])
            
        return loss_c, loss_s
