"""
xAILab Bamberg
University of Bamberg

@description:
MAST (Multi-Adaptation Network) network architecture
Based on: https://github.com/diyiiyiii/Arbitrary-Style-Transfer-via-Multi-Adaptation-Network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    assert len(size) == 4
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


def normal(feat, eps=1e-5):
    """
    Normalize features to zero mean and unit variance.
    
    Args:
        feat: Feature maps of shape (N, C, H, W)
        eps: Small value for numerical stability
        
    Returns:
        Normalized features
    """
    feat_mean, feat_std = calc_mean_std(feat, eps)
    normalized = (feat - feat_mean) / feat_std
    return normalized


# Decoder network - mirrors VGG encoder structure in reverse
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

# VGG-19 encoder (first few layers up to relu5_1)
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
    nn.ReLU(),  # relu4-1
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


class CA(nn.Module):
    """
    Cross-Attention (CA) module.
    Performs attention between content and style features.
    """
    
    def __init__(self, in_dim):
        super(CA, self).__init__()
        self.f = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.g = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.h = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.softmax = nn.Softmax(dim=-1)
        self.out_conv = nn.Conv2d(in_dim, in_dim, (1, 1))
    
    def forward(self, content_feat, style_feat):
        """
        Args:
            content_feat: Content features (B, C, H, W)
            style_feat: Style features (B, C, H, W)
            
        Returns:
            Attention-modulated features (B, C, H, W)
        """
        B, C, H, W = content_feat.size()
        
        # Normalized content features: (B, H*W, C)
        F_Fc_norm = self.f(normal(content_feat)).view(B, -1, H*W).permute(0, 2, 1)
        
        # Normalized style features: (B, C, H*W)
        G_Fs_norm = self.g(normal(style_feat)).view(B, -1, H*W)
        
        # Compute attention: (B, H*W, H*W)
        energy = torch.bmm(F_Fc_norm, G_Fs_norm)
        attention = self.softmax(energy)
        
        # Apply attention to style features
        H_Fs = self.h(style_feat).view(B, -1, H*W)
        out = torch.bmm(H_Fs, attention.permute(0, 2, 1))
        out = out.view(B, C, H, W)
        out = self.out_conv(out)
        
        # Residual connection
        out += content_feat
        
        return out


class Style_SA(nn.Module):
    """
    Style Self-Attention (Style_SA) module.
    Channel-wise self-attention for style features.
    """
    
    def __init__(self, in_dim):
        super(Style_SA, self).__init__()
        self.f = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.g = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.h = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.softmax = nn.Softmax(dim=-1)
        self.out_conv = nn.Conv2d(in_dim, in_dim, (1, 1))
    
    def forward(self, style_feat):
        """
        Args:
            style_feat: Style features (B, C, H, W)
            
        Returns:
            Self-attention modulated style features (B, C, H, W)
        """
        B, C, H, W = style_feat.size()
        
        # Channel-wise attention: (B, C, H*W)
        F_Fc_norm = self.f(style_feat).view(B, -1, H*W)
        
        # (B, H*W, C)
        G_Fs_norm = self.g(style_feat).view(B, -1, H*W).permute(0, 2, 1)
        
        # Compute attention: (B, C, C)
        energy = torch.bmm(F_Fc_norm, G_Fs_norm)
        attention = self.softmax(energy)
        
        # Apply attention
        H_Fs = self.h(normal(style_feat)).view(B, -1, H*W)
        out = torch.bmm(attention.permute(0, 2, 1), H_Fs)
        out = out.view(B, C, H, W)
        out = self.out_conv(out)
        
        # Residual connection
        out += style_feat
        
        return out


class Content_SA(nn.Module):
    """
    Content Self-Attention (Content_SA) module.
    Position-wise self-attention for content features.
    """
    
    def __init__(self, in_dim):
        super(Content_SA, self).__init__()
        self.f = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.g = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.h = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.softmax = nn.Softmax(dim=-1)
        self.out_conv = nn.Conv2d(in_dim, in_dim, (1, 1))
    
    def forward(self, content_feat):
        """
        Args:
            content_feat: Content features (B, C, H, W)
            
        Returns:
            Self-attention modulated content features (B, C, H, W)
        """
        B, C, H, W = content_feat.size()
        
        # Normalized content features: (B, H*W, C)
        F_Fc_norm = self.f(normal(content_feat)).view(B, -1, H*W).permute(0, 2, 1)
        
        # Normalized content features: (B, C, H*W)
        G_Fs_norm = self.g(normal(content_feat)).view(B, -1, H*W)
        
        # Compute attention: (B, H*W, H*W)
        energy = torch.bmm(F_Fc_norm, G_Fs_norm)
        attention = self.softmax(energy)
        
        # Apply attention
        H_Fs = self.h(content_feat).view(B, -1, H*W)
        out = torch.bmm(H_Fs, attention.permute(0, 2, 1))
        out = out.view(B, C, H, W)
        out = self.out_conv(out)
        
        # Residual connection
        out += content_feat
        
        return out


class Multi_Adaptation_Module(nn.Module):
    """
    Multi-Adaptation Module combining three attention mechanisms:
    1. Content_SA: Position-wise content self-attention
    2. Style_SA: Channel-wise style self-attention
    3. CA: Cross-attention between content and style
    """
    
    def __init__(self, in_dim):
        super(Multi_Adaptation_Module, self).__init__()
        self.CA = CA(in_dim)
        self.CSA = Content_SA(in_dim)
        self.SSA = Style_SA(in_dim)
    
    def forward(self, content_feats, style_feats):
        """
        Args:
            content_feats: List of content feature maps at different scales
            style_feats: List of style feature maps at different scales
            
        Returns:
            Adapted features (B, C, H, W)
        """
        # Use relu4_1 features (index -2)
        content_feat = self.CSA(content_feats[-2])
        style_feat = self.SSA(style_feats[-2])
        Fcsc = self.CA(content_feat, style_feat)
        
        return Fcsc


class MASTNet(nn.Module):
    """
    Complete MAST (Multi-Adaptation Network) combining encoder, 
    multi-adaptation module, and decoder.
    """
    
    def __init__(self, encoder, decoder):
        super(MASTNet, self).__init__()
        enc_layers = list(encoder.children())
        
        # Split encoder into 5 parts (relu1_1, relu2_1, relu3_1, relu4_1, relu5_1)
        self.enc_1 = nn.Sequential(*enc_layers[:4])    # input -> relu1_1
        self.enc_2 = nn.Sequential(*enc_layers[4:11])  # relu1_1 -> relu2_1
        self.enc_3 = nn.Sequential(*enc_layers[11:18]) # relu2_1 -> relu3_1
        self.enc_4 = nn.Sequential(*enc_layers[18:31]) # relu3_1 -> relu4_1
        self.enc_5 = nn.Sequential(*enc_layers[31:44]) # relu4_1 -> relu5_1
        
        # Multi-adaptation module (operates on 512-dim relu4_1 features)
        self.ma_module = Multi_Adaptation_Module(512)
        self.decoder = decoder
        self.mse_loss = nn.MSELoss()
        
        # Freeze encoder
        for name in ['enc_1', 'enc_2', 'enc_3', 'enc_4', 'enc_5']:
            for param in getattr(self, name).parameters():
                param.requires_grad = False
    
    def encode_with_intermediate(self, input):
        """
        Extract features at multiple scales (relu1_1 through relu5_1).
        
        Args:
            input: Input image (B, 3, H, W)
            
        Returns:
            List of feature maps [relu1_1, relu2_1, relu3_1, relu4_1, relu5_1]
        """
        results = [input]
        for i in range(5):
            func = getattr(self, 'enc_{:d}'.format(i + 1))
            results.append(func(results[-1]))
        return results[1:]
    
    def forward(self, content, style, alpha=1.0):
        """
        Forward pass for inference.
        
        Args:
            content: Content image (B, 3, H, W)
            style: Style image (B, 3, H, W)
            alpha: Style strength (0=content only, 1=full stylization)
            
        Returns:
            Stylized image (B, 3, H, W)
        """
        assert 0.0 <= alpha <= 1.0
        
        # Extract multi-scale features
        style_feats = self.encode_with_intermediate(style)
        content_feats = self.encode_with_intermediate(content)
        
        # Apply multi-adaptation
        feat = self.ma_module(content_feats, style_feats)
        
        # Blend with content features for style control
        if alpha < 1.0:
            Fccc = self.ma_module(content_feats, content_feats)
            feat = feat * alpha + Fccc * (1 - alpha)
        
        # Decode
        return self.decoder(feat)
    
    def compute_loss(self, content, content1, style, style1):
        """
        Compute training losses including content, style, discrimination, and identity losses.
        
        Args:
            content: Primary content images (B, 3, H, W)
            content1: Secondary content images for discrimination (B, 3, H, W)
            style: Primary style images (B, 3, H, W)
            style1: Secondary style images for discrimination (B, 3, H, W)
            
        Returns:
            Dictionary of losses
        """
        # Extract multi-scale features
        style_feats = self.encode_with_intermediate(style)
        content_feats = self.encode_with_intermediate(content)
        style_feats1 = self.encode_with_intermediate(style1)
        content_feats1 = self.encode_with_intermediate(content1)
        
        # Generate stylized images
        Ics = self.decoder(self.ma_module(content_feats, style_feats))
        Ics_feats = self.encode_with_intermediate(Ics)
        
        # For discrimination losses
        Ics1 = self.decoder(self.ma_module(content_feats, style_feats1))
        Ics1_feats = self.encode_with_intermediate(Ics1)
        
        Ic1s = self.decoder(self.ma_module(content_feats1, style_feats))
        Ic1s_feats = self.encode_with_intermediate(Ic1s)
        
        # Identity losses
        Icc = self.decoder(self.ma_module(content_feats, content_feats))
        Iss = self.decoder(self.ma_module(style_feats, style_feats))
        Icc_feats = self.encode_with_intermediate(Icc)
        Iss_feats = self.encode_with_intermediate(Iss)
        
        # Content loss (relu4_1 and relu5_1)
        loss_c = calc_content_loss(normal(Ics_feats[-1]), normal(content_feats[-1]), self.mse_loss) + \
                 calc_content_loss(normal(Ics_feats[-2]), normal(content_feats[-2]), self.mse_loss)
        
        # Style loss (all layers)
        loss_s = calc_style_loss(Ics_feats[0], style_feats[0], self.mse_loss)
        for j in range(1, 5):
            loss_s += calc_style_loss(Ics_feats[j], style_feats[j], self.mse_loss)
        
        # Discrimination losses (with shuffle)
        dis_loss_c = calc_content_loss(normal(shuffle(Ic1s_feats[-1])), normal(shuffle(Ic1s_feats[-1])), self.mse_loss) + \
                     calc_content_loss(normal(shuffle(Ic1s_feats[-2])), normal(shuffle(Ic1s_feats[-2])), self.mse_loss)
        
        dis_loss_s = calc_style_loss(shuffle(Ics1_feats[0]), shuffle(Ics1_feats[0]), self.mse_loss)
        for j in range(1, 5):
            dis_loss_s += calc_style_loss(shuffle(Ics1_feats[j]), shuffle(Ics1_feats[j]), self.mse_loss)
        
        # Identity losses
        l_identity1 = calc_content_loss(Icc, content, self.mse_loss) + \
                      calc_content_loss(Iss, style, self.mse_loss)
        
        l_identity2 = calc_content_loss(Icc_feats[0], content_feats[0], self.mse_loss) + \
                      calc_content_loss(Iss_feats[0], style_feats[0], self.mse_loss)
        for j in range(1, 5):
            l_identity2 += calc_content_loss(Icc_feats[j], content_feats[j], self.mse_loss) + \
                           calc_content_loss(Iss_feats[j], style_feats[j], self.mse_loss)
        
        return {
            'content': loss_c,
            'style': loss_s,
            'dis_content': dis_loss_c,
            'dis_style': dis_loss_s,
            'identity1': l_identity1,
            'identity2': l_identity2
        }


def calc_content_loss(input, target, mse_loss):
    """Calculate content loss using MSE."""
    assert input.size() == target.size()
    return mse_loss(input, target)


def calc_style_loss(input, target, mse_loss):
    """Calculate style loss using mean and std matching."""
    assert input.size() == target.size()
    input_mean, input_std = calc_mean_std(input)
    target_mean, target_std = calc_mean_std(target)
    return mse_loss(input_mean, target_mean) + mse_loss(input_std, target_std)


def shuffle(feat):
    """Shuffle features along batch dimension."""
    B, C, W, H = feat.size()
    indices = torch.randperm(B)
    return feat[indices]
