"""
xAILab Bamberg
University of Bamberg

@description:
SANET (Style-Attentional Network) network architecture
Based on: https://github.com/GlebSBrykin/SANET

Paper: "Arbitrary Style Transfer with Style-Attentional Networks"
Authors: Dae Young Park, Kwang Hee Lee
Conference: CVPR 2019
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


def mean_variance_norm(feat):
    """
    Normalize features to zero mean and unit variance.
    
    Args:
        feat: Feature maps of shape (N, C, H, W)
        
    Returns:
        Normalized feature maps of same shape
    """
    size = feat.size()
    mean, std = calc_mean_std(feat)
    normalized_feat = (feat - mean.expand(size)) / std.expand(size)
    return normalized_feat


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

# VGG-19 encoder (up to relu5_1)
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


class SANet(nn.Module):
    """
    Style-Attentional Network module.
    
    Computes attention-weighted style features for arbitrary style transfer.
    Uses three 1x1 convolutions (f, g, h) to compute query, key, and value,
    followed by attention mechanism.
    """
    
    def __init__(self, in_planes):
        super(SANet, self).__init__()
        self.f = nn.Conv2d(in_planes, in_planes, (1, 1))
        self.g = nn.Conv2d(in_planes, in_planes, (1, 1))
        self.h = nn.Conv2d(in_planes, in_planes, (1, 1))
        self.sm = nn.Softmax(dim=-1)
        self.out_conv = nn.Conv2d(in_planes, in_planes, (1, 1))
    
    def forward(self, content, style):
        """
        Apply style attention to content features.
        
        Args:
            content: Content features (B, C, H, W)
            style: Style features (B, C, H, W)
            
        Returns:
            Stylized features with attention-weighted style (B, C, H, W)
        """
        # Normalize features
        F = self.f(mean_variance_norm(content))
        G = self.g(mean_variance_norm(style))
        H = self.h(style)
        
        # Reshape for attention computation
        b, c, h, w = F.size()
        F = F.view(b, -1, w * h).permute(0, 2, 1)  # (B, H*W, C)
        
        b, c, h, w = G.size()
        G = G.view(b, -1, w * h)  # (B, C, H*W)
        
        # Compute attention map
        S = torch.bmm(F, G)  # (B, H*W, H*W)
        S = self.sm(S)
        
        # Apply attention to style features
        b, c, h, w = H.size()
        H = H.view(b, -1, w * h)  # (B, C, H*W)
        O = torch.bmm(H, S.permute(0, 2, 1))  # (B, C, H*W)
        
        # Reshape back to spatial dimensions
        b, c, h, w = content.size()
        O = O.view(b, c, h, w)
        O = self.out_conv(O)
        
        # Residual connection
        O += content
        return O


class Transform(nn.Module):
    """
    Transformation module combining two SANet modules at different scales.
    
    Operates at relu4_1 and relu5_1 feature levels, merging results
    with upsampling and a merge convolution.
    """
    
    def __init__(self, in_planes):
        super(Transform, self).__init__()
        self.sanet4_1 = SANet(in_planes=in_planes)
        self.sanet5_1 = SANet(in_planes=in_planes)
        self.upsample5_1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.merge_conv_pad = nn.ReflectionPad2d((1, 1, 1, 1))
        self.merge_conv = nn.Conv2d(in_planes, in_planes, (3, 3))
    
    def forward(self, content4_1, style4_1, content5_1, style5_1):
        """
        Apply multi-scale style attention transformation.
        
        Args:
            content4_1: Content features at relu4_1 (B, 512, H/8, W/8)
            style4_1: Style features at relu4_1 (B, 512, H/8, W/8)
            content5_1: Content features at relu5_1 (B, 512, H/16, W/16)
            style5_1: Style features at relu5_1 (B, 512, H/16, W/16)
            
        Returns:
            Merged stylized features (B, 512, H/8, W/8)
        """
        # Apply SANet at both scales
        out4_1 = self.sanet4_1(content4_1, style4_1)
        out5_1 = self.sanet5_1(content5_1, style5_1)
        
        # Upsample relu5_1 features and merge
        out5_1_upsampled = self.upsample5_1(out5_1)
        merged = out4_1 + out5_1_upsampled
        
        # Apply merge convolution
        output = self.merge_conv(self.merge_conv_pad(merged))
        return output


class SANETNet(nn.Module):
    """
    Complete SANET network for training.
    
    Combines VGG encoder, SANet transformer, and decoder for end-to-end
    arbitrary style transfer with multi-level losses.
    """
    
    def __init__(self, encoder, decoder):
        super(SANETNet, self).__init__()
        enc_layers = list(encoder.children())
        self.enc_1 = nn.Sequential(*enc_layers[:4])  # input -> relu1_1
        self.enc_2 = nn.Sequential(*enc_layers[4:11])  # relu1_1 -> relu2_1
        self.enc_3 = nn.Sequential(*enc_layers[11:18])  # relu2_1 -> relu3_1
        self.enc_4 = nn.Sequential(*enc_layers[18:31])  # relu3_1 -> relu4_1
        self.enc_5 = nn.Sequential(*enc_layers[31:44])  # relu4_1 -> relu5_1
        
        # Transform module
        self.transform = Transform(in_planes=512)
        self.decoder = decoder
        self.mse_loss = nn.MSELoss()
        
        # Fix the encoder
        for name in ['enc_1', 'enc_2', 'enc_3', 'enc_4', 'enc_5']:
            for param in getattr(self, name).parameters():
                param.requires_grad = False
    
    def encode_with_intermediate(self, input):
        """
        Extract multi-level features from input image.
        
        Args:
            input: Input image tensor (B, 3, H, W)
            
        Returns:
            List of features [relu1_1, relu2_1, relu3_1, relu4_1, relu5_1]
        """
        results = [input]
        for i in range(5):
            func = getattr(self, 'enc_{:d}'.format(i + 1))
            results.append(func(results[-1]))
        return results[1:]
    
    def forward(self, content, style):
        """
        Forward pass for inference.
        
        Args:
            content: Content image (B, 3, H, W)
            style: Style image (B, 3, H, W)
            
        Returns:
            Stylized image (B, 3, H, W)
        """
        # Extract features
        content_feats = self.encode_with_intermediate(content)
        style_feats = self.encode_with_intermediate(style)
        
        # Apply transformation at relu4_1 and relu5_1
        stylized = self.transform(
            content_feats[3], style_feats[3], 
            content_feats[4], style_feats[4]
        )
        
        # Decode to image
        output = self.decoder(stylized)
        return output
    
    def calc_content_loss(self, input, target, norm=False):
        """
        Compute content loss.
        
        Args:
            input: Generated features
            target: Target features
            norm: Whether to normalize features before comparison
            
        Returns:
            Content loss value
        """
        if norm:
            return self.mse_loss(mean_variance_norm(input), mean_variance_norm(target))
        else:
            return self.mse_loss(input, target)
    
    def calc_style_loss(self, input, target):
        """
        Compute style loss (mean and std matching).
        
        Args:
            input: Generated features
            target: Target features
            
        Returns:
            Style loss value
        """
        input_mean, input_std = calc_mean_std(input)
        target_mean, target_std = calc_mean_std(target)
        return self.mse_loss(input_mean, target_mean) + \
               self.mse_loss(input_std, target_std)
    
    def compute_loss(self, content, style):
        """
        Compute full training loss with content, style, and identity losses.
        
        EXACT implementation from official SANET code (Train.ipynb lines 288-303).
        
        Loss components:
        1. Content loss: Normalized features at relu4_1 and relu5_1
        2. Style loss: Mean+std matching at all 5 levels (relu1-5)
        3. Identity loss 1: Reconstruction when content==style (weight 50)
        4. Identity loss 2: Feature preservation for identity transforms (weight 1)
        
        Args:
            content: Content images (B, 3, H, W)
            style: Style images (B, 3, H, W)
            
        Returns:
            Dictionary with loss components:
                - total: Total weighted loss
                - content: Content preservation loss
                - style: Style matching loss
                - identity1: Image-level identity loss
                - identity2: Feature-level identity loss
        """
        # Extract features
        style_feats = self.encode_with_intermediate(style)
        content_feats = self.encode_with_intermediate(content)
        
        # Generate stylized image
        stylized = self.transform(
            content_feats[3], style_feats[3], 
            content_feats[4], style_feats[4]
        )
        g_t = self.decoder(stylized)
        g_t_feats = self.encode_with_intermediate(g_t)
        
        # Content loss (normalized at relu4_1 and relu5_1)
        loss_c = self.calc_content_loss(g_t_feats[3], content_feats[3], norm=True) + \
                 self.calc_content_loss(g_t_feats[4], content_feats[4], norm=True)
        
        # Style loss (mean+std at all levels)
        loss_s = self.calc_style_loss(g_t_feats[0], style_feats[0])
        for i in range(1, 5):
            loss_s += self.calc_style_loss(g_t_feats[i], style_feats[i])
        
        # IDENTITY LOSSES
        # Identity loss 1: Content and style reconstruction
        Icc = self.decoder(self.transform(
            content_feats[3], content_feats[3], 
            content_feats[4], content_feats[4]
        ))
        Iss = self.decoder(self.transform(
            style_feats[3], style_feats[3], 
            style_feats[4], style_feats[4]
        ))
        l_identity1 = self.calc_content_loss(Icc, content) + \
                      self.calc_content_loss(Iss, style)
        
        # Identity loss 2: Feature preservation
        Fcc = self.encode_with_intermediate(Icc)
        Fss = self.encode_with_intermediate(Iss)
        l_identity2 = self.calc_content_loss(Fcc[0], content_feats[0]) + \
                      self.calc_content_loss(Fss[0], style_feats[0])
        for i in range(1, 5):
            l_identity2 += self.calc_content_loss(Fcc[i], content_feats[i]) + \
                          self.calc_content_loss(Fss[i], style_feats[i])
        
        return {
            'content': loss_c,
            'style': loss_s,
            'identity1': l_identity1,
            'identity2': l_identity2,
        }
