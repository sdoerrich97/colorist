"""
StyTr^2 (Image Style Transfer with Transformers) Network Architecture

Original Paper: "StyTr^2: Image Style Transfer with Transformers"
Original Code: https://github.com/diyiiyiii/StyTR-2

This implementation faithfully reproduces the official architecture with:
- VGG-19 encoder (up to relu5_1, 44 layers)
- PatchEmbed for patch tokenization (8x8 patches, 512 embedding dim)
- Transformer with separate content & style encoders (3 layers each)
- Transformer decoder (3 layers)
- Content-Aware Positional Embedding (CAPE)
- Progressive upsampling decoder
"""

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19


# ============================================================================
# Helper Functions
# ============================================================================

def calc_mean_std(feat, eps=1e-5):
    """Calculate mean and standard deviation of features."""
    size = feat.size()
    assert len(size) == 4, 'The input feature should be 4D tensor.'
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


def normal(feat, eps=1e-5):
    """Normalize features to zero mean and unit variance."""
    feat_mean, feat_std = calc_mean_std(feat, eps)
    normalized = (feat - feat_mean) / feat_std
    return normalized


def normal_style(feat, eps=1e-5):
    """Normalize style features and return mean and std."""
    feat_mean, feat_std = calc_mean_std(feat, eps)
    normalized = (feat - feat_mean) / feat_std
    return normalized, feat_mean, feat_std


# ============================================================================
# ViT Helper Functions
# ============================================================================

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def to_2tuple(x):
    """Convert scalar to 2-tuple."""
    return (x, x)


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    """Truncated normal initialization."""
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor



# ============================================================================
# VGG Encoder
# ============================================================================

class VGGEncoder(nn.Module):
    """
    VGG-19 encoder extracting features from 5 levels (relu1_1 to relu5_1).
    Modified to match official StyTr^2 implementation:
    - Starts with Conv2d(3, 3, 1) for learned preprocessing
    - Uses ReflectionPad2d instead of ZeroPad (default in torchvision)
    """
    
    def __init__(self):
        super(VGGEncoder, self).__init__()
        
        # Define layers exactly as in official implementation
        # Official code: models/StyTR.py -> VGG class
        self.slice1 = nn.Sequential(
            nn.Conv2d(3, 3, 1),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(3, 64, (3, 3)),
            nn.ReLU(),  # relu1_1
        )
        self.slice2 = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),  # relu1_2
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 128, (3, 3)),
            nn.ReLU(),  # relu2_1
        )
        self.slice3 = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, (3, 3)),
            nn.ReLU(),  # relu2_2
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 256, (3, 3)),
            nn.ReLU(),  # relu3_1
        )
        self.slice4 = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),  # relu3_2
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),  # relu3_3
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),  # relu3_4
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 512, (3, 3)),
            nn.ReLU(),  # relu4_1
        )
        self.slice5 = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),  # relu4_2
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),  # relu4_3
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),  # relu4_4
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),  # relu5_1
        )
        
        # Freeze VGG parameters
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x, output_last_feature=False):
        """
        Forward pass through VGG encoder.
        
        Args:
            x: Input image tensor
            output_last_feature: If True, only return relu5_1 features
            
        Returns:
            If output_last_feature=False: List of [relu1_1, relu2_1, relu3_1, relu4_1, relu5_1]
            If output_last_feature=True: relu5_1 features only
        """
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        h5 = self.slice5(h4)
        
        if output_last_feature:
            return h5
        else:
            return [h1, h2, h3, h4, h5]


# ============================================================================
# Patch Embedding
# ============================================================================

class PatchEmbed(nn.Module):
    """Image to Patch Embedding using Conv2d."""
    
    def __init__(self, img_size=256, patch_size=8, in_chans=3, embed_dim=512):
        super(PatchEmbed, self).__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        
        # Use Conv2d for patch embedding (8x8 patches with stride=8)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, C, H, W]
        Returns:
            Embedded patches of shape [B, embed_dim, H//patch_size, W//patch_size]
        """
        B, C, H, W = x.shape
        x = self.proj(x)  # [B, embed_dim, H//8, W//8]
        return x


# ============================================================================
# Transformer Components
# ============================================================================

class TransformerEncoderLayer(nn.Module):
    """Transformer encoder layer with multi-head attention."""
    
    def __init__(self, d_model=512, nhead=8, dim_feedforward=2048, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        
        # Feedforward network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        self.activation = nn.ReLU(inplace=True)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """
        Args:
            src: Source sequence [L, N, E]
            src_mask: Attention mask
            src_key_padding_mask: Padding mask
            pos: Positional encoding [L, N, E]
        """
        # Add positional encoding to query and key
        q = k = src if pos is None else src + pos
        
        # Multi-head self-attention
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                             key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        # Feedforward network
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        
        return src


class TransformerDecoderLayer(nn.Module):
    """Transformer decoder layer with self-attention and cross-attention."""
    
    def __init__(self, d_model=512, nhead=8, dim_feedforward=2048, dropout=0.1):
        super(TransformerDecoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        
        # Feedforward network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
        self.activation = nn.ReLU(inplace=True)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                pos=None, query_pos=None):
        """
        Args:
            tgt: Target sequence [L, N, E]
            memory: Memory from encoder [L, N, E]
            pos: Positional encoding for memory
            query_pos: Positional encoding for target
        """
        # Block 1: "Self-Attention" (Hijacked as Cross-Attention in Official StyTr^2)
        # Official code uses memory (style) as Key and Value in the first block if available
        q = k = tgt if query_pos is None else tgt + query_pos
        v = tgt
        
        if memory is not None:
            # Eccentricity: Use memory (style) as Key and Value
            k = memory if pos is None else memory + pos
            v = memory
            
            # Use memory_mask/padding_mask because we are attending to memory
            tgt2 = self.self_attn(q, k, value=v, attn_mask=memory_mask,
                                key_padding_mask=memory_key_padding_mask)[0]
        else:
            # Fallback to true self-attention (not used in StyTr^2 forward)
            tgt2 = self.self_attn(q, k, value=v, attn_mask=tgt_mask,
                                key_padding_mask=tgt_key_padding_mask)[0]

        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        
        # Block 2: Standard Cross-Attention with memory
        q = tgt if query_pos is None else tgt + query_pos
        k = memory if pos is None else memory + pos
        tgt2 = self.multihead_attn(query=q, key=k, value=memory,
                                   attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        
        # Feedforward network
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        
        return tgt


def _get_clones(module, N):
    """Create N copies of a module."""
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class TransformerEncoder(nn.Module):
    """Transformer encoder with N layers."""
    
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, mask=None, src_key_padding_mask=None, pos=None):
        """
        Args:
            src: Source sequence [L, N, E]
            mask: Attention mask
            src_key_padding_mask: Padding mask
            pos: Positional encoding [L, N, E]
        """
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=mask,
                         src_key_padding_mask=src_key_padding_mask, pos=pos)
        
        if self.norm is not None:
            output = self.norm(output)
        
        return output


class TransformerDecoder(nn.Module):
    """Transformer decoder with N layers."""
    
    def __init__(self, decoder_layer, num_layers, norm=None):
        super(TransformerDecoder, self).__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                pos=None, query_pos=None):
        """
        Args:
            tgt: Target sequence [L, N, E]
            memory: Memory from encoder [L, N, E]
            pos: Positional encoding for memory
            query_pos: Positional encoding for target
        """
        output = tgt
        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                         memory_mask=memory_mask,
                         tgt_key_padding_mask=tgt_key_padding_mask,
                         memory_key_padding_mask=memory_key_padding_mask,
                         pos=pos, query_pos=query_pos)
        
        if self.norm is not None:
            output = self.norm(output)
        
        return output


class Transformer(nn.Module):
    """
    Transformer model with separate content and style encoders.
    Includes Content-Aware Positional Embedding (CAPE).
    """
    
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=3,
                 num_decoder_layers=3, dim_feedforward=2048, dropout=0.1):
        super(Transformer, self).__init__()
        
        # Content and style encoders (separate instances)
        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        encoder_norm = nn.LayerNorm(d_model)
        self.encoder_c = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)
        self.encoder_s = TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers, 
                                          copy.deepcopy(encoder_norm))
        
        # Decoder
        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm)
        
        # Content-Aware Positional Embedding (CAPE)
        # Official implementation: averagepooling = nn.AdaptiveAvgPool2d(18)
        # then new_ps = nn.Conv2d(512, 512, (1,1)) followed by interpolation
        self.pos_embedding = nn.Sequential(
            nn.AdaptiveAvgPool2d((18, 18)),  # Match official: pool to 18x18
            nn.Conv2d(512, 512, kernel_size=1, stride=1)
        )
        
        self._reset_parameters()
        
        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        """Initialize parameters."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, content, style, content_pos=None, style_pos=None, 
                mask=None, content_key_padding_mask=None, style_key_padding_mask=None):
        """
        Args:
            content: Content features [N, C, H, W]
            style: Style features [N, C, H, W]
            content_pos: Content positional encoding
            style_pos: Style positional encoding
            
        Returns:
            Stylized features [N, C, H, W]
        """
        # Generate content-aware positional embeddings if not provided
        # Official: pools content to 18x18, applies conv, then interpolates back to content size
        if content_pos is None:
            content_pool = self.pos_embedding(content)  # [N, 512, 18, 18]
            # Interpolate to match content spatial size
            content_pos = F.interpolate(content_pool, size=content.shape[-2:], mode='bilinear')
        if style_pos is None:
            style_pool = self.pos_embedding(style)  # [N, 512, 18, 18]
            # Interpolate to match style spatial size
            style_pos = F.interpolate(style_pool, size=style.shape[-2:], mode='bilinear')
        
        # Flatten spatial dimensions: [N, C, H, W] -> [HW, N, C]
        N, C, H, W = content.shape
        content = content.flatten(2).permute(2, 0, 1)  # [HW, N, C]
        style = style.flatten(2).permute(2, 0, 1)      # [HW, N, C]
        content_pos = content_pos.flatten(2).permute(2, 0, 1)
        style_pos = style_pos.flatten(2).permute(2, 0, 1)
        
        # Encode content and style separately
        memory_c = self.encoder_c(content, mask=mask, 
                                 src_key_padding_mask=content_key_padding_mask,
                                 pos=content_pos)
        memory_s = self.encoder_s(style, mask=mask,
                                 src_key_padding_mask=style_key_padding_mask,
                                 pos=style_pos)
        
        # Decode with content as query and style as memory
        hs = self.decoder(memory_c, memory_s, memory_mask=mask,
                         memory_key_padding_mask=style_key_padding_mask,
                         pos=style_pos, query_pos=content_pos)
        
        # Reshape back to spatial: [HW, N, C] -> [N, C, H, W]
        hs = hs.permute(1, 2, 0).view(N, C, H, W)
        
        return hs


# ============================================================================
# Progressive Decoder
# ============================================================================

class Decoder(nn.Module):
    """Progressive upsampling decoder matching official implementation.
    
    Official decoder from StyTR.py upsamples 32x32 -> 256x256 (3 stages of 2x upsampling).
    Input: 512 channels, 32x32 (from PatchEmbed with patch_size=8)
    Output: 3 channels, 256x256
    """
    
    def __init__(self):
        super(Decoder, self).__init__()
        
        self.decoder = nn.Sequential(
            # 32x32 -> 64x64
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
            
            # 64x64 -> 128x128
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 128, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, (3, 3)),
            nn.ReLU(),
            
            # 128x128 -> 256x256
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 64, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),
            
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 3, (3, 3))
        )

    def forward(self, x):
        """
        Args:
            x: Input features [N, 512, 32, 32]
        Returns:
            RGB image [N, 3, 256, 256]
        """
        return self.decoder(x)


# ============================================================================
# Main StyTr^2 Network
# ============================================================================

class StyTrans(nn.Module):
    """
    StyTr^2: Image Style Transfer with Transformers
    
    Main network combining VGG encoder, patch embedding, transformer, and decoder.
    Includes multi-component loss computation.
    """
    
    def __init__(self):
        super(StyTrans, self).__init__()
        
        # Encoder
        self.vgg = VGGEncoder()
        
        # Patch embedding (8x8 patches, 512 embedding dim)
        # Official implementation uses PatchEmbed on the input image (3 channels)
        self.patch_embed = PatchEmbed(img_size=256, patch_size=8, 
                                     in_chans=3, embed_dim=512)
        
        # Transformer (3 encoder layers, 3 decoder layers)
        self.transformer = Transformer(d_model=512, nhead=8, 
                                      num_encoder_layers=3,
                                      num_decoder_layers=3,
                                      dim_feedforward=2048,
                                      dropout=0.1)
        
        # Decoder
        self.decoder = Decoder()
        
        # MSE loss for content and style
        self.mse_loss = nn.MSELoss()

    def encode_with_intermediate(self, x):
        """Extract VGG features from all 5 levels."""
        return self.vgg(x, output_last_feature=False)

    def calc_content_loss(self, input, target, norm=False):
        """Calculate content loss (MSE between relu4_1 and relu5_1 features)."""
        if norm:
            input = normal(input)
            target = normal(target)
        return self.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        """Calculate style loss (MSE between mean and std of all 5 VGG features)."""
        input_mean, input_std = calc_mean_std(input)
        target_mean, target_std = calc_mean_std(target)
        return self.mse_loss(input_mean, target_mean) + \
               self.mse_loss(input_std, target_std)

    def forward(self, content, style, content_weight=7.0, style_weight=10.0):
        """
        Forward pass with loss computation.
        
        Args:
            content: Content image [N, 3, H, W]
            style: Style image [N, 3, H, W]
            content_weight: Weight for content loss (default: 7.0)
            style_weight: Weight for style loss (default: 10.0)
            
        Returns:
            stylized: Stylized image [N, 3, H, W]
            loss_dict: Dictionary with loss components
        """
        # Extract VGG features for loss calculation
        content_feats = self.encode_with_intermediate(content)
        style_feats = self.encode_with_intermediate(style)
        
        # Patch embedding for transformer input (on images, not features)
        content_tokens = self.patch_embed(content)
        style_tokens = self.patch_embed(style)
        
        # Transformer forward
        stylized_feat = self.transformer(content_tokens, style_tokens)
        
        # Decode to RGB
        stylized = self.decoder(stylized_feat)
        
        # Extract features from stylized image for loss computation
        stylized_feats = self.encode_with_intermediate(stylized)
        
        # Content loss (relu4_1 and relu5_1)
        loss_c = self.calc_content_loss(stylized_feats[-1], content_feats[-1], norm=True) + \
                 self.calc_content_loss(stylized_feats[-2], content_feats[-2], norm=True)
        loss_c = content_weight * loss_c
        
        # Style loss (all 5 VGG levels)
        loss_s = 0
        for stylized_feat, style_feat in zip(stylized_feats, style_feats):
            loss_s += self.calc_style_loss(stylized_feat, style_feat)
        loss_s = style_weight * loss_s
        
        # Identity loss 1: pixel-level reconstruction
        # Icc: content -> content
        Icc = self.forward_inference(content, content)
        # Iss: style -> style
        Iss = self.forward_inference(style, style)
        
        loss_identity1 = self.calc_content_loss(Icc, content) + \
                         self.calc_content_loss(Iss, style)
        loss_identity1 = 70.0 * loss_identity1  # weight=70
        
        # Identity loss 2: feature-level reconstruction
        Icc_feats = self.encode_with_intermediate(Icc)
        Iss_feats = self.encode_with_intermediate(Iss)
        
        loss_identity2 = 0
        for i in range(5):
            loss_identity2 += self.calc_content_loss(Icc_feats[i], content_feats[i]) + \
                              self.calc_content_loss(Iss_feats[i], style_feats[i])
        loss_identity2 = 1.0 * loss_identity2  # weight=1
        
        """
        Inference-only forward pass.
        
        Args:
            content: Content image [N, 3, H, W]
            style: Style image [N, 3, H, W]
            
        Returns:
            Stylized image [N, 3, H, W]
        """
        # Patch embedding
        content_tokens = self.patch_embed(content)
        style_tokens = self.patch_embed(style)
        
        # Transformer
        stylized_feat = self.transformer(content_tokens, style_tokens)
        
        # Decoder
        stylized = self.decoder(stylized_feat)
        
        # return stylized
        
        # Total loss
        loss = loss_c + loss_s + loss_identity1 + loss_identity2
        
        loss_dict = {
            'loss': loss,
            'loss_content': loss_c,
            'loss_style': loss_s,
            'loss_identity1': loss_identity1,
            'loss_identity2': loss_identity2
        }
        
        return stylized, loss_dict

    def forward_inference(self, content, style):
        """
        Inference-only forward pass (no loss computation).
        
        Args:
            content: Content image [N, 3, H, W]
            style: Style image [N, 3, H, W]
            
        Returns:
            stylized: Stylized image [N, 3, H, W]
        """
        # Patch embedding (on images)
        content_tokens = self.patch_embed(content)
        style_tokens = self.patch_embed(style)
        
        # Transformer
        stylized_feat = self.transformer(content_tokens, style_tokens)
        
        # Decode to RGB
        stylized = self.decoder(stylized_feat)
        
        return stylized


def load_vgg_weights(network, vgg_path):
    """
    Load pretrained VGG weights from vgg_normalised.pth.
    
    Args:
        network: StyTrans network
        vgg_path: Path to vgg_normalised.pth file
    """
    vgg_weights = torch.load(vgg_path, map_location='cpu')
    network.vgg.load_state_dict(vgg_weights, strict=False)
    print(f"Loaded VGG weights from {vgg_path}")
