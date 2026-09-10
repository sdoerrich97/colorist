"""
xAILab Bamberg
University of Bamberg

@description:
StyleFormer network architecture
Based on: https://github.com/Wxl-stars/PytorchStyleFormer

Paper: "StyleFormer: Real-Time Arbitrary Style Transfer via Parametric Style Composition"
Conference: ICCV 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def calc_mean_std(feat, eps=1e-5):
    """
    Calculate channel-wise mean and std for feature maps.
    
    Args:
        feat: Feature maps of shape (N, C, H, W)
        eps: Small value for numerical stability
        
    Returns:
        Tuple of (mean_vector, std_vector) each of shape (N, C)
    """
    size = feat.size()
    assert len(size) == 4, "Feature maps must be 4D (N, C, H, W)"
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std_vector = feat_var.sqrt()
    feat_mean_vector = feat.view(N, C, -1).mean(dim=2)
    return feat_mean_vector, feat_std_vector


# VGG-16 encoder (up to relu4_1)
# Official implementation includes a 1x1 conv at the start
vgg16 = nn.Sequential(
    nn.Conv2d(3, 3, kernel_size=1, stride=1),  # Initial 1x1 conv (from official implementation)
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),  # relu1_1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),
    nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 128, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),  # relu2_1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),
    nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 256, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),  # relu3_1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),
    nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 512, kernel_size=3, stride=1),
    nn.ReLU(inplace=True),  # relu4_1
)

# Indices for copying weights from torchvision VGG to our custom VGG
# Our VGG has an extra 1x1 conv at position 0, so indices are shifted by 1
vgg_conv_list = [2, 5, 9, 12, 16, 19, 22, 26]  # Positions in our vgg16 sequential
vgg_model_conv_list = [0, 2, 5, 7, 10, 12, 14, 17]  # Positions in torchvision VGG


class VGG(nn.Module):
    """VGG-16 encoder up to relu4_1 for feature extraction."""
    
    def __init__(self, vgg_weights_path=None):
        super(VGG, self).__init__()
        from torchvision import models
        
        # Create a fresh copy of vgg16 architecture
        vgg = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=1, stride=1),  # Initial 1x1 conv
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(3, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),  # relu1_1
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 128, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),  # relu2_1
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 256, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),  # relu3_1
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 512, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),  # relu4_1
        )
        
        # Load pretrained VGG16 weights if path provided
        if vgg_weights_path is not None:
            vgg_model = models.vgg16(pretrained=False)
            vgg_model.load_state_dict(torch.load(vgg_weights_path))
            vgg_model = vgg_model.features
            
            # Copy weights from torchvision VGG to our custom VGG
            for i in range(8):
                vgg[vgg_conv_list[i]].weight = vgg_model[vgg_model_conv_list[i]].weight
                vgg[vgg_conv_list[i]].bias = vgg_model[vgg_model_conv_list[i]].bias
        
        for p in self.parameters():
            p.requires_grad = False
        
        # Slices adjusted for the initial 1x1 conv layer
        self.slice1 = vgg[:4]  # 1x1 conv + relu1_1
        self.slice2 = vgg[4:11]  # relu2_1
        self.slice3 = vgg[11:18]  # relu3_1
        self.slice4 = vgg[18:28]  # relu4_1

    def forward(self, x):
        out = []
        x = self.slice1(x)
        out.append(x)
        x = self.slice2(x)
        out.append(x)
        x = self.slice3(x)
        out.append(x)
        x = self.slice4(x)
        out.append(x)
        return out


class decoder(nn.Module):
    """Symmetric decoder that mirrors the encoder structure."""
    
    def __init__(self):
        super(decoder, self).__init__()
        self.model = nn.Sequential(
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

    def forward(self, stylized_feature):
        x = self.model(stylized_feature)
        return x


class ConvBlock(nn.Module):
    """Convolutional block with optional activation and batch norm."""
    
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, 
                 use_bias=True, activation=nn.ReLU, batch_norm=False):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(int(inc), int(outc), kernel_size, stride=stride, bias=use_bias)
        
        if activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation is None:
            self.activation = None
        else:
            self.activation = activation()
        
        self.bn = nn.BatchNorm2d(outc) if batch_norm else None
        self.p = padding

    def forward(self, x):
        x = F.pad(x, (self.p, self.p, self.p, self.p), mode='reflect')
        x = self.conv(x)
        if self.bn:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x


class Coeffs(nn.Module):
    """Coefficient prediction network using bilateral grid."""
    
    def __init__(self, nin=16, nout=17, luma_bins=8, channel_multiplier=1, 
                 spatial_bin=8, group_num=16, n_input_size=64, n_input_channel=256):
        super(Coeffs, self).__init__()
        self.nin = nin
        self.nout = nout
        self.lb = luma_bins
        self.cm = channel_multiplier
        self.sb = spatial_bin
        self.G = group_num
        bn = False
        nsize = n_input_size
        nchannel = n_input_channel
        self.relu = nn.ReLU()

        n_layers_splat = int(np.log2(nsize / self.sb))
        self.splat_features = nn.ModuleList()
        prev_ch = nchannel
        for i in range(n_layers_splat):
            use_bn = False
            self.splat_features.append(ConvBlock(prev_ch, nchannel, 3, stride=2, batch_norm=use_bn))
            prev_ch = nchannel

        # local features
        self.local_features = nn.ModuleList()
        self.local_features.append(ConvBlock(nchannel, 32 * self.cm * self.lb, 3, stride=1, batch_norm=bn))
        self.local_features.append(ConvBlock(32 * self.cm * self.lb, 32 * self.cm * self.lb, 3, stride=1, activation=None, use_bias=False))

        # prediction
        self.conv_out = ConvBlock(32 * self.cm * self.lb, self.G * self.lb * nout * nin, 1, padding=0, activation=None)

    def forward(self, lowres_input):
        bs = lowres_input.shape[0]

        x = lowres_input
        for layer in self.splat_features:
            x = layer(x)
        splat_features = x

        x = splat_features
        for layer in self.local_features:
            x = layer(x)
        local_features = x

        fusion_grid = local_features
        fusion = self.relu(fusion_grid)

        x = self.conv_out(fusion)
        s = x.shape
        x = x.view(bs * self.G, self.nin * self.nout, self.lb, s[2], s[3])  # B x Coefs x Luma x Spatial x Spatial
        return x


class GuideNN(nn.Module):
    """Guide network to generate spatial guide map."""
    
    def __init__(self, group_num=16):
        super(GuideNN, self).__init__()
        self.conv1 = ConvBlock(16, 4, kernel_size=1, padding=0)
        self.conv2 = ConvBlock(4, 1, kernel_size=1, padding=0, activation='sigmoid')
        self.G = group_num

    def forward(self, x):
        x = self.conv2(self.conv1(x))
        return x


class Slice(nn.Module):
    """Slice operation using grid sampling."""
    
    def __init__(self):
        super(Slice, self).__init__()

    def forward(self, affine_transformation, guidemap):
        device = affine_transformation.get_device()

        N, _, H, W = guidemap.shape
        hg, wg = torch.meshgrid([torch.arange(0, H), torch.arange(0, W)])
        if device >= 0:
            hg = hg.to(device)
            wg = wg.to(device)
        hg = hg.float().repeat(N, 1, 1).unsqueeze(3) / (H-1)  # norm to [0,1] NxHxWx1
        wg = wg.float().repeat(N, 1, 1).unsqueeze(3) / (W-1)  # norm to [0,1] NxHxWx1
        hg, wg = hg*2-1, wg*2-1
        guidemap = guidemap.permute(0, 2, 3, 1).contiguous()
        guidemap_guide = torch.cat([wg, hg, guidemap], dim=3).unsqueeze(1)  # Nx1xHxWx3
        coeff = F.grid_sample(affine_transformation, guidemap_guide, mode='bilinear', 
                             padding_mode='reflection', align_corners=True)
        return coeff.squeeze(2)


class ApplyCoeffs(nn.Module):
    """Apply affine transformation coefficients to features."""
    
    def __init__(self, group_num=16, alpha=0.8, selection='Ax+b'):
        super(ApplyCoeffs, self).__init__()
        self.degree = 3
        self.G = group_num
        self.alpha = alpha
        self.sect = selection

    def forward(self, coeff, full_res_input):
        N, C, H, W = full_res_input.shape
        CG = C // self.G
        output = []
        for i in range(self.G):
            # Official uses 'if' not 'elif' for all branches
            if self.sect == 'Ax+b':
                x = torch.sum(full_res_input * coeff[:, i*(CG+1):(i+1)*(CG+1)-1, :, :], dim=1, keepdim=True) + coeff[:, (i+1)*(CG+1)-1:(i+1)*(CG+1), :, :]
            if self.sect == 'Ax':
                x = torch.sum(full_res_input * coeff[:, i*(CG+1):(i+1)*(CG+1)-1, :, :], dim=1, keepdim=True)  # no bias
            if self.sect == 'x+b':
                x = torch.sum(full_res_input, dim=1, keepdim=True) + coeff[:, (i+1)*(CG+1)-1:(i+1)*(CG+1), :, :]
            if self.sect == 'b':
                x = coeff[:, (i+1)*(CG+1)-1:(i+1)*(CG+1), :, :]
            if self.sect == 'aAx+b':
                x = torch.sum(full_res_input * self.alpha*coeff[:, i*(CG+1):(i+1)*(CG+1)-1, :, :], dim=1, keepdim=True) + coeff[:, (i+1)*(CG+1)-1:(i+1)*(CG+1), :, :]
            output.append(x)
        return torch.cat(output, dim=1)


class AttModule(nn.Module):
    """Attention module for style-content alignment."""
    
    def __init__(self, luma_bins=8, group_num=16, n_input_channel=256, spatial_bin=8):
        super(AttModule, self).__init__()
        self.convc1 = ConvBlock(16, 16, stride=2)
        self.convc2 = ConvBlock(16, 16, stride=2, activation=None)

        self.convs1 = ConvBlock(16, 16, stride=2)
        self.convs2 = ConvBlock(16, 16, stride=2, activation=None)

        self.grid_channel = luma_bins * 16 * 17
        self.convsr = ConvBlock(self.grid_channel, self.grid_channel, activation=None)
        self.G = n_input_channel // group_num
        self.cpg = group_num  # channels per group
        self.sp = spatial_bin

    def forward(self, c, s, grid):
        Ng, Cg, Lg, Hg, Wg = grid.shape
        Ng, C, Hs, Ws = s.shape

        c = self.convc1(c)
        c1 = self.convc2(c)
        Ng, C, H, W = c1.shape
        c1 = c1.view(Ng, 16, -1)

        s = self.convs1(s)
        s1 = self.convs2(s).view(Ng, 16, -1)

        cs = torch.bmm(c1.permute(0, 2, 1), s1)  # attention map
        cs = F.softmax(cs, dim=2)
        
        grid = grid.view(Ng, -1, Hg, Wg)
        sr = self.convsr(grid).view(Ng, self.grid_channel, -1)
        rs = torch.bmm(sr, cs.permute(0, 2, 1))
        return rs.view(Ng, Cg, Lg, H, W)


class StyleFormer(nn.Module):
    """StyleFormer main transformation network."""
    
    def __init__(self, luma_bins=8, channel_multiplier=1, spatial_bin=8, 
                 group_num=16, n_input_size=64, n_input_channel=256, 
                 alpha=0.8, selection='Ax+b'):
        super(StyleFormer, self).__init__()
        self.coeffs = Coeffs(nin=16, nout=17, luma_bins=luma_bins, 
                            channel_multiplier=channel_multiplier, 
                            spatial_bin=spatial_bin, group_num=group_num, 
                            n_input_size=n_input_size, 
                            n_input_channel=n_input_channel)
        self.att = AttModule(luma_bins=luma_bins, group_num=group_num, 
                            n_input_channel=n_input_channel, spatial_bin=spatial_bin)
        self.guide = GuideNN(group_num=group_num)
        self.slice = Slice()
        self.apply_coeffs = ApplyCoeffs(group_num=group_num, alpha=alpha, selection=selection)
        self.G = group_num
        self.fcc = nn.Conv2d(256, 256, 1, 1)
        self.fcs = nn.Conv2d(256, 256, 1, 1)

    def forward(self, style_feat, content_feat):
        coeffs = self.coeffs(style_feat)
        content_feat = self.fcc(content_feat)
        style_feat = self.fcs(style_feat)
        content_feat = F.group_norm(content_feat, num_groups=self.G)
        style_norm = F.group_norm(style_feat, num_groups=self.G)
        N, C, H, W = content_feat.shape
        content_feat = content_feat.view(N*self.G, C//self.G, H, W)
        N, C, Hs, Ws = style_feat.shape
        style_feat = style_feat.view(N*self.G, -1, Hs, Ws)
        style_norm = style_norm.view(N*self.G, -1, Hs, Ws)

        # grid with attention
        att_coeffs = self.att(content_feat, style_norm, coeffs)

        guide = self.guide(content_feat)

        slice_coeffs = self.slice(att_coeffs, guide)
        out = self.apply_coeffs(slice_coeffs, content_feat)
        out = out.view(N, C, H, W)
        return out


def TVloss(img, tv_weight):
    """
    Compute total variation loss for smoothness.
    
    Args:
        img: PyTorch tensor of shape (N, C, H, W)
        tv_weight: Weight for the TV loss
        
    Returns:
        loss: Scalar TV loss value
    """
    w_variance = torch.mean(torch.pow(img[:, :, :, :-1] - img[:, :, :, 1:], 2))
    h_variance = torch.mean(torch.pow(img[:, :, :-1, :] - img[:, :, 1:, :], 2))
    loss = tv_weight * (h_variance + w_variance)
    return loss


def content_loss(x, y):
    """
    Content loss based on pairwise distance preservation.
    
    Args:
        x: Content features
        y: Output features
        
    Returns:
        loss: Content loss value
    """
    N, C, _, _ = x.shape
    x_vec = x.view(N, C, -1)
    y_vec = y.view(N, C, -1)
    D_X = pairwise_distances_cos(x_vec, x_vec)
    D_X = D_X / D_X.sum(1, keepdim=True)
    D_Y = pairwise_distances_cos(y_vec, y_vec)
    D_Y = D_Y / D_Y.sum(1, keepdim=True)

    d = torch.abs(D_X - D_Y).mean()
    return d


def pairwise_distances_cos(x, y):
    """Compute pairwise cosine distances."""
    x_norm = x / torch.sqrt((x**2).sum(1, keepdim=True))
    x_t = x.permute(0, 2, 1)
    y_norm = y / torch.sqrt((y**2).sum(1, keepdim=True))

    mul = torch.bmm(x_t, y_norm)
    dist = 1. - mul
    return dist


class StyleFormerNet(nn.Module):
    """
    Complete StyleFormer network combining encoder, transformer, and decoder.
    Includes loss computation for training.
    """
    
    def __init__(self, vgg_weights_path=None, luma_bins=8, channel_multiplier=1, 
                 spatial_bin=8, group_num=16, n_input_size=64, 
                 n_input_channel=256, alpha=0.8, selection='Ax+b'):
        super(StyleFormerNet, self).__init__()
        self.vgg = VGG(vgg_weights_path)
        self.model = StyleFormer(luma_bins=luma_bins, 
                                channel_multiplier=channel_multiplier, 
                                spatial_bin=spatial_bin, 
                                group_num=group_num, 
                                n_input_size=n_input_size, 
                                n_input_channel=n_input_channel, 
                                alpha=alpha, 
                                selection=selection)
        self.decoder = decoder()
        self.mse = nn.MSELoss(reduction='mean')

    def forward(self, content, style):
        """Forward pass for inference."""
        content_feats = self.vgg(content)
        style_feats = self.vgg(style)
        stylized_feature = self.model(style_feats[-2], content_feats[-2])  # relu3_1
        output = self.decoder(stylized_feature)
        return output

    def compute_loss(self, content, style, clw, slw, tvw):
        """
        Compute training losses.
        
        Args:
            content: Content images
            style: Style images
            clw: Content loss weight
            slw: Style loss weight
            tvw: TV loss weight
            
        Returns:
            dict: Dictionary of individual losses
        """
        # Extract features
        content_feats = self.vgg(content)
        style_feats = self.vgg(style)
        
        # Stylize
        stylized_feature = self.model(style_feats[-2], content_feats[-2])
        output = self.decoder(stylized_feature)
        
        # Compute losses
        output_feats = self.vgg(output)
        
        # Style loss (mean and std matching)
        gram_loss = torch.tensor(0.).cuda()
        for i in range(len(output_feats)):
            feat1 = output_feats[i]
            feat2 = style_feats[i]
            feat1_mean, feat1_std = calc_mean_std(feat1)
            feat2_mean, feat2_std = calc_mean_std(feat2)
            gram_loss += self.mse(feat1_mean, feat2_mean) + self.mse(feat1_std, feat2_std)
        
        # Content loss
        per_loss = content_loss(output_feats[-1], content_feats[-1])
        
        # TV loss
        tv_loss = TVloss(output, tvw)
        
        # Total loss
        total_loss = slw * gram_loss + clw * per_loss + tv_loss
        
        return {
            'total': total_loss,
            'style': gram_loss,
            'content': per_loss,
            'tv': tv_loss
        }
