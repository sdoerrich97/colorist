"""
SGVIT (Self-supervised Vision Transformers for Generative Domain Generalization)
Network Architecture

Adapted from: https://github.com/sdoerrich97/vits-are-generative-models
"""

import torch
import torch.nn as nn
import numpy as np
from functools import partial
from timm.models.vision_transformer import PatchEmbed, Block

class Utilities:
    """Utility functions for SGVIT."""
    
    @staticmethod
    def calculate_mse(input, target):
        return torch.nn.functional.mse_loss(input, target)

    @staticmethod
    def calculate_psnr(input, target):
        mse = torch.mean((input - target) ** 2)
        return 20 * torch.log10(1.0 / torch.sqrt(mse))
    
    @staticmethod
    def patchify(X, in_channel, patch_size):
        """
        Split each image of the input batch into patches.

        :param in_channel: Channel dimension of the input.
        :param X: Input batch of images of shape: (N, 3, H, W).
        :param patch_size: Patch size.

        :return: Patchified batch of images of shape: (N, P, patch_size**2 *3).
        """

        # Assert that the width and height of the input images is the same and the image can be split into
        # non-overlapping patches
        assert X.shape[2] == X.shape[3] and X.shape[2] % patch_size == 0

        # Split the input images into equally sized patches
        h = w = X.shape[2] // patch_size
        X = X.reshape(shape=(X.shape[0], in_channel, h, patch_size, w, patch_size))

        X = torch.einsum('nchpwq->nhwpqc', X)
        X = X.reshape(shape=(X.shape[0], h * w, patch_size ** 2 * in_channel))  # [B, P, PS * PS * C]

        # Return the patchified batch
        return X

    @staticmethod
    def unpatchify(X, in_channel, patch_size):
        """
        Redo a patched input to obtain the original batch of images.

        :param X: Patchified batch of images of shape: (N, L, patch_size**2 * 3) or (N, L, C, patch_size, patch_size).
        :param in_channel: Channel dimension of the input.
        :param patch_size: Patch size.
        :param X: Patchified batch of images of shape: (N, L, patch_size**2 * 3).

        :return: Original un-patchified input batch of shape: (N, 3, H, W).
        """

        # Assert the correct height and width of the original input size
        h = w = int(X.shape[1] ** .5)
        assert h * w == X.shape[1]

        # Reshape the patchified input batch to the original image shape
        if len(X.shape) == 3:
            X = X.reshape(shape=(X.shape[0], h, w, patch_size, patch_size, in_channel))

        elif len(X.shape) == 5:
            X = X.reshape(shape=(X.shape[0], h, w, X.shape[3], X.shape[4], X.shape[2]))

        X = torch.einsum('nhwpqc->nchpwq', X)
        X = X.reshape(shape=(X.shape[0], in_channel, h * patch_size, h * patch_size))

        # Return the original image-sized batch
        return X


class Mixing:
    """Mixing logic for constructing images from anatomy and characteristic features."""
    
    @staticmethod
    def patch_wise_image_synthesis(Z_a, Z_c, in_channel=3, patch_size=16):
        """
        Synthesize an image S from the given anatomical and characteristic feature embeddings
        via Matrix-Multiplication in a patch-wise manner.

        :param Z_a: Anatomical feature embedding [B, P + 1, E].
        :param Z_c: Characteristic feature embedding [B, P + 1, E].
        :param in_channel: Number of input channels.
        :param patch_size: Patch size.
        :return: Synthetic image S with anatomy Z_a and characteristic Z_c.
        """
        # Remove the CLS token
        Z_a = Z_a[:, 1:, :]
        Z_c = Z_c[:, 1:, :]

        # Combine anatomical and characteristic features for each patch of each sample in the batch using matrix multiplication
        Z_a = Z_a.view(Z_a.size(0), Z_a.size(1), in_channel, patch_size, -1)  # [B, P, C, PS, L]
        Z_c = Z_c.view(Z_c.size(0), Z_c.size(1), in_channel, -1, patch_size)  # [B, P, C, L, PS]

        S = torch.matmul(Z_a, Z_c)  # [B, P, C, PS, PS]

        # Reshape the tensor to get the synthetic image
        S = Utilities.unpatchify(S, in_channel, patch_size)  # [B, C, H, W]

        return S


class PositionEmbedding:
    """
    Position embedding utils.

    References:
        - MAE: https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
        - Transformer: https://github.com/tensorflow/models/blob/master/official/nlp/transformer/model_utils.py
        - MoCo v3: https://github.com/facebookresearch/moco-v3
        - DeiT: https://github.com/facebookresearch/deit
    """

    @staticmethod
    def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
        grid_h = np.arange(grid_size, dtype=np.float32)
        grid_w = np.arange(grid_size, dtype=np.float32)
        grid = np.meshgrid(grid_w, grid_h)
        grid = np.stack(grid, axis=0)
        grid = grid.reshape([2, 1, grid_size, grid_size])
        pos_embed = PositionEmbedding.get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
        if cls_token:
            pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
        return pos_embed

    @staticmethod
    def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
        assert embed_dim % 2 == 0
        emb_h = PositionEmbedding.get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
        emb_w = PositionEmbedding.get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
        emb = np.concatenate([emb_h, emb_w], axis=1)
        return emb

    @staticmethod
    def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
        assert embed_dim % 2 == 0
        omega = np.arange(embed_dim // 2, dtype=float)
        omega /= embed_dim / 2.
        omega = 1. / 10000**omega
        pos = pos.reshape(-1)
        out = np.einsum('m,d->md', pos, omega)
        emb_sin = np.sin(out)
        emb_cos = np.cos(out)
        emb = np.concatenate([emb_sin, emb_cos], axis=1)
        return emb


class EncoderViT(nn.Module):
    """Encoder with Vision Transformer backbone."""
    def __init__(self, img_size, in_channel, patch_size, embed_dim, depth, num_heads, mlp_ratio=4., norm_layer='nn.LayerNorm'):
        super().__init__()

        self.img_size = img_size
        self.in_channel = in_channel
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.norm_layer = norm_layer

        # Initialize the normalization layer
        if self.norm_layer == 'nn.LayerNorm':
            self.norm_layer = partial(nn.LayerNorm, eps=1e-6)

        # Create the patch embedding
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channel, embed_dim)

        # Get the number of input patches
        self.num_patches = self.patch_embed.num_patches

        # Create the CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)

        # Create the position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim), requires_grad=False)

        # Create the transformer blocks
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=self.norm_layer)
            for i in range(depth)])

        # Create the normalization layer
        self.norm = self.norm_layer(embed_dim)

        # Initialize the encoder's weights
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize the weights of the encoder (matching official MAE-based init)."""
        # Initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = PositionEmbedding.get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.num_patches ** .5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.cls_token, std=.02)

        # Initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """Initialize nn.Linear and nn.LayerNorm."""
        if isinstance(m, nn.Linear):
            # Use xavier_uniform following official JAX ViT
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, X):
        # Embed patches
        X = self.patch_embed(X)

        # Append cls token
        cls_tokens = self.cls_token.expand(X.shape[0], -1, -1)
        X = torch.cat((cls_tokens, X), dim=1)

        # Add the pos embed
        X = X + self.pos_embed

        # Apply Transformer blocks
        for blk in self.blocks:
            X = blk(X)

        # Apply the normalization
        X = self.norm(X)

        return X


class SGVITSNet(nn.Module):
    """
    SGVITS Model (SharpMixer).
    """
    def __init__(self, img_size=224, in_channel=3, num_mixes=4, 
                 patch_size=16, embedding_dim=768, depth=12, num_heads=16, mlp_ratio=4., norm_layer='nn.LayerNorm'):
        super().__init__()
        self.img_size = img_size
        self.in_channel = in_channel
        self.num_mixes = num_mixes
        self.patch_size = patch_size

        self.encoder = EncoderViT(
            img_size=img_size,
            in_channel=in_channel,
            patch_size=patch_size,
            embed_dim=embedding_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer
        )

    def forward(self, X):
        """
        Forward pass of the model.

        :param X: Batch of input images [B, C, H, W].
        :return: Losses and reconstructions.
        """
        # Create the target indices for the mixing
        target_sample_idxs = torch.randint(0, X.size(0), size=(self.num_mixes,))
        target_patch_idxs = torch.randint(0, X.size(1), size=(self.num_mixes,))

        # Run the original input batch through the encoder and split the latent representations
        Z_orig = self.encoder(X)  # [B, P+1, E]

        Z_orig_a = Z_orig[:, :, :Z_orig.size(-1) // 2]  # Anatomical Features
        Z_orig_c = Z_orig[:, :, Z_orig.size(-1) // 2:]  # Characteristic Features

        # Reconstruct the original images and calculate the reconstruction loss
        X_recon = Mixing.patch_wise_image_synthesis(
            Z_orig_a, Z_orig_c,
            in_channel=self.in_channel,
            patch_size=self.patch_size
        )

        loss_reconstructions = Utilities.calculate_mse(X, X_recon)
        psnr_reconstructions = Utilities.calculate_psnr(X, X_recon)

        # Run the reconstructed input through the encoder and split the latent representations
        Z_recon = self.encoder(X_recon)  # [B, P+1, E]
        Z_recon_a = Z_recon[:, :, :Z_recon.size(-1) // 2]
        Z_recon_c = Z_recon[:, :, Z_recon.size(-1) // 2:]

        # Calculate the consistency losses for the original batch and its reconstructions
        loss_consistency_anatomy = Utilities.calculate_mse(Z_recon_a, Z_orig_a)
        loss_consistency_characteristics = Utilities.calculate_mse(Z_recon_c, Z_orig_c)

        # Iterate over the target indices and mix the original batch with the target batches
        synthetic_images = []
        for mix_idx in range(self.num_mixes):
            # Get the target characteristics for the current mixing
            Z_target_c = Z_orig_c[target_sample_idxs[mix_idx]][target_patch_idxs[mix_idx]].view(1, 1, -1).expand(
                Z_orig_c.size(0), Z_orig_c.size(1), -1)

            # Create the synthetic images, pass them through the encoder and split the latent representations
            X_synth = Mixing.patch_wise_image_synthesis(
                Z_orig_a, Z_target_c,
                in_channel=self.in_channel,
                patch_size=self.patch_size
            )
            synthetic_images.append(X_synth)

            Z_synth = self.encoder(X_synth)
            Z_synth_a = Z_synth[:, :, :Z_synth.size(-1) // 2]
            Z_synth_c = Z_synth[:, :, Z_synth.size(-1) // 2:]

            # Calculate the consistency losses for the current mix
            loss_consistency_anatomy += Utilities.calculate_mse(Z_synth_a, Z_orig_a)
            loss_consistency_characteristics += Utilities.calculate_mse(Z_synth_c, Z_target_c)

        # Stack the synthetic images
        if len(synthetic_images) > 0:
            synthetic_images = torch.vstack(synthetic_images)

        return loss_reconstructions, loss_consistency_anatomy, loss_consistency_characteristics, psnr_reconstructions, X_recon, synthetic_images
        
    def mix(self, content, style):
        """
        Inference Mixing (Style Transfer).
        
        Args:
            content: [B, 3, H, W]
            style: [B, 3, H, W]
            
        Returns:
            Stylized images [B, 3, H, W]
        """
        # Encode
        Z_content = self.encoder(content)
        Z_style = self.encoder(style)
        
        half_dim = Z_content.size(-1) // 2
        Z_content_a = Z_content[:, :, :half_dim]
        # Z_content_c = Z_content[:, :, half_dim:] # Unused
        Z_style_c = Z_style[:, :, half_dim:]
 
        # Synthesize
        output = Mixing.patch_wise_image_synthesis(
            Z_content_a, Z_style_c,
            in_channel=self.in_channel,
            patch_size=self.patch_size
        )

        return output
