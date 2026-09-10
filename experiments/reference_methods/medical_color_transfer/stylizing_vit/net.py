"""
Stylizing ViT Network Architecture
Adapted from: https://github.com/sdoerrich97/stylizing-vit
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import timm
from functools import partial
from typing import Callable, Tuple
from timm.models.vision_transformer import PatchEmbed
from timm.layers import Mlp, DropPath
from dataclasses import dataclass


# ==================================================================================
# Loss
# ==================================================================================
@dataclass
class Loss:
    identity: torch.Tensor = torch.tensor(0.0)
    consistency: torch.Tensor = torch.tensor(0.0)
    anatomical: torch.Tensor = torch.tensor(0.0)
    style: torch.Tensor = torch.tensor(0.0)
    total: torch.Tensor = torch.tensor(0.0)


def calc_mean_std(feat: torch.Tensor, epsilon: float = 1e-5) -> Tuple[torch.Tensor,
                                                                      torch.Tensor]:
    """
    Calculate the mean and standard deviation of the feature tensor.
    """
    size = feat.size()
    assert len(size) == 4, "Input tensor must have 4 dimensions (N, C, H, W)"
    N, C = feat.shape[:2]
    
    # Compute variance and mean
    feat_var, feat_mean = torch.var_mean(feat.view(N, C, -1), dim=2, correction=0)
    feat_var = torch.clamp(feat_var, min=epsilon)
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat_mean.view(N, C, 1, 1)
    
    return feat_mean, feat_std


def compute_identity_loss(X: torch.Tensor, X_recon: torch.Tensor) -> torch.Tensor:
    """
    MSE Reconstruction Loss
    """
    return F.mse_loss(X, X_recon)


def compute_consistency_loss(Z: torch.Tensor, Z_stylized: torch.Tensor) -> torch.Tensor:
    """
    Consistency Loss (MSE between features)
    """
    return F.mse_loss(Z, Z_stylized)


def compute_anatomical_loss(Z: torch.Tensor, Z_stylized: torch.Tensor) -> torch.Tensor:
    """
    Anatomical Loss: MSE between normalized features (content preservation)
    """
    Z_mean, Z_std = calc_mean_std(Z)
    Z_stylized_mean, Z_stylized_std = calc_mean_std(Z_stylized)
    
    Z_norm = (Z - Z_mean) / Z_std
    Z_stylized_norm = (Z_stylized - Z_stylized_mean) / Z_stylized_std
    
    return F.mse_loss(Z_norm, Z_stylized_norm)


def compute_style_loss(Z: torch.Tensor, Z_stylized: torch.Tensor) -> torch.Tensor:
    """
    Style Loss: MSE between mean and std statistics
    """
    Z_mean, Z_std = calc_mean_std(Z)
    Z_stylized_mean, Z_stylized_std = calc_mean_std(Z_stylized)
    
    mean_style_loss = F.mse_loss(Z_mean, Z_stylized_mean)
    std_style_loss = F.mse_loss(Z_std, Z_stylized_std)
    
    return mean_style_loss + std_style_loss


# ==================================================================================
# Patchifying and Unpatchifying
# ==================================================================================
def patchify_image(X: torch.Tensor, in_channel: int, patch_size: int) -> torch.Tensor:
    """
    Split each image of the input batch into patches.

    Args:
        in_channel (int): Channel dimension of the input.
        X (torch.Tensor): Input batch of images of shape: (B, C, H, W).
        patch_size (int): Patch size.

    Returns:
        torch.Tensor: Patchified batch of images of shape: (B, N, P * P * C).
    """

    assert X.shape[2] == X.shape[3] and X.shape[2] % patch_size == 0

    h = w = X.shape[2] // patch_size
    X = X.reshape(shape=(X.shape[0], in_channel, h, patch_size, w, patch_size))

    X = torch.einsum("nchpwq->nhwpqc", X)
    X = X.reshape(shape=(X.shape[0], h * w, patch_size**2 * in_channel))

    return X


def unpatchify_image(X: torch.Tensor, patch_size: int, in_channel: int) -> torch.Tensor:
    """
    Unpatchify an input into the original image shape.

    Args:
        X (torch.Tensor): Patchified batch of images of shape: [B, N, L]
        or [B, N, C, P, P]
        patch_size (int): Patch size.
        in_channel (int): Channel dimension of the input.

    Returns:
        torch.Tensor: Original image-sized batch of images of shape: [B, C, H, W]
    """

    h = w = int(X.shape[1] ** 0.5)
    assert h * w == X.shape[1]

    if len(X.shape) == 3:
        X = X.reshape(shape=(X.shape[0], h, w, patch_size, patch_size, in_channel))

    elif len(X.shape) == 5:
        X = X.reshape(shape=(X.shape[0], h, w, X.shape[3], X.shape[4], X.shape[2]))

    X = torch.einsum("nhwpqc->nchpwq", X)
    X = X.reshape(shape=(X.shape[0], in_channel, h * patch_size, h * patch_size))

    return X


# ==================================================================================
# Embedding
# ==================================================================================
class PositionEmbedding:
    """
    Position embedding utils.
    """

    @staticmethod
    def get_2d_sincos_pos_embed(
        embed_dim: int, grid_size: int, cls_token=False
    ) -> np.array:
        """
        2D sine-cosine position embedding.

        Args:
            embed_dim (int): Embedding dimension.
            grid_size (int): Grid height and width.

        Returns:
            (np.array): Position embedding [grid_size*grid_size, embed_dim] or
            [1+grid_size*grid_size, embed_dim] (with or without cls_token)
        """

        grid_h = np.arange(grid_size, dtype=np.float32)
        grid_w = np.arange(grid_size, dtype=np.float32)
        grid = np.meshgrid(grid_w, grid_h)  # here w goes first
        grid = np.stack(grid, axis=0)

        grid = grid.reshape([2, 1, grid_size, grid_size])
        pos_embed = PositionEmbedding.get_2d_sincos_pos_embed_from_grid(embed_dim, grid)

        if cls_token:
            pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)

        return pos_embed

    @staticmethod
    def get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid) -> np.array:
        """
        Get the 2d sin-cosine position embedding from the provided grid.

        Args:
            embed_dim (int): Embedding dimension.
            grid (np.meshgrid): Grid height and width.

        Returns:
            (np.array): 2d sin-cosine position embedding
        """

        assert embed_dim % 2 == 0

        # use half of dimensions to encode grid_h
        emb_h = PositionEmbedding.get_1d_sincos_pos_embed_from_grid(
            embed_dim // 2, grid[0]
        )  # (H*W, D/2)
        emb_w = PositionEmbedding.get_1d_sincos_pos_embed_from_grid(
            embed_dim // 2, grid[1]
        )  # (H*W, D/2)

        emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)

        return emb

    @staticmethod
    def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.array) -> np.array:
        """
        Get the 1d sin-cosine position embedding from the provided grid.

        Args:
            embed_dim (int): output dimension for each position
            pos (np.array): a list of positions to be encoded: size (M,)

        Returns:
            (np.array): 1d sin-cosine position embedding.
        """

        assert embed_dim % 2 == 0
        omega = np.arange(embed_dim // 2, dtype=float)
        omega /= embed_dim / 2.0
        omega = 1.0 / 10000**omega  # (D/2,)

        pos = pos.reshape(-1)  # (M,)
        out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

        emb_sin = np.sin(out)  # (M, D/2)
        emb_cos = np.cos(out)  # (M, D/2)

        emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
        return emb


# ==================================================================================
# Attention
# ==================================================================================
class CrossAttention(nn.Module):
    """
    Cross Attention mechanism.
    """

    def __init__(
        self,
        embed_dim_input: int,
        embed_dim_context: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        """
        Constructor for the cross attention mechanism.

        Args:
            embed_dim_input (int): dimension of the input embedding
            embed_dim_context (int): dimension of the context/conditional
            information embedding
            num_heads (int): number of attention heads
            qkv_bias (bool): whether to add bias for the Q,K, and V matrices or not
            attn_drop (float): attention dropout
            proj_drop (float): projection dropout
        """
        super(CrossAttention, self).__init__()

        self.num_heads = num_heads
        self.head_dim = embed_dim_input // num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(embed_dim_input, embed_dim_input, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim_context, embed_dim_input, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim_context, embed_dim_input, bias=qkv_bias)
        self.out_proj = nn.Linear(embed_dim_input, embed_dim_input)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Apply Cross Attention as softmax(Q_X * K_Y^T / sqrt(d)) * V_Y

        Args:
            X (torch.Tensor): feature embedding of the input
            Y (torch.Tensor): feature embedding of the context/conditional information

        Returns:
            (torch.Tensor) result of the cross attention between input
            and context/conditional information
        """

        B, N, L = X.shape
        interim_shape = (B, N, self.num_heads, self.head_dim)

        q = self.q_proj(X).view(interim_shape).transpose(1, 2)
        k = self.k_proj(Y).view(interim_shape).transpose(1, 2)
        v = self.v_proj(Y).view(interim_shape).transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        XY = (attn @ v).transpose(1, 2).reshape(B, -1, L)
        XY = self.out_proj(XY)
        XY = self.proj_drop(XY)

        return XY


class CrossAttentionBlock(nn.Module):
    """
    Cross Attention Block adapted from:
    https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/crossvit.py
    """

    def __init__(
        self,
        num_patches: int,
        embed_dim_input: int,
        embed_dim_context: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer=nn.GELU,
        norm_input=nn.Module,
        norm_context=nn.Module,
        norm_input_name: str = "LayerNorm",
        norm_context_name: str = "LayerNorm",
    ):
        """
        Constructor for the cross attention block.

        Args:
            embed_dim_input (int): dimension of the input embedding
            embed_dim_context (int): dimension of the context/conditional
            information embedding
            num_heads (int): number of attention heads
            qkv_bias (bool): whether to add bias for the Q,K, and V matrices or not
            attn_drop (float): attention dropout
            proj_drop (float): projection dropout
            proj_drop (float): projection dropout
            norm_input (nn.Module): normalization layer for the input
            norm_context (nn.Module): normalization layer for the context/conditional
            information
        """

        super().__init__()

        if norm_input_name == "NoNorm":
            self.norm_input = nn.Identity()

        elif norm_input_name == "LayerNorm":
            self.norm_input = norm_input(embed_dim_input)

        elif norm_input_name == "InstanceNorm":
            self.norm_input = norm_input(num_patches)

        else:
            raise ValueError(f"Normalization layer {norm_input_name} is not supported.")

        if norm_context_name == "NoNorm":
            self.norm_context = nn.Identity()

        elif norm_context_name == "LayerNorm":
            self.norm_context = norm_context(embed_dim_context)

        elif norm_context_name == "InstanceNorm":
            self.norm_context = norm_context(num_patches)

        else:
            raise ValueError(
                f"Normalization layer {norm_context_name} is not supported."
            )

        self.attn = CrossAttention(
            embed_dim_input=embed_dim_input,
            embed_dim_context=embed_dim_context,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )

        self.mlp = Mlp(
            in_features=embed_dim_input,
            hidden_features=int(embed_dim_input * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        # NOTE: drop path for stochastic depth, we shall see if this is better
        # than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, X: torch.Tensor, Y: torch.Tensor = None) -> torch.Tensor:
        """
        Apply Cross Attention as:   CA(X, Y) = softmax(Q(X) * K(Y)^T / sqrt(d)) * V(Y)
        and residual connection as: X = X + CA(X, Y)

        Args:
            X (torch.Tensor): feature embedding of the input
            Y (torch.Tensor): feature embedding of the context/conditional information

        Returns:
            (torch.Tensor) result of cross attention between input and
            context/conditional information plus residual
            connection of input
        """

        if Y is not None:
            X = X + self.drop_path(self.attn(self.norm_input(X), self.norm_context(Y)))
            X = X + self.drop_path(self.mlp(self.norm_input(X)))

        return X


# ==================================================================================
# Encoder
# ==================================================================================
class ViT(nn.Module):
    """
    Cross-attention based Vision Transformer encoder.
    """

    def __init__(
        self,
        input_size: int = 224,
        in_channel: int = 3,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer: Callable = partial(nn.LayerNorm, eps=1e-6),
    ):
        """
        Constructor.

        Args:
            input_size (int): Input size. Defaults to 224.
            in_channel (int): Number of input channels. Defaults to 3.
            patch_size (int): Patch size. Defaults to 16.
            embed_dim (int): Embedding dimension. Defaults to 768.
            depth (int): Depth of the model. Defaults to 12.
            num_heads (int): Number of heads. Defaults to 12.
            mlp_ratio (float): MLP ratio. Defaults to 4.0.
            qkv_bias (bool): QKV bias. Defaults to True.
            norm_layer (Callable): Normalization layer.
                Defaults to partial(nn.LayerNorm, eps=1e-6).
        """
        super(ViT, self).__init__()

        # Store the object attributes
        self.input_size = input_size
        self.in_channel = in_channel
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.norm_layer = norm_layer

        # Create the patch embedding
        self.patch_embed = PatchEmbed(
            self.input_size, self.patch_size, self.in_channel, self.embed_dim
        )
        self.num_patches = self.patch_embed.num_patches

        # Create the CLS token and the position embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))  # CLS Token
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, embed_dim), requires_grad=True
        )  # Create the position embedding, could be frozen as well if wanted by
        # setting requires_grad=False

        # Initialize the normalization layer
        if self.norm_layer == "nn.LayerNorm":
            self.norm_layer = partial(nn.LayerNorm, eps=1e-6)

        # Create the cross-attention blocks
        self.blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    num_patches=self.num_patches + 1,
                    embed_dim_input=embed_dim,
                    embed_dim_context=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=self.qkv_bias,
                    norm_input=self.norm_layer,
                    norm_context=self.norm_layer,
                )
                for i in range(self.depth)
            ]
        )

        # Create the normalization layer
        self.norm = self.norm_layer(embed_dim)

        # Initialize the encoder's weights
        self.initialize_weights()

    def initialize_weights(self):
        """
        Initialize the weights of the encoder.
        """

        # Initialize pos_embed by sin-cos embedding
        pos_embed = PositionEmbedding.get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.num_patches**0.5), cls_token=True
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02)
        torch.nn.init.normal_(self.cls_token, std=0.02)

        # Initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """
        Initialize nn.Linear and nn.LayerNorm.

        :param m: Module to initialize
        """

        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)

            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_input_size(self) -> int:
        """
        Get the input size of the encoder.
        """
        return self.input_size

    def get_patch_size(self) -> int:
        """
        Get the patch size of the encoder.
        """
        return self.patch_size

    def get_in_channel(self) -> int:
        """
        Get the number of input channels of the encoder.
        """
        return self.in_channel

    def get_embed_dim(self) -> int:
        """
        Get the embedding dimension of the encoder.
        """
        return self.embed_dim

    def forward(self, X: torch.Tensor, X_style: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the encoder.

        Args:
            X (torch.Tensor): a 4d image tensor of shape [B, C, H, W]
            X_style (torch.Tensor): another 4d image tensor of shape [B, C, H, W] which
                style should be transferred to X

        Returns:
            Tuple(torch.Tensor): the output embeddings of the encoder
        """

        assert X.ndim == 4, "Input X must be four dimensional [B, C, H, W]"

        # Embed patches
        X, X_style = self.patch_embed(X), self.patch_embed(X_style)

        # Append cls token
        cls_tokens = self.cls_token.expand(X.shape[0], -1, -1)
        X = torch.cat((cls_tokens, X), dim=1)
        X_style = torch.cat((cls_tokens.clone(), X_style), dim=1)

        # Add the pos embed
        X = X + self.pos_embed
        X_style = X_style + self.pos_embed

        # Apply the cross-attention blocks to do the style transfer
        X_stylized_X = X.clone()
        X_stylized_Y = X_style.clone()
        for i, blk in enumerate(self.blocks):
            X = blk(X, X)
            X_style = blk(X_style, X_style)

            X_stylized = blk(X_stylized_X, X_stylized_Y)
            X_stylized_X = blk(X, X_stylized)
            X_stylized_Y = X_style.clone()

        # Apply the normalization and store the output embedding of the encoder
        X, X_style, X_stylized = self.norm(X), self.norm(X_style), self.norm(X_stylized)

        # Return the embeddings
        return X, X_style, X_stylized


def prepare_encoder(backbone: str = "base", **kwargs) -> nn.Module:
    """
    Prepare the encoder with the specified backbone.

    Args:
        backbone (str): Backbone model name ("tiny", "small", "base", etc.).
        Defaults to "base".

        kwargs: Additional keyword arguments.
            - input_size (int): Input size. Defaults to 224.
            - in_channel (int): Number of input channels. Defaults to 3.
            - encoder_patch_size (int): Patch size. Defaults to 16.
            - encoder_embed_dim (int): Embedding dimension. Defaults to 768.
            - encoder_depth (int): Depth of the model. Defaults to 12.
            - encoder_num_heads (int): Number of heads. Defaults to 12.
            - encoder_mlp_ratio (float): MLP ratio. Defaults to 4.0.
            - encoder_qkv_bias (bool): QKV bias. Defaults to True.
            - encoder_norm_layer (Union[nn.Module, Callable]): Normalization layer.
            Defaults to partial(nn.LayerNorm, eps=1e-6).

    Returns:
        VisionTransformer: Vision Transformer model.
    """
    # Check the input types
    assert isinstance(backbone, str), "Backbone must be a string"

    if (
        backbone == "tiny"
        or backbone == "vit_tiny"
        or backbone == "vit_tiny_patch16_224"
    ):
        # Tiny ViT: input_size = 224, in_channel = 3, patch_size = 16, embed_dim = 192,
        # depth = 12, num_heads = 3, mlp_ratio = 4.0, norm_layer = 'nn.LayerNorm'
        return ViT(
            input_size=kwargs.get("input_size", 224),
            in_channel=kwargs.get("in_channel", 3),
            patch_size=kwargs.get("encoder_patch_size", 16),
            embed_dim=kwargs.get("encoder_embed_dim", 192),
            depth=kwargs.get("encoder_depth", 12),
            num_heads=kwargs.get("encoder_num_heads", 3),
            mlp_ratio=kwargs.get("encoder_mlp_ratio", 4.0),
            qkv_bias=kwargs.get("encoder_qkv_bias", True),
            norm_layer=kwargs.get(
                "encoder_norm_layer", partial(nn.LayerNorm, eps=1e-6)
            ),
        )

    elif (
        backbone == "small"
        or backbone == "vit_small"
        or backbone == "vit_small_patch16_224"
    ):
        # Small ViT: input_size = 224, in_channel = 3, patch_size = 16, embed_dim = 384,
        # depth = 12, num_heads = 6, mlp_ratio = 4.0, norm_layer = 'nn.LayerNorm'
        return ViT(
            input_size=kwargs.get("input_size", 224),
            in_channel=kwargs.get("in_channel", 3),
            patch_size=kwargs.get("encoder_patch_size", 16),
            embed_dim=kwargs.get("encoder_embed_dim", 384),
            depth=kwargs.get("encoder_depth", 12),
            num_heads=kwargs.get("encoder_num_heads", 6),
            mlp_ratio=kwargs.get("encoder_mlp_ratio", 4.0),
            qkv_bias=kwargs.get("encoder_qkv_bias", True),
            norm_layer=kwargs.get(
                "encoder_norm_layer", partial(nn.LayerNorm, eps=1e-6)
            ),
        )

    if (
        backbone == "base"
        or backbone == "vit_base"
        or backbone == "vit_base_patch16_224"
    ):
        # Base ViT: input_size = 224, in_channel = 3, patch_size = 16, embed_dim = 768,
        # depth = 12, num_heads = 12, mlp_ratio = 4.0, norm_layer = 'nn.LayerNorm'
        return ViT(
            input_size=kwargs.get("input_size", 224),
            in_channel=kwargs.get("in_channel", 3),
            patch_size=kwargs.get("encoder_patch_size", 16),
            embed_dim=kwargs.get("encoder_embed_dim", 768),
            depth=kwargs.get("encoder_depth", 12),
            num_heads=kwargs.get("encoder_num_heads", 12),
            mlp_ratio=kwargs.get("encoder_mlp_ratio", 4.0),
            qkv_bias=kwargs.get("encoder_qkv_bias", True),
            norm_layer=kwargs.get(
                "encoder_norm_layer", partial(nn.LayerNorm, eps=1e-6)
            ),
        )

    elif (
        backbone == "large"
        or backbone == "vit_large"
        or backbone == "vit_large_patch16_224"
    ):
        # Large ViT: input_size = 224, in_channel = 3, patch_size = 16,
        # embed_dim = 1024, depth = 24, num_heads = 16, mlp_ratio = 4.0,
        # norm_layer = 'nn.LayerNorm'
        return ViT(
            input_size=kwargs.get("input_size", 224),
            in_channel=kwargs.get("in_channel", 3),
            patch_size=kwargs.get("encoder_patch_size", 16),
            embed_dim=kwargs.get("encoder_embed_dim", 1024),
            depth=kwargs.get("encoder_depth", 24),
            num_heads=kwargs.get("encoder_num_heads", 16),
            mlp_ratio=kwargs.get("encoder_mlp_ratio", 4.0),
            qkv_bias=kwargs.get("encoder_qkv_bias", True),
            norm_layer=kwargs.get(
                "encoder_norm_layer", partial(nn.LayerNorm, eps=1e-6)
            ),
        )

    elif (
        backbone == "huge"
        or backbone == "vit_huge"
        or backbone == "vit_huge_patch14_224"
    ):
        # Huge ViT: input_size = 224, in_channel = 3, patch_size = 14, embed_dim = 1280,
        # depth = 32, num_heads = 16, mlp_ratio = 4.0, norm_layer = 'nn.LayerNorm'
        return ViT(
            input_size=kwargs.get("input_size", 224),
            in_channel=kwargs.get("in_channel", 3),
            patch_size=kwargs.get("encoder_patch_size", 14),
            embed_dim=kwargs.get("encoder_embed_dim", 1280),
            depth=kwargs.get("encoder_depth", 32),
            num_heads=kwargs.get("encoder_num_heads", 16),
            mlp_ratio=kwargs.get("encoder_mlp_ratio", 4.0),
            qkv_bias=kwargs.get("encoder_qkv_bias", True),
            norm_layer=kwargs.get(
                "encoder_norm_layer", partial(nn.LayerNorm, eps=1e-6)
            ),
        )

    else:
        # Create a custom ViT encoder model
        return ViT(
            input_size=kwargs.get("input_size", 224),
            in_channel=kwargs.get("in_channel", 3),
            patch_size=kwargs.get("encoder_patch_size", 16),
            embed_dim=kwargs.get("encoder_embed_dim", 768),
            depth=kwargs.get("encoder_depth", 12),
            num_heads=kwargs.get("encoder_num_heads", 12),
            mlp_ratio=kwargs.get("encoder_mlp_ratio", 4.0),
            qkv_bias=kwargs.get("encoder_qkv_bias", True),
            norm_layer=kwargs.get(
                "encoder_norm_layer", partial(nn.LayerNorm, eps=1e-6)
            ),
        )


def prepare_vgg_encoder() -> nn.Module:
    """
    Prepare the VGG19 encoder.

    Returns:
        nn.Module: VGG19 model.
    """

    return timm.create_model("vgg19", pretrained=True, features_only=True)


# ==================================================================================
# Stylizing ViT
# ==================================================================================
class StylizingViTNet(nn.Module):
    def __init__(self, backbone: str = "base", train: bool = False, **kwargs):
        """
        Initialize the StylizingViT model.

        Args:
            backbone (str): The backbone architecture of the model
            ("tiny", "small", "base", etc.). Defaults to "base".
            train (bool): Whether the model is in training mode. Defaults to False.

            **kwargs: Additional parameters for the model, such as:
                - input_size (int, optional): Input size. Defaults to 224.
                - in_channel (int, optional): Number of input channels. Defaults to 3.
                - encoder_patch_size (int, optional): Patch size. Defaults to 16.
                - encoder_embed_dim (int, optional): Embedding dimension.
                Defaults to 768.
                - encoder_depth (int, optional): Depth of the model. Defaults to 12.
                - encoder_num_heads (int, optional): Encoder number of heads.
                Defaults to 12.
                - encoder_mlp_ratio (float, optional): Encoder MLP ratio.
                Defaults to 4.0.
                - encoder_qkv_bias (bool, optional): Encoder QKV bias. Defaults to True.
                - encoder_norm_layer (Callable, optional): Encoder normalization layer.
                Defaults to partial(nn.LayerNorm, eps=1e-6).
                - bottleneck_mlp_ratio (float, optional): Encoder MLP ratio.
                Defaults to 4.0.
                - bottleneck_act_layer (nn.Module, optional): Encoder MLP activation
                layer. Defaults to nn.GELU.
                - bottleneck_bias (bool, optional): Encoder MLP bias. Defaults to True.
                - bottleneck_drop (float, optional): Encoder MLP dropout.
                Defaults to 0.0.
                - post_process_conv_kernel_size (int, optional): Kernel size of the
                post-processing convolution. Defaults to 5.
                - post_process_conv_padding (int, optional): Padding of the
                post-processing convolution. Defaults to 2.
                - post_process_conv_bias (bool, optional): Whether to use bias in the
                post-processing convolution. Defaults to False.
        """

        # Initialize the parent constructor
        super(StylizingViTNet, self).__init__()

        # Initialize the encoder
        self.encoder = prepare_encoder(backbone=backbone, **kwargs)

        # Store the object parameters
        self.training_mode = train
        self.in_channel = self.encoder.get_in_channel()
        self.patch_size = self.encoder.get_patch_size()
        self.embed_dim = self.encoder.get_embed_dim()

        # Initialize the vgg encoder when the model is in training mode
        if self.training_mode:
            self.vgg_encoder = prepare_vgg_encoder()
            self.vgg_encoder.requires_grad_(False)
            self.vgg_encoder.eval()

        # Define the bottleneck
        self.bottleneck = Mlp(
            in_features=self.embed_dim,
            hidden_features=int(
                self.embed_dim * kwargs.get("bottleneck_mlp_ratio", 4.0)
            ),
            act_layer=kwargs.get("bottleneck_act_layer", nn.GELU),
            bias=kwargs.get("bottleneck_bias", True),
            drop=kwargs.get("bottleneck_drop", 0.0),
        )

        # Define the post-convolution
        self.post_process_conv = nn.Conv2d(
            self.in_channel,
            self.in_channel,
            kernel_size=kwargs.get("post_process_conv_kernel_size", 5),
            padding=kwargs.get("post_process_conv_padding", 2),
            bias=kwargs.get("post_process_conv_bias", False),
        )

    def reconstruct_image(
        self, Z_a: torch.tensor, Z_s: torch.tensor, remove_cls: bool = True
    ) -> torch.tensor:
        """
        Infuse the given style feature embeddings with the given anatomical features
        via Matrix-Multiplication in a patch-wise manner.

        Args:
            Z_a (torch.tensor): Anatomical feature embeddings of the input image(s)
            Z_s (torch.tensor): Style feature embeddings of the input image(s)
            remove_cls (bool): Whether to remove the CLS token from the input tensors

        Returns:
            S (torch.tensor): Synthesized image(s) [B, C, H, W]
        """

        # Remove the CLS token
        if remove_cls:
            Z_a = Z_a[:, 1:]  # [B, N, L]
            Z_s = Z_s[:, 1:]  # [B, N, L]

        # Reshape the input tensors to get the correct shape
        # for the matrix multiplication
        Z_a = Z_a.view(
            Z_a.size(0), Z_a.size(1), self.in_channel, self.patch_size, -1
        )  # [B, N, C, P, L]
        Z_s = Z_s.view(
            Z_s.size(0), Z_s.size(1), self.in_channel, -1, self.patch_size
        )  # [B, N, C, L, P]

        # Combine anatomical and style features for each patch of each sample
        # in the batch using matrix multiplication
        X_infused_patched = torch.matmul(Z_a, Z_s)  # [B, N, C, P, P]

        # Reshape the tensor to get the output image in the correct shape
        X_infused = unpatchify_image(
            X_infused_patched, patch_size=self.patch_size, in_channel=self.in_channel
        )  # [B, C, H, W]

        # Apply the post-processing convolution
        X_infused_post = self.post_process_conv(X_infused)

        # Return the infused image
        return X_infused_post

    def compute_loss(
        self,
        x: torch.Tensor,
        x_style: torch.Tensor,
        x_stylized: torch.Tensor,
        x_recon: torch.Tensor,
        x_style_recon: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the the individual loss terms, i.e. the identity, consistency,
        anatomical, and style loss.

        Args:
            x (torch.Tensor): Original image tensor of shape.
            x_style (torch.Tensor): Style image tensor of shape.
            x_stylized (torch.Tensor): Stylized image tensor of shape.
            x_recon (torch.Tensor): Reconstructed image tensor of shape.
            x_style_recon (torch.Tensor): Style reconstructed image tensor of shape.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple
            containing the identity loss, consistency loss, anatomical loss,
            and style loss.
        """

        # Check the inputs
        assert isinstance(x, torch.Tensor), "Input x must be a torch.Tensor."
        assert isinstance(
            x_style, torch.Tensor
        ), "Input x_style must be a torch.Tensor."
        assert isinstance(
            x_stylized, torch.Tensor
        ), "Input x_stylized must be a torch.Tensor."
        assert isinstance(
            x_recon, torch.Tensor
        ), "Input x_recon must be a torch.Tensor."
        assert isinstance(
            x_style_recon, torch.Tensor
        ), "Input x_style_recon must be a torch.Tensor."
        assert x.dim() == 4, "Input x must have 4 dimensions (B, C, H, W)."
        assert x_style.dim() == 4, "Input x_style must have 4 dimensions (B, C, H, W)."
        assert (
            x_stylized.dim() == 4
        ), "Input x_stylized must have 4 dimensions (B, C, H, W)."
        assert x_recon.dim() == 4, "Input x_recon must have 4 dimensions (B, C, H, W)."
        assert (
            x_style_recon.dim() == 4
        ), "Input x_style_recon must have 4 dimensions (B, C, H, W)."

        # Pass the original, style, stylized, reconstructed, and style reconstructed
        # images through the vgg encoder
        z = self.vgg_encoder(x)
        z_style = self.vgg_encoder(x_style)
        z_stylized = self.vgg_encoder(x_stylized)
        z_recon = self.vgg_encoder(x_recon)
        z_style_recon = self.vgg_encoder(x_style_recon)

        # Compute the identity loss between the original and reconstructed images
        identity_loss = compute_identity_loss(x, x_recon) + compute_identity_loss(
            x_style, x_style_recon
        )

        # Compute the anatomical and style loss
        for i in range(len(z)):
            if i == 0:
                anatomical_loss = compute_anatomical_loss(z[i], z_stylized[i])
                style_loss = compute_style_loss(z_style[i], z_stylized[i])

            else:
                anatomical_loss += compute_anatomical_loss(z[i], z_stylized[i])
                style_loss += compute_style_loss(z_style[i], z_stylized[i])

        # Compute the consistncy loss
        consistency_loss = compute_consistency_loss(
            z[0], z_recon[0]
        ) + compute_consistency_loss(z_style[0], z_style_recon[0])

        for i in range(1, len(z)):
            consistency_loss += compute_consistency_loss(
                z[i], z_recon[i]
            ) + compute_consistency_loss(z_style[i], z_style_recon[i])

        # Create a Loss object to store the individual losses
        loss = Loss(
            identity=identity_loss,
            consistency=consistency_loss,
            anatomical=anatomical_loss,
            style=style_loss,
        )

        # Return the loss
        return loss

    def forward(
        self, x: torch.tensor, x_style: torch.tensor = None
    ) -> Tuple[torch.tensor, torch.tensor, torch.tensor]:
        """
        Forward pass of the StylizingViT model.

        Args:
            x (torch.tensor): Input image tensor of shape (B, C, H, W).
            x_style (torch.tensor, optional): Style image tensor of shape (B, C, H, W).
            If None, the style image is generated by rolling the input tensor.

        Returns:
            Union[torch.tensor, Tuple[torch.tensor, torch.tensor]]: The stylized image
            tensor of shape (B, C, H, W) if in evaluation mode, or a tuple containing
            the loss and the reconstructed image tensor of shape (B, C, H, W)
            if in training mode.
        """

        # Check the inputs
        assert isinstance(x, torch.Tensor), "Input x must be a torch.Tensor."
        assert isinstance(
            x_style, (torch.Tensor, type(None))
        ), "Style input x_style must be a torch.Tensor or None."
        assert x.dim() == 4, "Input x must be a 4D tensor (B, C, H, W)."
        if x_style is not None:
            assert (
                x_style.dim() == 4
            ), "Style input x_style must have 4 dimensions (B, C, H, W)."

        # Prepare the style images if not provided
        if x_style is None:
            x_style = x.clone().roll(shifts=-1, dims=0)

        # Pass the input through the encoder
        # x, x_style: (B, C, H, W) -> z, z_style, z_stylized: (B, N, L)
        z, z_style, z_stylized = self.encoder(x, x_style)

        # Pass the stylized embeddings through the MLP-bottleneck
        # z_stylized: (B, N, L) -> z_stylized: (B, N, L)
        z_stylized = self.bottleneck(z_stylized)

        # Prepare the reconstruction by halving the stylized latent representation
        # z_stylized: (B, N, L) -> z_stylized_a: (B, N, L/2), z_stylized_b: (B, N, L/2)
        z_stylized_a, z_stylized_b = z_stylized.chunk(2, dim=-1)

        # Reconstruct the stylized image
        # z_stylized_a:(B, N, L/2) @ z_stylized_b:(B, N, L/2) ->
        # -> x_stylized: (B, C, H/P, W/P) -> x_stylized: (B, C, H, W)
        x_stylized = self.reconstruct_image(z_stylized_a, z_stylized_b)

        # When in training mode, compute the losses
        if self.training_mode:
            # Pass the encoded embeddings through the MLP-bottleneck
            # z, z_style: (B, N, L) -> z, z_style: (B, N, L)
            z = self.bottleneck(z)
            z_style = self.bottleneck(z_style)

            # Prepare the reconstruction by halving the encoded latent representation
            # z, z_style: (B, N, L) -> z_a: (B, N, L/2), z_b: (B, N, L/2)
            z_a, z_b = z.chunk(2, dim=-1)
            z_style_a, z_style_b = z_style.chunk(2, dim=-1)

            # Reconstruct the orginal image and the style image
            # z_a:(B, N, L/2) @ z_b:(B, N, L/2) ->
            # -> z_reconstructed: (B, C, H/P, W/P) ->
            # -> x_reconstructed: (B, C, H, W)
            x_recon = self.reconstruct_image(z_a, z_b)
            x_style_recon = self.reconstruct_image(z_style_a, z_style_b)

            # compute the loss terms
            loss = self.compute_loss(x, x_style, x_stylized, x_recon, x_style_recon)

            # Return the losses and the reconstructed images
            return loss, x_recon

        # Return the stylized images
        return x_stylized
