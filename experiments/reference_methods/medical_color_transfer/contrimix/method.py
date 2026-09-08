"""
ContriMix: Scalable stain color augmentation for domain generalization without domain labels in digital pathology
Method Implementation

Adapted from: https://gitlab.com/huutan86/intraminibatch_permutation_drit
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import numpy as np
from timm.scheduler import CosineLRScheduler

from experiments.data import create_dataset
from experiments.utils.training import (
    get_resume_epoch,
    save_latest_checkpoint,
    rename_latest_to_final,
    save_model,
)

from .net import ContriMixModel


class GaussianNoiseAdder(nn.Module):
    """Adds Gaussian noise to images (from official ContriMix implementation).
    
    Used as data augmentation during training with noise_std=0.02.
    """
    def __init__(self, noise_std: float = 0.02):
        super().__init__()
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            noise = torch.randn_like(x) * self.noise_std
            return (x + noise).clamp(0, 1)
        return x

class ContriMixMethod:
    """
    ContriMix Method for stain color augmentation / style transfer.
    """

    def __init__(
        self,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        self.network = None
        self.for_training = for_training
        self.device = device
        self.config = self.get_default_config()
        
        # Initialize
        if pretrained_weights and Path(pretrained_weights).exists():
           self._initialize_network(Path(pretrained_weights))
        elif for_training:
            # Initialize fresh network
            self.network = ContriMixModel(
                num_attr_vectors=self.config['num_attr_vectors'],
                downsampling_factor=self.config['downsampling_factor']
            )
            self.network.to(self.device)
        else:
            raise ValueError("Must provide valid pretrained_weights for inference or set for_training=True")

    def get_default_config(self) -> dict:
        """Hyperparameters from official implementation.
        
        Loss weights from tcga_do_all_unlabeled_contrimix_dp.py:
        - attr_cons=0.1, self_recon=0.6, cont_cons=0.2
        - entropy=0.0, cont_corr=0.05, attr_similarity=0.05
        """
        return {
            'learning_rate': 1e-4,
            'weight_decay': 1e-2,
            'batch_size': 32, 
            'epochs': 30,  # Default from script_utils.py
            'save_interval': 5,
            'num_warmup_steps': 3,  # From official training script
            
            # Model Params
            'img_size': 224,
            'num_attr_vectors': 16,
            'downsampling_factor': 4,
            'num_mixing_per_image': 2,  # Default from script_utils.py (can be 2-3)
            
            # Loss weights (from tcga_do_all_unlabeled_contrimix_dp.py)
            'w_self_recon': 0.6,
            'w_attr_cons': 0.1,
            'w_cont_cons': 0.2,
            'w_attr_sim': 0.05,
            'w_cont_corr': 0.05,  # Content correlation loss weight
            'w_entropy': 0.0,  # Entropy loss (disabled by default)
        }

    @staticmethod
    def get_native_image_size() -> int:
        return 224
        
    def _initialize_network(self, weights_path: Path):
        print(f"Loading ContriMix model from {weights_path}")
        self.network = ContriMixModel(
            num_attr_vectors=self.config['num_attr_vectors'],
            downsampling_factor=self.config['downsampling_factor']
        )
        state_dict = torch.load(weights_path, map_location=self.device)
        self.network.load_state_dict(state_dict)
        self.network.to(self.device)
        
        if not self.for_training:
            self.network.eval()
            for param in self.network.parameters():
                param.requires_grad = False
                
    def __call__(self, content, style):
        """
        Inference / Style Transfer.
        """
        if self.network is None:
            raise RuntimeError("Network not initialized.")
            
        self.network.eval()
        with torch.no_grad():
            output = self.network(content, style)
            
        return output.clamp(0, 1)

    def _compute_self_recon_loss(self, self_recon_ims: torch.Tensor, expected_ims: torch.Tensor) -> torch.Tensor:
        """
        Robust L1 Loss from official implementation:
        0.2 * mean(quantile_90_per_sample) + 0.8 * global_mean_L1
        
        Official code:
            l1_pixel_wise = abs(abs_recon - abs_orig)
            l1_90_per = torch.quantile(l1_pixel_wise, 0.9, dim=(1,2,3))
            return 0.2 * l1_90_per.mean() + 0.8 * l1_pixel_wise.mean()
        """
        # Pixel-wise L1 difference
        l1_pixel_wise = torch.abs(self_recon_ims - expected_ims)
        
        # 90th percentile per sample (across C, H, W dimensions)
        # For 4D tensor [B, C, H, W], compute quantile over dims (1, 2, 3)
        l1_90_per = torch.quantile(
            l1_pixel_wise.view(l1_pixel_wise.size(0), -1),
            q=0.9,
            dim=1
        )
        
        # Robust L1: weighted combination
        return 0.2 * l1_90_per.mean() + 0.8 * l1_pixel_wise.mean()

    def _compute_attr_similarity_loss(self, za: torch.Tensor, za_targets: torch.Tensor) -> torch.Tensor:
        """
        Maximize distance between attributes using Gaussian-like kernel.
        """
        _TEMPERATURE_PARAM = 0.1
        
        # za: [B, D, L] where D is channels (3*k^2), L is num_stain_vectors
        # za_targets: [M, B, D, L]
        # We process each sample's attributes against its augmentations
        
        # In official code:
        # za: (#samples, #attr dims, #attrs) -> [B, D, L]
        # za_targets: (#augs, #samples, #attr dims, #attrs) -> [M, B, D, L]
        
        za_expanded = za.unsqueeze(0) # [1, B, D, L]
        
        # Concatenate original attributes with target attributes (augmentations)
        all_zas = torch.cat([za_expanded, za_targets], dim=0) # [M+1, B, D, L]
        
        # Permute to: [#samples, #augs+1, #attr dims, #attrs] -> [B, M+1, D, L]
        all_zas = all_zas.permute(1, 0, 2, 3)
        
        # Reshape to flatten dims: [B, M+1, D*L]
        all_zas_reshaped = all_zas.reshape(all_zas.size(0), all_zas.size(1), -1)
        
        # Compute pairwise distance between all pairs of (original + augmentations)
        # shape [B, M+1, 1, D*L] vs [B, 1, M+1, D*L] -> [B, M+1, M+1]
        dist_matrix = torch.cdist(all_zas_reshaped, all_zas_reshaped, p=2)
        
        # Mask diagonal
        diag_mask = torch.eye(dist_matrix.size(1), dtype=torch.bool, device=dist_matrix.device).expand(
            dist_matrix.size(0), -1, -1
        )
        
        # Loss = mean(exp(-dist / T)) excluding diagonal
        heat_val = torch.exp(-dist_matrix / _TEMPERATURE_PARAM)
        heat_val_masked = heat_val.masked_fill(diag_mask, 0)
        
        # Mean over non-diagonal elements
        # (M+1)*(M+1) - (M+1) = (M+1)*M elements
        num_elements = dist_matrix.size(1) * (dist_matrix.size(1) - 1)
        if num_elements > 0:
            return heat_val_masked.sum() / (dist_matrix.size(0) * num_elements)
        return torch.tensor(0.0, device=za.device)

    def _compute_attr_consistency_loss(self, x_mixed: torch.Tensor, expected_zas: torch.Tensor) -> torch.Tensor:
        """L1 consistency for attributes."""
        zas_recon = self.network.attr_enc(x_mixed)
        return nn.functional.l1_loss(zas_recon, expected_zas)

    def _compute_content_consistency_loss(self, x_mixed: torch.Tensor, expected_zc: torch.Tensor) -> torch.Tensor:
        """L1 consistency for content."""
        # expected_zc: [B, D, H, W]
        # x_mixed: [N, D, H, W] where N > B
        zcs_recon = self.network.cont_enc(x_mixed)
        
        # We need to match zc to the mixed images. 
        # The mixed images block is: [x_self_recon, x_mix_1, x_mix_2, ...]
        # In official code, expected_zc is repeated to match
        
        # Reshape zcs_recon to [num_mixed, B, ...] but here we just concatenated everything in batch dim
        # So we repeat expected_zc to match the batch size of x_mixed
        # Actually exact matching depends on how we constructed x_mixed.
        # If x_mixed construction is: [self_recon (B), mix_1 (B), mix_2 (B)...]
        # Then we repeat expected_zc (B) -> (B * (M+1))
        
        expected_zc_expanded = expected_zc.repeat(x_mixed.size(0) // expected_zc.size(0), 1, 1, 1)
        
        return nn.functional.l1_loss(zcs_recon, expected_zc_expanded)

    def _compute_content_correlation_loss(self, z_c: torch.Tensor, z_c_recon: torch.Tensor) -> torch.Tensor:
        """Content correlation loss from official implementation.
        
        Ensures reconstructed content features are correlated with original.
        Uses cosine similarity loss.
        """
        # Flatten spatial dimensions
        z_c_flat = z_c.view(z_c.size(0), -1)
        z_c_recon_flat = z_c_recon.view(z_c_recon.size(0), -1)
        
        # Compute cosine similarity
        cos_sim = F.cosine_similarity(z_c_flat, z_c_recon_flat, dim=1)
        
        # Loss = 1 - mean(cosine_similarity)
        return 1.0 - cos_sim.mean()

    def train(
        self,
        dataset_source: str = None,
        data_path: str = './data',
        checkpoint_path: str = None,
        final_model_path: str = None,
        seed_source: int = 42,
        accelerator=None,
        resume_from_checkpoint: bool = False,
        use_wandb: bool = False,
        **kwargs
    ):
        if self.network is None:
             raise RuntimeError("Network not initialized.")
        
        if accelerator is None:
            raise ValueError("Accelerator required.")
            
        # Paths
        final_model_path = Path(final_model_path)
        checkpoint_path = Path(checkpoint_path)
        final_model_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Transforms with Augmentation matching official implementation:
        # RandomRotation, RandomVerticalFlip, RandomHorizontalFlip, GaussianNoiseAdder(noise_std=0.02)
        transform = transforms.Compose([
            v2.Resize((self.config['img_size'], self.config['img_size'])),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(180),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])
        
        # Gaussian noise is added during training loop (after tensor conversion)
        self._gaussian_noise = GaussianNoiseAdder(noise_std=0.02)

        dataset = create_dataset(
            dataset_name=dataset_source,
            data_path=data_path,
            split='train',
            transform=transform,
            seed=seed_source
        )

        dataloader = DataLoader(
             dataset,
             batch_size=self.config['batch_size'],
             shuffle=True,
             num_workers=4,
             drop_last=True
        )
        
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        
        # Scheduler with warmup matching official: linear_schedule_with_warmup
        # Official uses num_warmup_steps=3, then linear decay
        # We use SequentialLR: LinearLR for warmup, then constant (or decay)
        num_warmup = self.config['num_warmup_steps']
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, 
            start_factor=1e-8,  # Start from near-zero
            end_factor=1.0,    # Ramp up to full LR
            total_iters=num_warmup
        )
        # After warmup, use constant LR (official uses linear decay but for short training constant is fine)
        main_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=1000000)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[num_warmup]
        )
        
        self.network, optimizer, dataloader, scheduler = accelerator.prepare(
            self.network, optimizer, dataloader, scheduler
        )

        start_epoch = 0
        if resume_from_checkpoint:
             try:
                accelerator.load_state(str(checkpoint_path))
                start_epoch = get_resume_epoch(checkpoint_path)
                accelerator.print(f"Resumed from epoch {start_epoch}")
             except Exception as e:
                accelerator.print(f"Failed to resume: {e}")

        self.network.train()
        
        for epoch in tqdm(range(start_epoch, self.config['epochs']), disable=not accelerator.is_main_process):
            epoch_loss = 0.0
            steps = 0
            
            for batch in dataloader:
                if isinstance(batch, (list, tuple)):
                    x_org = batch[0]
                else:
                    x_org = batch
                
                if x_org.shape[0] < 2:
                    continue

                with accelerator.accumulate(self.network):
                    # Apply Gaussian noise augmentation (official: noise_std=0.02)
                    x_org = self._gaussian_noise(x_org)
                    
                    # 1. Convert to Absorbance
                    x_org_abs = self.network.trans_to_abs(x_org)
                    
                    # 2. Extract Features (B samples)
                    z_c = self.network.cont_enc(x_org_abs)
                    z_a = self.network.attr_enc(x_org_abs)
                    
                    # 3. Generate Targets (Mixing)
                    # Use random indices with replacement [B, M]
                    # This allows mixing with any image in the batch
                    batch_size = x_org.shape[0]
                    num_mixing = self.config['num_mixing_per_image']
                    
                    mix_indices = torch.randint(
                        low=0, 
                        high=batch_size, 
                        size=(batch_size, num_mixing),
                        device=x_org_abs.device
                    )
                    
                    # Gather target attributes based on indices
                    # za: [B, D, L]
                    za_targets_list = []
                    for m in range(num_mixing):
                        # mix_indices[:, m] -> [B] indices for m-th mixing
                        idx = mix_indices[:, m]
                        za_targets_list.append(z_a[idx]) # [B, D, L]
                    
                    za_targets = torch.stack(za_targets_list, dim=0) # [M, B, D, L]

                    # 4. Generate All Images (Self Recon + Mixed)
                    
                    # Self Reconstruction
                    x_self_recon_abs = self.network.im_gen(z_c, z_a)
                    
                    # Mixed Reconstructions
                    # We process all mixings.
                    # Flatten batch for efficiency: [M*B, D, L]
                    za_targets_flat = za_targets.view(-1, *z_a.shape[1:]) # [M*B, D, L]
                    
                    # Repeat z_c: [M*B, D, ... ]
                    z_c_flat = z_c.repeat(num_mixing, 1, 1, 1) # [M*B, D, H, W]
                    
                    x_mixed_abs_flat = self.network.im_gen(z_c_flat, za_targets_flat)
                    
                    # Concatenate for consistency losses: [Self + Mixed]
                    # x_combined: [(1+M)*B, ...]
                    x_combined_abs = torch.cat([x_self_recon_abs, x_mixed_abs_flat], dim=0)

                    
                    # 5. Compute Losses
                    
                    # A. Self Reconstruction Loss (Robust L1)
                    loss_self_recon = self._compute_self_recon_loss(x_self_recon_abs, x_org_abs)
                    
                    # B. Attribute Similarity Loss (Diversity)
                    loss_attr_sim = self._compute_attr_similarity_loss(z_a, za_targets)
                    
                    # C. Attribute Consistency Loss
                    # We need expected attributes: [z_a (for self), za_targets (for mixed)]
                    za_targets_flat_for_cons = za_targets.view(-1, *z_a.shape[1:])
                    expected_zas = torch.cat([z_a, za_targets_flat_for_cons], dim=0)
                    loss_attr_cons = self._compute_attr_consistency_loss(x_combined_abs, expected_zas)
                    
                    # D. Content Consistency Loss
                    loss_cont_cons = self._compute_content_consistency_loss(x_combined_abs, z_c)
                    
                    # E. Content Correlation Loss (from official implementation)
                    # Compute reconstructed content from self-reconstructed absorbance
                    z_c_self_recon = self.network.cont_enc(x_self_recon_abs)
                    loss_cont_corr = self._compute_content_correlation_loss(z_c, z_c_self_recon)
                    
                    # Total Loss (matching official weights)
                    total_loss = (
                        self.config['w_self_recon'] * loss_self_recon +
                        self.config['w_attr_sim'] * loss_attr_sim +
                        self.config['w_attr_cons'] * loss_attr_cons +
                        self.config['w_cont_cons'] * loss_cont_cons +
                        self.config['w_cont_corr'] * loss_cont_corr
                    )

                    optimizer.zero_grad()
                    accelerator.backward(total_loss)
                    optimizer.step()
                    scheduler.step()
                
                epoch_loss += total_loss.item()
                steps += 1
            
            avg_loss = epoch_loss / steps if steps > 0 else 0
            
            accelerator.print(f"Epoch {epoch+1}/{self.config['epochs']}: Avg Loss {avg_loss:.4f}")
            if use_wandb and accelerator.is_main_process:
                accelerator.log({
                    'total_loss': avg_loss,
                    'self_recon': loss_self_recon.item(),
                    'cont_cons': loss_cont_cons.item(),
                    'attr_cons': loss_attr_cons.item(),
                    'attr_sim': loss_attr_sim.item(),
                    'cont_corr': loss_cont_corr.item()
                }, step=epoch+1)
            
            if (epoch + 1) % self.config['save_interval'] == 0:
                 meta = {'epoch': epoch + 1, 'loss': avg_loss}
                 save_latest_checkpoint(accelerator, checkpoint_path, metadata=meta)
        
        # Final Save
        final_meta = {'epoch': self.config['epochs'], 'loss': avg_loss, 'completed': True}
        save_latest_checkpoint(accelerator, checkpoint_path, metadata=final_meta)
        
        if accelerator.is_main_process:
             rename_latest_to_final(checkpoint_path)
             
        save_model(accelerator, self.network, final_model_path)
        accelerator.print(f"Saved model to {final_model_path}")
