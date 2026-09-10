"""
xAILab Bamberg
University of Bamberg

@description:
IEContrAST method implementation for reference methods framework
Based on official PyTorch implementation: https://github.com/HalbertCH/IEContraAST
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms
from torchvision.transforms import v2
from typing import Any, Dict, List, Optional
from tqdm import tqdm

from experiments.data import create_dataset
from experiments.utils.training import (
            get_resume_iteration,
            save_latest_checkpoint,
            rename_latest_to_final,
            save_model,
        )
from experiments.reference_methods.style_transfer.training_required.iecontrast.net import (
    IEContrASTNet, vgg, decoder, MultiDiscriminator
)


class IEContrASTMethod:
    """
    IEContrAST (Internal-external Contrastive Artistic Style Transfer) method.
    
    Paper: "Artistic Style Transfer with Internal-external Learning and Contrastive Learning"
    Authors: Haibo Chen, Lei Zhao, Zhizhong Wang, Huiming Zhang, Zhiwen Zuo, Ailin Li,
             Wei Xing, Dongming Lu
    Conference: NeurIPS 2021
    
    This method combines style-attentional networks (SANet) with contrastive learning
    to achieve high-quality artistic style transfer. It uses:
    - Internal learning: Self-reconstruction losses for content and style images
    - External learning: Cross-domain stylization with content and style losses
    - Contrastive learning: Feature-level contrastive losses for content and style
    - Adversarial training: Multi-scale discriminator for realistic outputs
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        """
        Initialize IEContrAST method.
        
        Args:
            alpha: Style strength (0=content only, 1=full stylization)
            pretrained_weights: Path to weights file
                - If for_training=True: Path to VGG encoder weights
                - If for_training=False: Path to full trained model checkpoint
            for_training: If True, initialize for training (freeze encoder, train decoder)
                          If False, initialize for inference (freeze all)
            device: Device to load model to ('cpu' or 'cuda')
        """
        self.alpha = alpha
        self.network = None
        self.discriminator = None
        self.is_initialized = False
        self.for_training = for_training
        self.device = device
        self.config = self.get_default_config()
        
        # Initialize network if weights provided
        if pretrained_weights is None or not Path(pretrained_weights).exists():
            raise ValueError("pretrained_weights must be provided to initialize the network")
        
        self._initialize_network(Path(pretrained_weights))
    
    def get_default_config(self) -> dict:
        """
        Get default configuration for IEContrAST.
        All hyperparameters match the official implementation exactly.
        """
        return {
            'alpha': 1.0,
            'learning_rate': 1e-4,
            'lr_decay': 5e-5,
            'batch_size': 12,  # Total batch (6 per dataset due to contrastive augmentation)
            'max_iter': 160000,
            'content_weight': 1.0,
            'style_weight': 1.0,
            'identity1_weight': 50.0,
            'identity2_weight': 1.0,
            'contrastive_weight_c': 0.3,
            'contrastive_weight_s': 0.3,
            'gan_weight': 5.0,
            'save_interval': 10000,
            # Discriminator optimizer config
            'd_learning_rate': 1e-4,
            'd_lr_decay': 5e-5,
            'd_beta1': 0.5,
            'd_beta2': 0.999,
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """
        Get the native image size that the model was trained with.
        IEContrAST uses 512x512 resize -> 256x256 crop during training.
        
        Returns:
            Native image size (256 for IEContrAST)
        """
        return 256

    def __call__(self, content, style, alpha=None):
        """
        Inference method for IEContrAST.
        
        Performs style transfer using the trained transform and decoder networks.
        
        Args:
            content: Content image tensor (B, 3, H, W) in [0, 1] range
            style: Style image tensor (B, 3, H, W) in [0, 1] range
            alpha: Style strength override (0=content only, 1=full style)
            
        Returns:
            Stylized image tensor (B, 3, H, W) in [0, 1] range
        """
        if self.network is None:
            raise RuntimeError("Network not initialized.")
        
        # Use instance alpha if not specified
        if alpha is None:
            alpha = self.alpha
        
        # Perform style transfer
        self.network.eval()
        with torch.no_grad():
            # Encode both inputs
            style_feats = self.network.encode_with_intermediate(style)
            content_feats = self.network.encode_with_intermediate(content)
            
            # Transform at relu4_1 and relu5_1 levels
            transformed = self.network.transform(
                content_feats[3], style_feats[3],
                content_feats[4], style_feats[4]
            )
            
            # Decode to image space
            output = self.network.decoder(transformed)
            
            # Alpha blending with original content if needed
            if alpha < 1.0:
                output = output * alpha + content * (1 - alpha)
        
        return output.clamp(0, 1)

    def _initialize_network(
        self,
        weights_path: Path,
    ):
        """
        Internal method to initialize network architecture and weights.
        
        Args:
            weights_path: Path to weights file
                - If self.for_training=True: VGG encoder weights only
                - If self.for_training=False: Full trained model checkpoint
        """
        
        if self.for_training:
            # Training mode: Load only VGG encoder weights
            print(f"Initializing IEContrAST for training with VGG from {weights_path}")
            vgg.load_state_dict(torch.load(weights_path, map_location='cpu'))
            self.network = IEContrASTNet(vgg, decoder, start_iter=0)
            
            # Freeze encoder, enable transform and decoder training
            for param in self.network.enc_1.parameters():
                param.requires_grad = False
            for param in self.network.enc_2.parameters():
                param.requires_grad = False
            for param in self.network.enc_3.parameters():
                param.requires_grad = False
            for param in self.network.enc_4.parameters():
                param.requires_grad = False
            for param in self.network.enc_5.parameters():
                param.requires_grad = False
            for param in self.network.transform.parameters():
                param.requires_grad = True
            for param in self.network.decoder.parameters():
                param.requires_grad = True
            
            # Create discriminator for training
            self.discriminator = MultiDiscriminator()
            for param in self.discriminator.parameters():
                param.requires_grad = True
            
            self.network.train()
            self.discriminator.train()
            self.is_initialized = True
            print("✓ IEContrAST initialized for training (encoder frozen, transform/decoder trainable)")
        else:
            # Inference mode: Load complete trained model
            print(f"Loading IEContrAST checkpoint from {weights_path}")
            self.network = IEContrASTNet(vgg, decoder, start_iter=0)
            state_dict = torch.load(weights_path, map_location=self.device)
            self.network.load_state_dict(state_dict)
            self.network.to(self.device)
            
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.eval()
            self.is_initialized = True
            print("✓ IEContrAST model loaded for inference (all weights frozen)")
            
    def train(
        self,
        dataset_source: str = None,
        dataset_reference: str = None,
        dataset_split_source: str = 'train',
        dataset_split_reference: str = 'train',
        data_path: str = './data',
        checkpoint_path: str = None,
        final_model_path: str = None,
        seed_source: int = 42,
        seed_reference: int = 42,
        accelerator=None,
        resume_from_checkpoint: bool = False,
        use_wandb: bool = False,
    ):
        """
        Train the IEContrAST network with contrastive learning and adversarial training.
        
        Args:
            dataset_source: Source dataset name (e.g., 'epistr')
            dataset_reference: Reference dataset name (e.g., 'epistr')
            dataset_split_source: Split for source dataset ('train', 'val', 'test')
            dataset_split_reference: Split for reference dataset
            data_path: Base path for datasets
            checkpoint_path: Checkpoint directory (e.g., /path/to/checkpoints/iecontrast/)
            final_model_path: Path for final model weights (e.g., /path/to/final_weights/model.pth)
            seed_source: Random seed for source dataset
            seed_reference: Random seed for reference dataset
            accelerator: Accelerator instance for distributed training
            resume_from_checkpoint: Whether to resume from latest checkpoint
            use_wandb: Whether to enable WandB tracking
        """
        if self.network is None or self.discriminator is None:
            raise RuntimeError("Network not initialized. Call initialize_for_training() first.")
        
        if accelerator is None:
            raise ValueError("accelerator parameter is required for distributed training")
         
        if final_model_path is None:
            raise ValueError("final_model_path must be specified for training")
        
        if checkpoint_path is None:
            raise ValueError("checkpoint_path must be specified for training")
        
        # Setup save directories
        final_model_path = Path(final_model_path)
        checkpoint_path = Path(checkpoint_path)
        final_model_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Official IEContrAST uses 512x512 resize -> 256x256 crop
        # Effective batch size is 6 per dataset (total 12) due to contrastive augmentation
        transform = transforms.Compose([
            v2.Resize(size=(512, 512)),
            v2.RandomCrop(256),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])

        # Use dataset factory if dataset names provided
        if dataset_source and dataset_reference:
            content_dataset = create_dataset(
                dataset_name=dataset_source,
                data_path=data_path,
                split=dataset_split_source,
                transform=transform,
                seed=seed_source
            )

            style_dataset = create_dataset(
                dataset_name=dataset_reference,
                data_path=data_path,
                split=dataset_split_reference,
                transform=transform,
                seed=seed_reference
            )
        
        else:
            raise ValueError("Must provide dataset names for source and reference datasets")
        
        # Create data loaders with infinite sampling
        # Batch size is 6 per dataset (total 12 with both loaders)
        batch_size_per_dataset = self.config['batch_size'] // 2
        
        content_loader = data.DataLoader(
            content_dataset,
            batch_size=batch_size_per_dataset,
            sampler=InfiniteSamplerWrapper(content_dataset),
            num_workers=4
        )
        style_loader = data.DataLoader(
            style_dataset,
            batch_size=batch_size_per_dataset,
            sampler=InfiniteSamplerWrapper(style_dataset),
            num_workers=4
        )
        
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        # Setup optimizers
        # Generator optimizer: Adam with default betas (0.9, 0.999)
        # Must include projection heads for contrastive learning (matching official implementation)
        optimizer_g = torch.optim.Adam(
            list(self.network.decoder.parameters()) +
            list(self.network.transform.parameters()) +
            list(self.network.proj_style.parameters()) +
            list(self.network.proj_content.parameters()),
            lr=self.config['learning_rate']
        )
        
        # Discriminator optimizer: Adam with betas=(0.5, 0.999)
        optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=self.config['d_learning_rate'],
            betas=(self.config['d_beta1'], self.config['d_beta2'])
        )
        
        # Prepare model, optimizers, and dataloaders with Accelerate
        self.network, self.discriminator, optimizer_g, optimizer_d, content_loader, style_loader = accelerator.prepare(
            self.network, self.discriminator, optimizer_g, optimizer_d, content_loader, style_loader
        )
        
        # Check if resuming from checkpoint
        start_iteration = 0
        if resume_from_checkpoint:
            # Load state
            try:
                accelerator.wait_for_everyone()
                accelerator.load_state(str(checkpoint_path))
                accelerator.print(f"\nResuming from checkpoint: {checkpoint_path}")

                # Get resume iteration from metadata
                start_iteration = get_resume_iteration(checkpoint_path)
                accelerator.print(f"Resuming from iteration {start_iteration}")
            
            except Exception as e:
                accelerator.print(f"Error loading checkpoint: {e}")
                accelerator.print("Starting training from scratch.")
                            
        # Re-create iterators after prepare (they may have been modified)
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        # Training loop
        self.network.train()
        self.discriminator.train()
        max_iter = self.config['max_iter']
        
        # Initialize loss variables in case loop doesn't run
        loss_g = torch.tensor(0.0)
        loss_d = torch.tensor(0.0)
        loss_c = torch.tensor(0.0)
        loss_s = torch.tensor(0.0)
        loss_id1 = torch.tensor(0.0)
        loss_id2 = torch.tensor(0.0)
        loss_cc = torch.tensor(0.0)
        loss_sc = torch.tensor(0.0)
        loss_adv = torch.tensor(0.0)

        for i in tqdm(range(start_iteration, max_iter)):
            # Adjust learning rates
            self._adjust_learning_rate(optimizer_g, i, self.config['learning_rate'], self.config['lr_decay'])
            self._adjust_learning_rate(optimizer_d, i, self.config['d_learning_rate'], self.config['d_lr_decay'])
            
            # Get batches
            content_batch = next(content_iter)
            style_batch = next(style_iter)
            
            # Extract images from batch (handle tuple/list format from datasets)
            if isinstance(content_batch, (tuple, list)):
                content_images = content_batch[0]
            else:
                content_images = content_batch
            
            if isinstance(style_batch, (tuple, list)):
                style_images = style_batch[0]
            else:
                style_images = style_batch
            
            # Augment for contrastive learning (matching official implementation)
            # Content: create shifted pairs [original, shifted] where shifted = [1:] + [0:1]
            # This creates different content pairings for contrastive learning
            content_shifted = torch.cat([content_images[1:], content_images[0:1]], dim=0)
            content_aug = torch.cat([content_images, content_shifted], dim=0)
            # Style: simple duplication [original, original]
            style_aug = torch.cat([style_images, style_images], dim=0)
            
            # ========== Train Generator ==========
            with accelerator.accumulate(self.network):
                # Forward pass through generator
                g_t, loss_c, loss_s, loss_id1, loss_id2, loss_cc, loss_sc = self.network(
                    content_aug, style_aug, batch_size=content_aug.size(0)
                )
                
                # Adversarial loss (generator wants discriminator to output 1)
                loss_adv = self.discriminator.compute_loss(g_t, gt=1)
                
                # Total generator loss
                loss_g = (
                    self.config['content_weight'] * loss_c +
                    self.config['style_weight'] * loss_s +
                    self.config['identity1_weight'] * loss_id1 +
                    self.config['identity2_weight'] * loss_id2 +
                    self.config['contrastive_weight_c'] * loss_cc +
                    self.config['contrastive_weight_s'] * loss_sc +
                    self.config['gan_weight'] * loss_adv
                )
                
                # Backward pass for generator
                optimizer_g.zero_grad()
                accelerator.backward(loss_g)
                optimizer_g.step()
            
            # ========== Train Discriminator ==========
            with accelerator.accumulate(self.discriminator):
                # Real loss (style images should be classified as 1)
                loss_real = self.discriminator.compute_loss(style_aug, gt=1)
                
                # Fake loss (generated images should be classified as 0)
                loss_fake = self.discriminator.compute_loss(g_t.detach(), gt=0)
                
                # Total discriminator loss
                loss_d = 0.5 * (loss_real + loss_fake)
                
                # Backward pass for discriminator
                optimizer_d.zero_grad()
                accelerator.backward(loss_d)
                optimizer_d.step()
            
            # Log progress and metrics
            if (i + 1) % 100 == 0:
                # Log to WandB if enabled
                if use_wandb and accelerator.is_main_process:
                    accelerator.log({
                        'loss/generator': loss_g.item(),
                        'loss/discriminator': loss_d.item(),
                        'loss/content': loss_c.item(),
                        'loss/style': loss_s.item(),
                        'loss/identity1': loss_id1.item(),
                        'loss/identity2': loss_id2.item(),
                        'loss/contrastive_content': loss_cc.item(),
                        'loss/contrastive_style': loss_sc.item(),
                        'loss/adversarial': loss_adv.item(),
                        'learning_rate_g': optimizer_g.param_groups[0]['lr'],
                        'learning_rate_d': optimizer_d.param_groups[0]['lr'],
                    },
                    step=i + 1)
                
                accelerator.print(
                    f"\nIter {i+1}/{max_iter}: "
                    f"G: {loss_g.item():.4f} (C: {loss_c.item():.4f}, S: {loss_s.item():.4f}, "
                    f"ID1: {loss_id1.item():.4f}, ID2: {loss_id2.item():.4f}, "
                    f"CC: {loss_cc.item():.4f}, SC: {loss_sc.item():.4f}, ADV: {loss_adv.item():.4f}), "
                    f"D: {loss_d.item():.4f}"
                )
                
            # Save checkpoint every save_interval iterations
            if (i + 1) % self.config['save_interval'] == 0:
                accelerator.print(f"Saving checkpoint at iteration {i + 1}...")
                
                # Get WandB run ID if available
                checkpoint_metadata = {
                    'iteration': i + 1,
                    'loss_generator': loss_g.item(),
                    'loss_discriminator': loss_d.item(),
                    'loss_content': loss_c.item(),
                    'loss_style': loss_s.item(),
                    'loss_identity1': loss_id1.item(),
                    'loss_identity2': loss_id2.item(),
                    'loss_contrastive_content': loss_cc.item(),
                    'loss_contrastive_style': loss_sc.item(),
                    'loss_adversarial': loss_adv.item(),
                }
                
                if use_wandb and hasattr(accelerator, 'get_tracker'):
                    try:
                        wandb_tracker = accelerator.get_tracker("wandb")
                        if wandb_tracker and hasattr(wandb_tracker, 'run'):
                            checkpoint_metadata['wandb_run_id'] = wandb_tracker.run.id
                    except:
                        pass
                
                save_latest_checkpoint(
                    accelerator,
                    checkpoint_path,
                    metadata=checkpoint_metadata
                )
    
        # Training complete - save final checkpoint
        accelerator.print("\n" + "="*80)
        accelerator.print("Training Complete!")
        accelerator.print("="*80)
        
        # Save the latest checkpoint (overwriting any previous latest)
        final_metadata = {
            'iteration': max_iter,
            'loss_generator': loss_g.item(),
            'loss_discriminator': loss_d.item(),
            'loss_content': loss_c.item(),
            'loss_style': loss_s.item(),
            'loss_identity1': loss_id1.item(),
            'loss_identity2': loss_id2.item(),
            'loss_contrastive_content': loss_cc.item(),
            'loss_contrastive_style': loss_sc.item(),
            'loss_adversarial': loss_adv.item(),
            'training_complete': True
        }
        
        # Get WandB run ID if available
        if use_wandb and hasattr(accelerator, 'get_tracker'):
            try:
                wandb_tracker = accelerator.get_tracker("wandb")
                if wandb_tracker and hasattr(wandb_tracker, 'run'):
                    final_metadata['wandb_run_id'] = wandb_tracker.run.id
            except:
                pass
        
        save_latest_checkpoint(
            accelerator,
            checkpoint_path,
            metadata=final_metadata
        )
        
        # Only main process handles renaming
        if accelerator.is_main_process:
            # Rename latest checkpoint to final
            rename_latest_to_final(checkpoint_path)

        # Save final model weights (generator only for inference)
        save_model(accelerator, self.network, final_model_path)

        accelerator.print(f"✓ Final model saved to: {final_model_path}")
        print("="*80)


    def _adjust_learning_rate(self, optimizer, iteration, base_lr, lr_decay):
        """
        Adjust learning rate during training using official IEContrAST schedule.
        lr = base_lr / (1.0 + lr_decay * iteration)
        """
        lr = base_lr / (1.0 + lr_decay * iteration)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


class InfiniteSamplerWrapper(data.sampler.Sampler):
    """Wrapper for infinite sampling during training."""
    
    def __init__(self, data_source):
        self.num_samples = len(data_source)

    def __iter__(self):
        return iter(self._infinite_sampler())
    
    def _infinite_sampler(self):
        """Generate infinite random indices."""
        i = self.num_samples - 1
        order = np.random.permutation(self.num_samples)
        while True:
            yield order[i]
            i += 1
            if i >= self.num_samples:
                np.random.seed()
                order = np.random.permutation(self.num_samples)
                i = 0

    def __len__(self):
        return 2 ** 31  # Very large number for "infinite" sampling
