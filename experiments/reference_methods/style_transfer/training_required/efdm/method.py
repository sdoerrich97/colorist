"""
xAILab Bamberg
University of Bamberg

@description:
EFDM method implementation for reference methods framework
Based on: https://github.com/YBZh/EFDM/tree/main/ArbitraryStyleTransfer
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms
from torchvision.transforms import v2
from typing import Optional, Dict
from tqdm import tqdm

from experiments.data import create_dataset
from experiments.utils.training import (
    get_resume_iteration,
    save_latest_checkpoint,
    rename_latest_to_final,
    save_model,
)
from experiments.reference_methods.style_transfer.training_required.efdm.net import (
    EFDMNet, vgg, decoder, exact_feature_distribution_matching
)


class EFDMMethod:
    """
    EFDM (Exact Feature Distribution Matching) style transfer method.
    
    Paper: "Exact Feature Distribution Matching for Arbitrary Style Transfer 
            and Domain Generalization"
    Authors: Yabin Zhang, Minghan Li, Ruihuang Li, Kui Jia, Lei Zhang
    Conference: CVPR 2022
    
    EFDM outperforms AdaIN by exactly matching feature distributions through
    Sort-Matching, which implicitly matches all moments efficiently without 
    assuming Gaussian distributions.
    
    Key differences from AdaIN:
    - AdaIN matches only mean and variance (1st and 2nd moments)
    - EFDM matches entire empirical CDF (all moments)
    - Uses efficient Sort-Matching algorithm O(n log n)
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        """
        Initialize EFDM method.
        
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
        self.encoder = None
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
        Get default configuration from official EFDM implementation.
        
        ALL values match official repository EXACTLY.
        
        Source: https://github.com/YBZh/EFDM/tree/main/ArbitraryStyleTransfer/train.py
        - learning_rate: line 68, --lr default=1e-4
        - lr_decay: line 69, --lr_decay default=5e-5
        - max_iter: line 70, --max_iter default=160000
        - batch_size: line 71, --batch_size default=8
        - style_weight: line 73, --style_weight default=10.0
        - content_weight: line 74, --content_weight default=1.0
        - save_interval: line 75, --save_model_interval default=10000
        - load_size: line 22, transforms.Resize(size=(512, 512))
        - crop_size: line 23, transforms.RandomCrop(256)
        """
        return {
            # Optimizer settings (from official repo train.py line 110)
            'learning_rate': 1e-4,       # Adam default
            'optimizer': 'adam',
            'beta1': 0.9,                # Standard Adam
            'beta2': 0.999,              # Standard Adam
            
            # Learning rate schedule (iteration-based, line 52-54)
            # Formula: lr = base_lr / (1.0 + lr_decay * iteration)
            'lr_policy': 'iteration_decay',
            'max_iter': 160000,          # Total training iterations
            'lr_decay': 5e-5,            # Per-iteration decay rate
            
            # Training parameters (line 71)
            'batch_size': 8,
            
            # Loss weights (line 118-120)
            'content_weight': 1.0,
            'style_weight': 10.0,
            
            # Checkpointing (line 128-131)
            'save_interval': 10000,      # Save every 10k iterations
            
            # Image preprocessing (line 22-26)
            'load_size': 512,            # Initial resize
            'crop_size': 256,            # Final crop size
            
            # Method selection
            'style_method': 'efdm',      # efdm, adain, adamean, adastd, hm
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """Return native image resolution from official implementation."""
        return 256  # crop_size from train.py line 23
    
    def __call__(self, content, style, alpha=None):
        """
        Inference method for style transfer.
        
        Args:
            content: Content image tensor (B, 3, H, W) in [0, 1]
            style: Style image tensor (B, 3, H, W) in [0, 1]
            alpha: Style strength (optional override, default: 1.0)
            
        Returns:
            Stylized image tensor (B, 3, H, W) in [0, 1]
        """
        if self.network is None:
            raise RuntimeError("Model not initialized. Provide pretrained_weights in __init__.")
        
        if alpha is None:
            alpha = 1.0
        
        self.network.eval()
        with torch.no_grad():
            device = next(self.network.parameters()).device
            content = content.to(device)
            style = style.to(device)
            
            # Encode and transform
            content_feat = self.network.encode(content)
            style_feat = self.network.encode(style)
            
            # Apply EFDM transformation
            transformed_feat = exact_feature_distribution_matching(content_feat, style_feat)
            
            # Blend with content
            blended_feat = alpha * transformed_feat + (1 - alpha) * content_feat
            
            # Decode
            output = self.network.decoder(blended_feat)
        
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
            print(f"Initializing EFDM for training with VGG from {weights_path}")
            vgg.load_state_dict(torch.load(weights_path, map_location='cpu'))
            
            # Rebuild encoder with loaded weights
            encoder = nn.Sequential(*list(vgg.children())[:31])
            self.network = EFDMNet(encoder, decoder, style=self.config['style_method'])
            self.encoder = encoder
            
            # Freeze encoder, enable decoder training
            for param in self.network.enc_1.parameters():
                param.requires_grad = False
            for param in self.network.enc_2.parameters():
                param.requires_grad = False
            for param in self.network.enc_3.parameters():
                param.requires_grad = False
            for param in self.network.enc_4.parameters():
                param.requires_grad = False
            for param in self.network.decoder.parameters():
                param.requires_grad = True
            
            self.network.train()  # Set to training mode
            self.is_initialized = True
            print("✓ EFDM initialized for training (encoder frozen, decoder trainable)")
        
        else:
            # Inference mode: Load complete trained model
            print(f"Loading EFDM checkpoint from {weights_path}")
            
            encoder = nn.Sequential(*list(vgg.children())[:31])
            self.network = EFDMNet(encoder, decoder, style=self.config['style_method'])
            self.encoder = encoder
            
            state_dict = torch.load(weights_path, map_location=self.device)
            self.network.load_state_dict(state_dict)
            self.network.to(self.device)
            
            # Freeze all parameters for inference
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.eval()  # Set to evaluation mode
            self.is_initialized = True
            print("✓ EFDM model loaded for inference (all weights frozen)")
    
    def train(
        self,
        dataset_source: str,
        dataset_reference: str,
        dataset_split_source: str = 'train',
        dataset_split_reference: str = 'train',
        data_path: str = './data',
        checkpoint_path: str = None,
        final_model_path: str = None,
        seed_source: int = 42,
        seed_reference: int = 42,
        accelerator = None,
        resume_from_checkpoint: bool = False,
        use_wandb: bool = False,
    ):
        """
        Train EFDM model following official implementation.
        
        CRITICAL CHECKPOINTING:
        - Uses save_latest_checkpoint() periodically during training
        - Uses save_model() for final portable weights
        - Uses get_resume_iteration() to resume
        
        Training loop follows official train.py exactly:
        - Iteration-based (not epoch-based)
        - LR decay formula: lr = base_lr / (1.0 + lr_decay * iteration)
        - Saves every 10000 iterations
        
        Args:
            dataset_source: Content dataset name
            dataset_reference: Style dataset name
            dataset_split_source: Content split ('train', 'val', etc.)
            dataset_split_reference: Style split
            data_path: Path to data directory
            checkpoint_path: Directory for resumable checkpoints
            final_model_path: Path for final .pth model weights
            seed_source: Random seed for content dataset
            seed_reference: Random seed for style dataset
            accelerator: Accelerate instance for multi-GPU
            resume_from_checkpoint: Whether to resume from checkpoint
            use_wandb: Whether to enable WandB logging
        """
        if not self.is_initialized:
            raise RuntimeError("Model not initialized for training. Set for_training=True in __init__.")
        
        if accelerator is None:
            raise ValueError("accelerator must be provided")
        
        if checkpoint_path is None:
            raise ValueError("checkpoint_path must be specified")
        
        if final_model_path is None:
            raise ValueError("final_model_path must be specified")
        
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Create datasets using official transforms
        # Official: Resize(512) -> RandomCrop(256) -> ToTensor
        transform = v2.Compose([
            v2.Resize(size=(self.config['load_size'], self.config['load_size'])),
            v2.RandomCrop(self.config['crop_size']),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])
        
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
        
        # Create data loaders with infinite sampling (official approach)
        content_loader = data.DataLoader(
            content_dataset,
            batch_size=self.config['batch_size'],
            sampler=InfiniteSamplerWrapper(content_dataset),
            num_workers=4,
            drop_last=True
        )
        
        style_loader = data.DataLoader(
            style_dataset,
            batch_size=self.config['batch_size'],
            sampler=InfiniteSamplerWrapper(style_dataset),
            num_workers=4,
            drop_last=True
        )
        
        # Setup optimizer (official: Adam on decoder only)
        optimizer = torch.optim.Adam(
            self.network.decoder.parameters(),
            lr=self.config['learning_rate']
        )
        
        # Prepare with Accelerate
        self.network, optimizer, content_loader, style_loader = accelerator.prepare(
            self.network, optimizer, content_loader, style_loader
        )
        
        # Check for resume
        start_iter = 0
        if resume_from_checkpoint:
            try:
                accelerator.wait_for_everyone()
                accelerator.load_state(str(checkpoint_path))
                
                # Get resume point from metadata
                start_iter = get_resume_iteration(checkpoint_path)
                
                accelerator.print(f"Resuming EFDM training from iteration {start_iter}")
            except Exception as e:
                accelerator.print(f"Error loading checkpoint: {e}")
                accelerator.print("Starting from scratch")
        
        # Initialize WandB if enabled
        if accelerator.is_main_process and use_wandb:
            run_name = f"{dataset_source}-{dataset_reference}_efdm"
            accelerator.init_trackers(
                project_name="colorist-pretraining",
                config=self.config,
                init_kwargs={"wandb": {"name": run_name}}
            )
        
        # ====================================================================
        # TRAINING LOOP - Iteration-based (official implementation)
        # ====================================================================
        max_iter = self.config['max_iter']
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        self.network.train()
        
        accelerator.print(f"Starting EFDM training for {max_iter} iterations")
        accelerator.print(f"Style method: {self.config['style_method']}")
        
        for i in tqdm(range(start_iter, max_iter), disable=not accelerator.is_local_main_process):
            # Adjust learning rate (official schedule)
            self._adjust_learning_rate(
                optimizer,
                i,
                self.config['learning_rate'],
                self.config['lr_decay']
            )
            
            # Get batches
            content_batch = next(content_iter)
            style_batch = next(style_iter)
            
            # Extract images from batch tuples
            content_images = content_batch[0] if isinstance(content_batch, (tuple, list)) else content_batch
            style_images = style_batch[0] if isinstance(style_batch, (tuple, list)) else style_batch
            
            # Training step with gradient accumulation
            with accelerator.accumulate(self.network):
                # Forward pass: compute content and style losses
                loss_c, loss_s = self.network(content_images, style_images)
                
                # Weight losses (official: content_weight=1.0, style_weight=10.0)
                loss_c = self.config['content_weight'] * loss_c
                loss_s = self.config['style_weight'] * loss_s
                loss = loss_c + loss_s
                
                # Backward pass
                optimizer.zero_grad()
                accelerator.backward(loss)
                optimizer.step()
            
            # Logging every 100 iterations
            if (i + 1) % 100 == 0:
                if use_wandb and accelerator.is_main_process:
                    accelerator.log({
                        'loss/total': loss.item(),
                        'loss/content': loss_c.item(),
                        'loss/style': loss_s.item(),
                        'learning_rate': optimizer.param_groups[0]['lr'],
                    }, step=i + 1)
                
                accelerator.print(
                    f"Iter {i+1}/{max_iter}: "
                    f"Loss={loss.item():.4f} "
                    f"(C={loss_c.item():.4f}, S={loss_s.item():.4f})"
                )
            
            # CRITICAL: Save checkpoint using project utilities
            if (i + 1) % self.config['save_interval'] == 0:
                accelerator.print(f"Saving EFDM checkpoint at iteration {i+1}")
                
                checkpoint_metadata = {
                    'iteration': i + 1,
                    'total_iters': max_iter,
                    'loss': loss.item(),
                    'loss_content': loss_c.item(),
                    'loss_style': loss_s.item(),
                }
                
                # Add WandB run ID if available
                if use_wandb and hasattr(accelerator, 'get_tracker'):
                    try:
                        wandb_tracker = accelerator.get_tracker("wandb")
                        if wandb_tracker and hasattr(wandb_tracker, 'run'):
                            checkpoint_metadata['wandb_run_id'] = wandb_tracker.run.id
                    except:
                        pass
                
                # Use project's checkpointing utility
                save_latest_checkpoint(
                    accelerator,
                    checkpoint_path,
                    metadata=checkpoint_metadata
                )
        
        # ====================================================================
        # Training Complete - Save Final Checkpoint and Model
        # ====================================================================
        accelerator.print("\n" + "="*80)
        accelerator.print("EFDM Training Complete!")
        accelerator.print("="*80)
        
        # Save final checkpoint with metadata
        final_metadata = {
            'iteration': max_iter,
            'training_complete': True,
            'style_method': self.config['style_method'],
        }
        
        if use_wandb and hasattr(accelerator, 'get_tracker'):
            try:
                wandb_tracker = accelerator.get_tracker("wandb")
                if wandb_tracker and hasattr(wandb_tracker, 'run'):
                    final_metadata['wandb_run_id'] = wandb_tracker.run.id
            except:
                pass
        
        # Save latest checkpoint
        save_latest_checkpoint(
            accelerator,
            checkpoint_path,
            metadata=final_metadata
        )
        
        # Rename to final (main process only)
        if accelerator.is_main_process:
            rename_latest_to_final(checkpoint_path)
        
        # Save complete model weights (encoder + decoder for easy inference)
        # Note: Encoder weights are frozen but included for self-contained model file
        save_model(accelerator, self.network, final_model_path)
        
        accelerator.print(f"✓ Final EFDM model saved to: {final_model_path}")
        accelerator.print("="*80)
    
    def _adjust_learning_rate(self, optimizer, iteration, base_lr, lr_decay):
        """
        Adjust learning rate following official implementation schedule.
        
        Official formula (train.py line 52-54):
        lr = base_lr / (1.0 + lr_decay * iteration)
        
        Args:
            optimizer: Optimizer to adjust
            iteration: Current iteration
            base_lr: Base learning rate (1e-4)
            lr_decay: Decay rate (5e-5)
        """
        lr = base_lr / (1.0 + lr_decay * iteration)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


class InfiniteSamplerWrapper(data.sampler.Sampler):
    """
    Wrapper for infinite sampling during iteration-based training.
    
    This matches the official EFDM implementation which uses infinite sampling
    rather than epoch-based training.
    """
    
    def __init__(self, data_source):
        self.num_samples = len(data_source)
    
    def __iter__(self):
        return iter(self._infinite_sampler())
    
    def _infinite_sampler(self):
        """Generate infinite random indices."""
        while True:
            for idx in torch.randperm(self.num_samples):
                yield idx
    
    def __len__(self):
        return 2 ** 31  # Very large number for iteration-based training
