"""
xAILab Bamberg
University of Bamberg

@description:
ArtFlow method implementation for reference methods framework
Based on official PyTorch implementation: https://github.com/pkuanjie/ArtFlow
"""

from pathlib import Path
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms
from torchvision.transforms import v2
from torchvision import tv_tensors
from typing import Any, Dict, List, Optional
from tqdm import tqdm

from experiments.data import create_dataset
from experiments.utils.training import (
            get_resume_iteration,
            save_latest_checkpoint,
            rename_latest_to_final,
            save_model,
        )
from experiments.reference_methods.style_transfer.training_required.artflow.net import (
    GlowAdaIN, GlowWCT, GlowDecorator, VGGEncoder, vgg
)


class InfiniteSamplerWrapper(data.sampler.Sampler):
    """Infinite sampler for iterative training."""
    
    def __init__(self, data_source):
        self.num_samples = len(data_source)

    def __iter__(self):
        while True:
            for idx in torch.randperm(self.num_samples):
                yield idx

    def __len__(self):
        return 2 ** 31


def adjust_learning_rate(optimizer, iteration_count, lr_base, lr_decay):
    """Adjust learning rate following the original implementation."""
    lr = lr_base / (1.0 + lr_decay * iteration_count)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


class ArtFlowMethod:
    """
    ArtFlow (Unbiased Image Style Transfer via Reversible Neural Flows) style transfer method.
    
    Paper: "ArtFlow: Unbiased Image Style Transfer via Reversible Neural Flows"
    Authors: Jie An, Siyu Huang, Yibing Song, Dejing Dou, Wei Liu, Jiebo Luo
    Conference: CVPR 2021
    
    ArtFlow uses reversible normalizing flows (Glow) to avoid content leakage in style transfer.
    It supports three style transfer operators: AdaIN, WCT, and StyleDecorator.
    """
    
    def __init__(
        self,
        operator: str = 'adain',
        alpha: float = 1.0,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cuda',
    ):
        """
        Initialize ArtFlow method.
        
        Args:
            operator: Style transfer operator ('adain', 'wct', or 'decorator')
            alpha: Style strength (0=content only, 1=full stylization)
            pretrained_weights: Path to weights file
                - If for_training=True: Path to VGG encoder weights
                - If for_training=False: Path to full trained model checkpoint
            for_training: If True, initialize for training (freeze encoder, train decoder)
                          If False, initialize for inference (freeze all)
            device: Device to load model to ('cpu' or 'cuda')
        """
        self.operator = operator
        self.alpha = alpha
        self.network = None
        self.vgg_encoder = None
        self.is_initialized = False
        self.for_training = for_training
        self.device = device
        self.config = self.get_default_config()
        
        # Initialize network if weights provided
        if pretrained_weights is None or not Path(pretrained_weights).exists():
            raise ValueError("pretrained_weights must be provided to initialize the network")
        
        self._initialize_network(Path(pretrained_weights))
    
    def get_default_config(self) -> dict:
        """Get default configuration for ArtFlow (from official implementation)."""
        return {
            'alpha': 1.0,
            'learning_rate': 1e-4,
            'lr_decay': 5e-5,
            'batch_size': 4,
            'max_iter': 160000,
            'style_weight': 1.0,
            'content_weight': 0.1,
            'mse_weight': 0,
            'n_flow': 8,
            'n_block': 2,
            'affine': False,
            'conv_lu': True,
            'save_interval': 5000,
            'print_interval': 100
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """
        Get the native image size that the model was trained with.
        ArtFlow uses 512x512 resize -> 256x256 crop during training.
        
        Returns:
            Native image size (256 for ArtFlow)
        """
        return 256

    def __call__(self, content, style, alpha=None):
        """
        Inference method for ArtFlow.
        
        Performs style transfer by:
        1. Forward pass: image -> z space via Glow
        2. Style transfer in z space using AdaIN/WCT/Decorator
        3. Reverse pass: z -> stylized image
        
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
            # Forward pass: image -> z space
            z_c = self.network(content, forward=True)
            z_s = self.network(style, forward=True)
            
            # Reverse pass: z -> stylized image (with style transfer in z space)
            output = self.network(z_c, forward=False, style=z_s)
        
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
            # Training mode: Load VGG encoder weights and initialize Flow network
            print(f"Initializing ArtFlow for training with VGG from {weights_path}")
            
            # Load VGG weights into the vgg definition from net.py
            # Use deepcopy to avoid modifying the global vgg definition if initialized multiple times
            vgg_model = copy.deepcopy(vgg)
            vgg_weights = torch.load(weights_path, map_location='cpu')
            vgg_model.load_state_dict(vgg_weights)
            
            # Initialize VGGEncoder with the loaded vgg model
            self.vgg_encoder = VGGEncoder(vgg_model)
            
            # Initialize flow network based on operator
            if self.operator == 'adain':
                self.network = GlowAdaIN(
                    3,
                    self.config['n_flow'],
                    self.config['n_block'],
                    affine=self.config['affine'],
                    conv_lu=self.config['conv_lu']
                )
            elif self.operator == 'wct':
                self.network = GlowWCT(
                    3,
                    self.config['n_flow'],
                    self.config['n_block'],
                    affine=self.config['affine'],
                    conv_lu=self.config['conv_lu']
                )
            elif self.operator == 'decorator':
                self.network = GlowDecorator(
                    3,
                    self.config['n_flow'],
                    self.config['n_block'],
                    affine=self.config['affine'],
                    conv_lu=self.config['conv_lu']
                )
            else:
                raise ValueError(f"Unknown operator: {self.operator}")
            
            # Freeze VGG encoder
            for param in self.vgg_encoder.parameters():
                param.requires_grad = False
            
            # Enable flow network training
            for param in self.network.parameters():
                param.requires_grad = True
            
            self.network.train()
            self.is_initialized = True
            print("✓ ArtFlow initialized for training (VGG frozen, flow network trainable)")
        
        else:
            # Inference mode: Load complete trained model
            print(f"Loading ArtFlow checkpoint from {weights_path}")
            
            # Initialize network based on operator
            if self.operator == 'adain':
                self.network = GlowAdaIN(
                    3,
                    self.config['n_flow'],
                    self.config['n_block'],
                    affine=self.config['affine'],
                    conv_lu=self.config['conv_lu']
                )
            elif self.operator == 'wct':
                self.network = GlowWCT(
                    3,
                    self.config['n_flow'],
                    self.config['n_block'],
                    affine=self.config['affine'],
                    conv_lu=self.config['conv_lu']
                )
            elif self.operator == 'decorator':
                self.network = GlowDecorator(
                    3,
                    self.config['n_flow'],
                    self.config['n_block'],
                    affine=self.config['affine'],
                    conv_lu=self.config['conv_lu']
                )
            else:
                raise ValueError(f"Unknown operator: {self.operator}")
            
            # Load checkpoint
            checkpoint = torch.load(weights_path, map_location=self.device)
            if 'state_dict' in checkpoint:
                self.network.load_state_dict(checkpoint['state_dict'])
            else:
                self.network.load_state_dict(checkpoint)
            
            self.network.to(self.device)
            
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.eval()
            self.is_initialized = True
            print("✓ ArtFlow model loaded for inference (all weights frozen)")

    def load_checkpoint(self, path: str, device: str = 'cpu'):
        """Deprecated: Use __init__ with pretrained_weights and for_training=False instead."""
        raise DeprecationWarning("load_checkpoint is deprecated. Use __init__ with pretrained_weights parameter.")
            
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
        Train the ArtFlow network.
        
        Args:
            dataset_source: Source dataset name (e.g., 'epistr')
            dataset_reference: Reference dataset name (e.g., 'epistr')
            dataset_split_source: Split for source dataset ('train', 'val', 'test')
            dataset_split_reference: Split for reference dataset
            data_path: Base path for datasets
            checkpoint_path: Checkpoint directory (e.g., /path/to/checkpoints/artflow/)
            final_model_path: Path for final model weights (e.g., /path/to/final_weights/model.pth)
            seed_source: Random seed for source dataset
            seed_reference: Random seed for reference dataset
            accelerator: Accelerator instance for distributed training
            resume_from_checkpoint: Whether to resume from latest checkpoint
            use_wandb: Whether to enable WandB tracking
        """
        if self.network is None:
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
        
        # Official ArtFlow uses 512x512 resize -> 256x256 crop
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
        content_loader = data.DataLoader(
            content_dataset,
            batch_size=self.config['batch_size'],
            sampler=InfiniteSamplerWrapper(content_dataset),
            num_workers=4
        )
        style_loader = data.DataLoader(
            style_dataset,
            batch_size=self.config['batch_size'],
            sampler=InfiniteSamplerWrapper(style_dataset),
            num_workers=4
        )
        
        # Setup optimizer (train full Glow network)
        optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.config['learning_rate']
        )
        
        # MSE loss for reconstruction
        mse_loss = nn.MSELoss()
        
        # Prepare model, optimizer, and dataloaders with Accelerate
        self.network, self.vgg_encoder, optimizer, content_loader, style_loader = accelerator.prepare(
            self.network, self.vgg_encoder, optimizer, content_loader, style_loader
        )
        
        # Check if resuming from checkpoint
        start_iter = 0
        if resume_from_checkpoint:
            # Load state
            try:
                accelerator.wait_for_everyone()
                accelerator.load_state(str(checkpoint_path))
                accelerator.print(f"\nResuming from checkpoint: {checkpoint_path}")

                # Get resume iteration from metadata
                start_iter = get_resume_iteration(checkpoint_path)
                accelerator.print(f"Resuming from iteration {start_iter}")
            
            except Exception as e:
                accelerator.print(f"Error loading checkpoint: {e}")
                accelerator.print("Starting training from scratch.")
                            
        # Re-create iterators after prepare (they may have been modified)
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        # Initialize WandB tracking
        if accelerator.is_main_process and use_wandb:
            run_name = f"{dataset_source}-{dataset_reference}_artflow_{self.operator}"
            accelerator.init_trackers(
                project_name="colorist-pretraining",
                config=self.config,
                init_kwargs={"wandb": {"name": run_name}}
            )
        
        # Training loop (iteration-based, following official implementation)
        accelerator.print("\n" + "="*80)
        accelerator.print(f"Starting ArtFlow training with {self.operator} operator")
        accelerator.print(f"Total iterations: {self.config['max_iter']}")
        accelerator.print(f"Starting from iteration: {start_iter}")
        accelerator.print("="*80 + "\n")
        
        self.network.train()
        self.vgg_encoder.eval()
        
        log_c = []
        log_s = []
        log_mse = []
        
        # Initialize loss variables in case loop doesn't run
        loss = torch.tensor(0.0)
        loss_c = torch.tensor(0.0)
        loss_s = torch.tensor(0.0)
        
        for i in range(start_iter, self.config['max_iter']):
            # Adjust learning rate
            adjust_learning_rate(
                optimizer,
                i,
                self.config['learning_rate'],
                self.config['lr_decay']
            )
            
            # Get batch (datasets return (image, label) tuples)
            content_batch = next(content_iter)
            style_batch = next(style_iter)
            
            # Extract images from batch (handle tuple/list format from datasets)
            # Note: Accelerate handles device placement automatically, no .to(device) needed
            if isinstance(content_batch, (tuple, list)):
                content_images = content_batch[0]
            else:
                content_images = content_batch
            
            if isinstance(style_batch, (tuple, list)):
                style_images = style_batch[0]
            else:
                style_images = style_batch
            
            # First iteration: initialize ActNorm
            if i == start_iter:
                with torch.no_grad():
                    _ = self.network(content_images, forward=True)
                continue
            
            with accelerator.accumulate(self.network):
                # Forward pass through Glow
                z_c = self.network(content_images, forward=True)
                z_s = self.network(style_images, forward=True)
                
                # Reverse pass with style transfer
                stylized = self.network(z_c, forward=False, style=z_s)
                
                # Compute perceptual losses
                loss_c, loss_s = self.vgg_encoder(content_images, style_images, stylized)
                loss_c = loss_c.mean()
                loss_s = loss_s.mean()
                loss_mse_val = mse_loss(content_images, stylized)
                
                # Total loss
                loss = (self.config['content_weight'] * loss_c +
                       self.config['style_weight'] * loss_s +
                       self.config['mse_weight'] * loss_mse_val)
                
                # Backward and optimize
                optimizer.zero_grad()
                accelerator.backward(loss)
                nn.utils.clip_grad_norm_(self.network.parameters(), 5)
                optimizer.step()
            
            # Logging
            log_c.append(loss_c.item())
            log_s.append(loss_s.item())
            log_mse.append(loss_mse_val.item())
            
            # Print progress
            if (i + 1) % self.config['print_interval'] == 0:
                if accelerator.is_main_process:
                    avg_loss_c = np.mean(log_c)
                    avg_loss_s = np.mean(log_s)
                    avg_loss_mse = np.mean(log_mse)
                    
                    accelerator.print(
                        f"Iter {i+1}/{self.config['max_iter']} | "
                        f"Content: {avg_loss_c:.3f} | "
                        f"Style: {avg_loss_s:.3f} | "
                        f"MSE: {avg_loss_mse:.3f}"
                    )
                    
                    if use_wandb:
                        accelerator.log({
                            "loss/content": avg_loss_c,
                            "loss/style": avg_loss_s,
                            "loss/mse": avg_loss_mse,
                            "loss/total": avg_loss_c * self.config['content_weight'] + 
                                         avg_loss_s * self.config['style_weight'] + 
                                         avg_loss_mse * self.config['mse_weight'],
                            "iteration": i + 1
                        })
                
                log_c = []
                log_s = []
                log_mse = []
            
            # Save checkpoint every save_interval iterations
            if (i + 1) % self.config['save_interval'] == 0:
                accelerator.print(f"Saving checkpoint at iteration {i + 1}...")
                
                # Get WandB run ID if available
                checkpoint_metadata = {
                    'iteration': i + 1,
                    'loss': loss.item(),
                    'loss_content': loss_c.item(),
                    'loss_style': loss_s.item()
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
            'iteration': self.config['max_iter'],
            'loss': loss.item(),
            'loss_content': loss_c.item(),
            'loss_style': loss_s.item(),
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

        # Save final model weights
        save_model(accelerator, self.network, final_model_path)

        accelerator.print(f"✓ Final model saved to: {final_model_path}")
        print("="*80)
