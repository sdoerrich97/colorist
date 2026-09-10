"""
xAILab Bamberg
University of Bamberg

@description:
StyleFormer method implementation for reference methods framework
Based on: https://github.com/Wxl-stars/PytorchStyleFormer
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils import data
from typing import Optional, Dict
from torchvision import transforms
from torchvision.transforms import v2
from tqdm import tqdm

from experiments.data import create_dataset
from experiments.utils.training import (
    get_resume_epoch,
    save_latest_checkpoint,
    rename_latest_to_final,
    save_model,
)
from experiments.reference_methods.style_transfer.training_required.styleformer.net import (
    StyleFormerNet
)


class StyleFormerMethod:
    """
    StyleFormer (Real-Time Arbitrary Style Transfer via Parametric Style Composition) method.
    
    Paper: "StyleFormer: Real-Time Arbitrary Style Transfer via Parametric Style Composition"
    Authors: Xiaolei Wu, Zhihao Hu, Lu Sheng, Dong Xu
    Conference: ICCV 2021
    
    StyleFormer uses parametric style composition with bilateral grids and attention
    mechanisms to achieve real-time arbitrary style transfer.
    """
    
    def __init__(
        self,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        """
        Initialize StyleFormer method.
        
        Args:
            pretrained_weights: Path to weights file
                - If for_training=True: Path to VGG encoder weights
                - If for_training=False: Path to full trained model checkpoint
            for_training: If True, initialize for training (freeze encoder, train decoder)
                          If False, initialize for inference (freeze all)
            device: Device to load model to ('cpu' or 'cuda')
        """
        self.network = None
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
        Get default configuration from official StyleFormer implementation.
        
        CRITICAL: ALL values match official repository EXACTLY.
        
        Source references:
        - train.py:46 for learning_rate (0.0001)
        - train.py:52 for batch_size (default 1, but train.sh uses 10)
        - train.py:49 for epoch (100)
        - train.sh:2 for batch_size (10)
        - train.sh:11-12 for loss weights (clw=60, slw=1, tvw=0)
        - train.sh:13 for alpha (1)
        - train.sh:14 for spatial_bin (16)
        - train.sh:15 for luma_bins (4)
        - train.sh:16 for selection (Ax+b)
        - train.py:55 for image_size (256)
        - train.py:47 for lr_policy (constant)
        - model.py:33 for optimizer (Adam with betas=(0.8, 0.999), weight_decay=0.0001)
        """
        return {
            # Optimizer settings (from train.py and model.py)
            'learning_rate': 0.0001,  # train.py:46
            'optimizer': 'adam',
            'beta1': 0.8,  # model.py:33
            'beta2': 0.999,  # model.py:33
            'weight_decay': 0.0001,  # model.py:33
            'amsgrad': True,  # model.py:33
            
            # Learning rate schedule
            'lr_policy': 'constant',  # train.py:47 (no decay)
            'step_size': 200000,  # train.py:48 (unused with constant policy)
            'gamma': 0.5,  # train.py:49 (unused with constant policy)
            
            # Training parameters
            'batch_size': 10,  # train.sh:2 (actual batch size used)
            'epoch': 100,  # train.py:45
            
            # Loss weights (from train.sh - official training script)
            'content_weight': 60,  # train.sh:11 (clw)
            'style_weight': 1,  # train.sh:12 (slw)
            'tv_weight': 0,  # train.sh:13 (tvw) - disabled
            
            # Image preprocessing
            'image_size': 256,  # train.py:55
            
            # Checkpointing
            'save_freq': 50000,  # train.py:53 (iterations)
            
            # StyleFormer-specific parameters
            'luma_bins': 4,  # train.sh:15
            'channel_multiplier': 1,  # train.py:57
            'spatial_bin': 16,  # train.sh:14
            'group_num': 16,  # train.py:61
            'n_input_channel': 256,  # train.py:59
            'n_input_size': 64,  # train.py:60
            'alpha': 1,  # train.sh:13
            'selection': 'Ax+b',  # train.sh:16
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """Return native image resolution from official implementation."""
        return 256  # train.py:55, test.py:80
    
    def __call__(self, content, style, alpha=None):
        """
        Inference method.
        
        Args:
            content: Content image tensor (B, 3, H, W) in [0, 1]
            style: Style image tensor (B, 3, H, W) in [0, 1]
            alpha: Style strength (unused in StyleFormer, kept for API compatibility)
            
        Returns:
            Stylized image tensor (B, 3, H, W) in [0, 1]
        """
        if self.network is None:
            raise RuntimeError("Model not initialized. Call initialize_for_training() or load_checkpoint() first.")
        
        self.network.eval()
        with torch.no_grad():
            # StyleFormer expects normalized images (ImageNet normalization)
            # mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(content.device)
            # std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(content.device)
            
            # content_norm = (content - mean) / std
            # style_norm = (style - mean) / std
            
            # output = self.network(content_norm, style_norm)
            
            # # Denormalize output
            # output = output * std + mean

            output = self.network(content, style)
            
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
            # Training mode: Load VGG weights only
            print(f"Initializing StyleFormer for training with VGG from {weights_path}")
            
            # Create complete network with official hyperparameters
            self.network = StyleFormerNet(
                vgg_weights_path=str(weights_path),
                luma_bins=self.config['luma_bins'],
                channel_multiplier=self.config['channel_multiplier'],
                spatial_bin=self.config['spatial_bin'],
                group_num=self.config['group_num'],
                n_input_size=self.config['n_input_size'],
                n_input_channel=self.config['n_input_channel'],
                alpha=self.config['alpha'],
                selection=self.config['selection']
            )
            
            # Freeze VGG encoder
            for param in self.network.vgg.parameters():
                param.requires_grad = False
            
            # Enable training mode
            self.network.train()
            self.is_initialized = True
            
            print("✓ StyleFormer initialized for training (VGG encoder frozen, decoder trainable)")
        else:
            # Inference mode: Load full checkpoint
            print(f"Loading StyleFormer checkpoint from {weights_path}")
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=False)
            
            # Initialize network architecture (weights will be loaded from checkpoint)
            print("Initializing network from checkpoint...")
            self.network = StyleFormerNet(
                vgg_weights_path=None,  # VGG weights will be loaded from checkpoint
                luma_bins=self.config['luma_bins'],
                channel_multiplier=self.config['channel_multiplier'],
                spatial_bin=self.config['spatial_bin'],
                group_num=self.config['group_num'],
                n_input_channel=self.config['n_input_channel'],
                n_input_size=self.config['n_input_size'],
                alpha=self.config['alpha'],
                selection=self.config['selection']
            )
            
            # Official checkpoint format: {'a': model_state_dict, 'b': decoder_state_dict}
            # Note: This format does NOT include VGG weights - requires separate VGG file
            if isinstance(state_dict, dict) and 'a' in state_dict and 'b' in state_dict:
                # Load model and decoder weights
                self.network.model.load_state_dict(state_dict['a'])
                self.network.decoder.load_state_dict(state_dict['b'])
                # VGG weights must be loaded separately for official format
                if 'vgg' in state_dict:
                    self.network.vgg.load_state_dict(state_dict['vgg'])
                else:
                    print("Warning: Official checkpoint format detected but no VGG weights found.")
                    print("VGG encoder will have random weights. Consider using a full checkpoint.")
            else:
                # Assume it's a full network state dict (includes VGG weights)
                self.network.load_state_dict(state_dict)
            
            # Freeze all weights for inference
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.to(self.device)
            self.network.eval()
            self.is_initialized = True
            print("✓ StyleFormer model loaded for inference (all weights frozen)")
    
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
        Train StyleFormer model using OFFICIAL epoch-based training.
        
        CRITICAL CHECKPOINTING:
        - Use save_latest_checkpoint() periodically during training
        - Use save_model() for final portable weights
        - Use get_resume_epoch() to resume from checkpoints
        
        Args:
            dataset_source: Source/content dataset name
            dataset_reference: Reference/style dataset name
            dataset_split_source: Source split ('train', 'val', etc.)
            dataset_split_reference: Reference split
            data_path: Path to data directory
            checkpoint_path: Directory for resumable checkpoints
            final_model_path: Path for final .pth model weights
            seed_source: Random seed for source dataset
            seed_reference: Random seed for reference dataset
            accelerator: Accelerate instance for multi-GPU
            resume_from_checkpoint: Whether to resume from checkpoint
            use_wandb: Whether to enable WandB logging
        """
        if not self.is_initialized:
            raise RuntimeError("Model not initialized. Call initialize_for_training() first.")
        
        if accelerator is None:
            raise ValueError("accelerator must be provided")
        
        if checkpoint_path is None:
            raise ValueError("checkpoint_path must be specified")
        
        if final_model_path is None:
            raise ValueError("final_model_path must be specified")
        
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Create datasets using project's data factory with ImageNet normalization
        transform = v2.Compose([
            v2.Resize(self.config['image_size']),
            v2.RandomCrop(self.config['image_size']),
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
        
        # Create data loaders
        content_loader = data.DataLoader(
            content_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=4,
            drop_last=True
        )
        
        style_loader = data.DataLoader(
            style_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=4,
            drop_last=True
        )
        
        # Setup optimizer with OFFICIAL hyperparameters
        gen_params = list(self.network.model.parameters()) + list(self.network.decoder.parameters())
        optimizer = torch.optim.Adam(
            [p for p in gen_params if p.requires_grad],
            lr=self.config['learning_rate'],
            betas=(self.config['beta1'], self.config['beta2']),
            weight_decay=self.config['weight_decay'],
            amsgrad=self.config['amsgrad']
        )
        
        # Prepare with Accelerate
        self.network, optimizer, content_loader, style_loader = accelerator.prepare(
            self.network, optimizer, content_loader, style_loader
        )
        
        # Check for resume
        start_epoch = 0
        start_step = 0
        if resume_from_checkpoint:
            try:
                accelerator.wait_for_everyone()
                accelerator.load_state(str(checkpoint_path))
                
                # Get resume point from metadata
                start_epoch = get_resume_epoch(checkpoint_path)
                # Calculate starting iteration
                steps_per_epoch = len(content_dataset) // self.config['batch_size']
                start_step = start_epoch * steps_per_epoch
                
                accelerator.print(f"Resuming from epoch {start_epoch} (step {start_step})")
            except Exception as e:
                accelerator.print(f"Error loading checkpoint: {e}")
                accelerator.print("Starting from scratch")
        
        # Initialize WandB if enabled
        if accelerator.is_main_process and use_wandb:
            run_name = f"{dataset_source}-{dataset_reference}_styleformer"
            accelerator.init_trackers(
                project_name="colorist-pretraining",
                config=self.config,
                init_kwargs={"wandb": {"name": run_name}}
            )
        
        # ====================================================================
        # TRAINING LOOP - Epoch-based (official StyleFormer training)
        # ====================================================================
        total_epochs = self.config['epoch']
        total_images = len(content_dataset)
        steps_per_epoch = total_images // self.config['batch_size']
        
        self.network.train()
        
        accelerator.print("="*80)
        accelerator.print(f"Starting StyleFormer Training")
        accelerator.print(f"Total epochs: {total_epochs}")
        accelerator.print(f"Steps per epoch: {steps_per_epoch}")
        accelerator.print(f"Batch size: {self.config['batch_size']}")
        accelerator.print(f"Content weight: {self.config['content_weight']}")
        accelerator.print(f"Style weight: {self.config['style_weight']}")
        accelerator.print(f"TV weight: {self.config['tv_weight']}")
        accelerator.print("="*80)
        
        step = start_step
        
        for epoch in range(start_epoch, total_epochs):
            epoch_losses = []
            
            # Zip content and style loaders
            for content_batch, style_batch in zip(content_loader, style_loader):
                step += 1
                
                # Extract images from batch tuples
                content_images = content_batch[0] if isinstance(content_batch, (tuple, list)) else content_batch
                style_images = style_batch[0] if isinstance(style_batch, (tuple, list)) else style_batch
                
                # Training step with gradient accumulation
                with accelerator.accumulate(self.network):
                    # Forward and compute loss
                    loss_dict = self.network.compute_loss(
                        content_images, 
                        style_images,
                        self.config['content_weight'],
                        self.config['style_weight'],
                        self.config['tv_weight']
                    )
                    loss = loss_dict['total']
                    
                    # Backward
                    optimizer.zero_grad()
                    accelerator.backward(loss)
                    optimizer.step()
                
                epoch_losses.append(loss.item())
                
                # Logging every 50 steps (official logs every 50)
                if step % 50 == 0:
                    accelerator.print(
                        f"Epoch: {epoch+1:08d}/{total_epochs:08d}, "
                        f"Step: {step:08d}/{steps_per_epoch:08d}, "
                        f"Loss = {loss.item():.8f}, "
                        f"TV Loss = {loss_dict['tv'].item():.8f}"
                    )
                
                # Detailed logging every 1000 steps
                if step % 1000 == 0 and use_wandb and accelerator.is_main_process:
                    accelerator.log({
                        'loss/total': loss.item(),
                        'loss/style': loss_dict['style'].item(),
                        'loss/content': loss_dict['content'].item(),
                        'loss/tv': loss_dict['tv'].item(),
                        'learning_rate': optimizer.param_groups[0]['lr'],
                        'epoch': epoch + 1,
                    }, step=step)
                
                # CRITICAL: Save checkpoint using project utilities (every save_freq iterations)
                if step % self.config['save_freq'] == 0:
                    accelerator.print(f"Saving checkpoint at step {step}")
                    
                    checkpoint_metadata = {
                        'epoch': epoch + 1,
                        'step': step,
                        'total_epochs': total_epochs,
                        'loss': loss.item(),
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
            
            # Epoch-level statistics
            avg_loss = np.mean(epoch_losses)
            accelerator.print(f"Epoch {epoch+1}/{total_epochs} completed: Avg Loss = {avg_loss:.8f}")
            
            if use_wandb and accelerator.is_main_process:
                accelerator.log({
                    'epoch_loss': avg_loss,
                }, step=step)
        
        # ====================================================================
        # Training Complete - Save Final Checkpoint and Model
        # ====================================================================
        accelerator.print("\n" + "="*80)
        accelerator.print("Training Complete!")
        accelerator.print("="*80)
        
        # Save final checkpoint with metadata
        final_metadata = {
            'epoch': total_epochs,
            'step': step,
            'training_complete': True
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
        
        # Save portable model weights
        save_model(accelerator, self.network, final_model_path)
        
        accelerator.print(f"✓ Final model saved to: {final_model_path}")
        accelerator.print("="*80)
