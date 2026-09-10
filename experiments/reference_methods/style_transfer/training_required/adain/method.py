"""
xAILab Bamberg
University of Bamberg

@description:
AdaIN method implementation for reference methods framework
Based on official PyTorch implementation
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
from experiments.reference_methods.style_transfer.training_required.adain.net import AdaINNet, vgg, decoder, adaptive_instance_normalization


class AdaINMethod:
    """
    AdaIN (Adaptive Instance Normalization) style transfer method.
    
    Paper: "Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization"
    Authors: Xun Huang, Serge Belongie
    Conference: ICCV 2017
    
    This method uses adaptive instance normalization to align mean and variance
    of content features with style features, enabling arbitrary style transfer
    in real-time.
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        """
        Initialize AdaIN method.
        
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
        self.vgg_encoder = None
        self.decoder_net = None
        self.is_initialized = False
        self.for_training = for_training
        self.device = device
        self.config = self.get_default_config()
        
        # Initialize network if weights provided
        if pretrained_weights is None or not Path(pretrained_weights).exists():
            raise ValueError("pretrained_weights must be provided to initialize the network")
        
        self._initialize_network(Path(pretrained_weights))
    
    def get_default_config(self) -> dict:
        """Get default configuration for AdaIN."""
        return {
            'alpha': 1.0,
            'learning_rate': 1e-4,
            'lr_decay': 5e-5,
            'batch_size': 8,
            'max_iter': 160000,
            'style_weight': 10.0,
            'content_weight': 1.0,
            'save_interval': 10000
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """
        Get the native image size that the model was trained with.
        AdaIN uses 512x512 resize -> 256x256 crop during training.
        
        Returns:
            Native image size (256 for AdaIN)
        """
        return 256
    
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
        
        # Create architecture (use deepcopy to avoid modifying global instances)
        self.vgg_encoder = copy.deepcopy(vgg)
        self.decoder_net = copy.deepcopy(decoder)
        
        if self.for_training:
            # Training mode: Load only VGG encoder weights
            print(f"Initializing AdaIN for training with VGG from {weights_path}")
            self.vgg_encoder.load_state_dict(torch.load(weights_path, map_location='cpu'))
            self.vgg_encoder = nn.Sequential(*list(self.vgg_encoder.children())[:31])
            self.network = AdaINNet(self.vgg_encoder, self.decoder_net)
            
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
            print("✓ AdaIN initialized for training (encoder frozen, decoder trainable)")
        
        else:
            # Inference mode: Load complete trained model
            print(f"Loading AdaIN checkpoint from {weights_path}")
            self.vgg_encoder = nn.Sequential(*list(self.vgg_encoder.children())[:31])
            self.network = AdaINNet(self.vgg_encoder, self.decoder_net)
            
            state_dict = torch.load(weights_path, map_location=self.device)
            self.network.load_state_dict(state_dict)
            self.network.to(self.device)
            
            # Freeze all parameters for inference
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.eval()  # Set to evaluation mode
            self.is_initialized = True
            print("✓ AdaIN model loaded for inference (all weights frozen)")

    def __call__(self, content, style, alpha=None):
        """
        Inference method for AdaIN.
        
        Performs style transfer by:
        1. Encoding content and style to relu4_1 feature space
        2. Aligning content features with style statistics via AdaIN
        3. Blending with alpha parameter
        4. Decoding back to image space
        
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
            # Encode to relu4_1 features (matches official implementation)
            # self.network.encode() extracts features through enc_1->enc_4 (up to relu4_1)
            content_feat = self.network.encode(content)
            style_feat = self.network.encode(style)
            
            # Apply AdaIN: align content features with style statistics
            feat = adaptive_instance_normalization(content_feat, style_feat)
            
            # Alpha blending: interpolate between stylized and original content features
            feat = feat * alpha + content_feat * (1 - alpha)
            
            # Decode back to image space
            output = self.network.decoder(feat)
        
        return output.clamp(0, 1)
            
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
        Train the AdaIN decoder.
        
        Args:
            dataset_source: Source dataset name (e.g., 'epistr')
            dataset_reference: Reference dataset name (e.g., 'epistr')
            dataset_split_source: Split for source dataset ('train', 'val', 'test')
            dataset_split_reference: Split for reference dataset
            data_path: Base path for datasets
            checkpoint_path: Checkpoint directory (e.g., /path/to/checkpoints/adain/)
            final_model_path: Path for final model weights (e.g., /path/to/final_weights/model.pth)
            seed_source: Random seed for source dataset
            seed_reference: Random seed for reference dataset
            accelerator: Accelerator instance for distributed training
            resume_from_checkpoint: Whether to resume from latest checkpoint
            use_wandb: Whether to enable WandB tracking
        """
        if self.network is None:
            raise RuntimeError("Network not initialized. Call initialize() first.")
        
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
        
        # Official AdaIN uses 512x512 resize -> 256x256 crop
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
        
        # Setup optimizer (only train decoder)
        optimizer = torch.optim.Adam(
            self.network.decoder.parameters(),
            lr=self.config['learning_rate']
        )
        
        # Prepare model, optimizer, and dataloaders with Accelerate
        self.network, optimizer, content_loader, style_loader = accelerator.prepare(
            self.network, optimizer, content_loader, style_loader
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
                            
        # Create iterators
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        # Training loop
        self.network.train()
        max_iter = self.config['max_iter']
        
        # Initialize loss variables in case loop doesn't run
        loss = torch.tensor(0.0)
        loss_c = torch.tensor(0.0)
        loss_s = torch.tensor(0.0)

        #for i in tqdm(range(start_iteration, max_iter), disable=not accelerator.is_main_process):
        for i in tqdm(range(start_iteration, max_iter)):
            # Adjust learning rate
            self._adjust_learning_rate(optimizer, i, self.config['learning_rate'], self.config['lr_decay'])
            
            # Get batch - handle both (image, label) tuple format and image-only format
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
            
            # Wrap in gradient accumulation context
            with accelerator.accumulate(self.network):
                # Forward pass
                loss_c, loss_s = self.network(content_images, style_images, alpha=self.alpha)
                
                # Weight losses
                loss_c = self.config['content_weight'] * loss_c
                loss_s = self.config['style_weight'] * loss_s
                loss = loss_c + loss_s
                
                # Backward pass with Accelerate
                optimizer.zero_grad()
                accelerator.backward(loss)
                optimizer.step()
            
            # Log progress and metrics
            if (i + 1) % 100 == 0:
                # Log to WandB if enabled
                if use_wandb and accelerator.is_main_process:
                    accelerator.log({
                        'loss/total': loss.item(),
                        'loss/content': loss_c.item(),
                        'loss/style': loss_s.item(),
                        'learning_rate': optimizer.param_groups[0]['lr'],
                    },
                    step=i + 1)
                
                accelerator.print(f"\nIter {i+1}/{max_iter}: Loss: {loss.item():.4f} (Content: {loss_c.item():.4f}, Style: {loss_s.item():.4f})")
                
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
            'iteration': max_iter,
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


    def _adjust_learning_rate(self, optimizer, iteration, base_lr, lr_decay):
        """Adjust learning rate during training."""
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
