"""
xAILab Bamberg
University of Bamberg

@description:
StyTr^2 (Image Style Transfer with Transformers) method implementation
Based on official PyTorch implementation from https://github.com/diyiiyiii/StyTR-2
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
from experiments.reference_methods.style_transfer.training_required.stytr2.net import StyTrans, load_vgg_weights


class InfiniteSamplerWrapper(data.Sampler):
    """
    Wraps another Sampler to yield an infinite stream of samples.
    Required for iteration-based training (instead of epoch-based).
    """
    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        while True:
            for idx in torch.randperm(len(self.data_source)):
                yield int(idx)

    def __len__(self):
        return 2 ** 31  # Large number for infinite sampling


class StyTr2Method:
    """
    StyTr^2 (Image Style Transfer with Transformers) method.
    
    Paper: "StyTr^2: Image Style Transfer with Transformers"
    Original repo: https://github.com/diyiiyiii/StyTR-2
    
    This method uses a transformer-based architecture with:
    - VGG-19 encoder (5 levels, up to relu5_1)
    - Patch embedding (8x8 patches, 512 embedding dim)
    - Separate content and style encoders (3 layers each)
    - Transformer decoder (3 layers)
    - Content-Aware Positional Embedding (CAPE)
    - Progressive upsampling decoder
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        """
        Initialize StyTr^2 method.
        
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
        self.is_initialized = False
        self.for_training = for_training
        self.device = device
        self.config = self.get_default_config()
        
        # Initialize network if weights provided
        if pretrained_weights is None or not Path(pretrained_weights).exists():
            raise ValueError("pretrained_weights must be provided to initialize the network")
        
        self._initialize_network(Path(pretrained_weights))
        self.is_initialized = True
    
    def get_default_config(self) -> dict:
        """
        Get default configuration for StyTr^2.
        
        Hyperparameters extracted from official train.py:
        - lr: 5e-4 (line 117)
        - lr_decay: 1e-5 (line 118)
        - max_iter: 160000 (line 119)
        - batch_size: 8 (line 120)
        - style_weight: 10.0 (line 121)
        - content_weight: 7.0 (line 122)
        - save_model_interval: 10000 (line 124)
        """
        return {
            'alpha': 1.0,
            'learning_rate': 5e-4,  # Official value from train.py line 117
            'lr_decay': 1e-5,       # Official value from train.py line 118
            'batch_size': 4, # officially 8 but we use 4 with gradient_accumulation to save memory,        # Official value from train.py line 120
            'max_iter': 160000,     # Official value from train.py line 119
            'style_weight': 10.0,   # Official value from train.py line 121
            'content_weight': 7.0,  # Official value from train.py line 122
            'save_interval': 10000  # Official value from train.py line 124
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """
        Get native inference image size for StyTr^2.
        Official implementation uses 256x256 for training and inference.
        
        Returns:
            256 (native size)
        """
        return 256
    
    def __call__(
        self,
        content_image: np.ndarray,
        reference_image: np.ndarray,
        device: Optional[Any] = None,
        alpha: Optional[float] = None
    ) -> np.ndarray:
        """
        Apply StyTr^2 style transfer.
        
        Args:
            content_image: Content image as numpy array [H, W, 3] in range [0, 255]
            reference_image: Reference/style image as numpy array [H, W, 3] in range [0, 255]
            device: Where to run. Defaults to following the input, which is
                what every caller in this repo wants; pass one to override.
            alpha: Style interpolation strength (not used in StyTr^2, kept for interface compatibility)
        
        Returns:
            Stylized image as numpy array [H, W, 3] in range [0, 255]
        """
        if not self.is_initialized:
            raise RuntimeError("Network not loaded. Call load_checkpoint() first.")
        
        # Follow the input rather than defaulting to a device.
        #
        # This used to default to 'cuda' and move the network on every call,
        # silently overriding whatever placement the caller had arranged. The
        # runtime benchmark sets the whole model to CPU via
        # enforce_device_placement() and then calls this with CPU tensors; the
        # 'cuda' default dragged the weights back onto the GPU and the first
        # warmup iteration died with "Input type (torch.FloatTensor) and weight
        # type (torch.cuda.FloatTensor) should be the same". That is what broke
        # stytr2_cpu on 2026-09-06 while the other twelve methods passed: they
        # take a device argument but never act on it here.
        #
        # Dropping the move was not an option either. The Table 2 path
        # (reference_methods/color_transfer.py) never places the model at all,
        # only its inputs, so the network reaches the GPU there *because* of
        # this call, and __init__ defaults self.device to 'cpu'. Removing it
        # would have broken Table 2 exactly as the old default broke the
        # benchmark, in the other direction.
        #
        # Both callers pass tensors already on the device they want the work
        # done on, so following the input satisfies both and leaves GPU runs
        # identical to what produced the published numbers.
        if device is None:
            device = content_image.device if torch.is_tensor(content_image) else self.device
        self.network.to(device)
        self.network.eval()
        
        # # Preprocess images: numpy [H,W,3] uint8 -> torch [1,3,H,W] float32 in [0,1]
        # def preprocess(img):
        #     # Convert to float and normalize to [0, 1]
        #     img = img.astype(np.float32) / 255.0
        #     # Convert to torch tensor and add batch dimension
        #     img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        #     return img_tensor.to(device)
        
        # content_tensor = preprocess(content_image)
        # reference_tensor = preprocess(reference_image)
        
        # Run inference
        with torch.no_grad():
            output_image = self.network.forward_inference(content_image, reference_image)
        
        # # Postprocess: torch [1,3,H,W] float32 -> numpy [H,W,3] uint8
        # output_image = output_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        # output_image = np.clip(output_image * 255.0, 0, 255).astype(np.uint8)
        
        return output_image.clamp(0, 1)
    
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
            # Training mode: Initialize and load VGG encoder weights
            print(f"Initializing StyTr^2 for training with VGG from {weights_path}")
            self.network = StyTrans()
            load_vgg_weights(self.network, str(weights_path))
            
            # Freeze VGG encoder, enable transformer and decoder training
            for param in self.network.vgg.parameters():
                param.requires_grad = False
            for param in self.network.decoder.parameters():
                param.requires_grad = True
            for param in self.network.transformer.parameters():
                param.requires_grad = True
            
            self.network.train()
            self.is_initialized = True
            print("✓ StyTr^2 initialized for training (encoder frozen, transformer/decoder trainable)")
        else:
            # Inference mode: Load complete trained model
            print(f"Loading StyTr^2 checkpoint from {weights_path}")
            self.network = StyTrans()
            
            checkpoint = torch.load(weights_path, map_location=self.device)
            if isinstance(checkpoint, dict):
                state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
            else:
                state_dict = checkpoint
            
            self.network.load_state_dict(state_dict)
            self.network.to(self.device)
            
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.eval()
            self.is_initialized = True
            print("✓ StyTr^2 model loaded for inference (all weights frozen)")
    
    def warmup_learning_rate(self, optimizer, iteration):
        """
        Warmup learning rate for first 10,000 iterations.
        Formula from official train.py (lines 193-194):
        lr = 5e-4 * 0.1 * (1.0 + 3e-4 * iteration)
        
        Args:
            optimizer: PyTorch optimizer
            iteration: Current training iteration
        """
        base_lr = 5e-4
        warmup_lr = base_lr * 0.1 * (1.0 + 3e-4 * iteration)
        for param_group in optimizer.param_groups:
            param_group['lr'] = warmup_lr
    
    def _adjust_learning_rate(self, optimizer, iteration):
        """
        Adjust learning rate with decay after warmup.
        
        Official LR schedule from train.py:
        - Warmup (0-10k iters): lr = 5e-4 * 0.1 * (1.0 + 3e-4 * iteration)
        - Decay (>10k iters): lr = 2e-4 / (1.0 + 1e-5 * (iteration - 10000))
        
        Args:
            optimizer: PyTorch optimizer
            iteration: Current training iteration
        """
        warmup_iters = 10000
        
        if iteration < warmup_iters:
            # Warmup phase
            self.warmup_learning_rate(optimizer, iteration)
        else:
            # Decay phase (after warmup)
            decay_lr = 2e-4 / (1.0 + 1e-5 * (iteration - warmup_iters))
            for param_group in optimizer.param_groups:
                param_group['lr'] = decay_lr
    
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
        Train the StyTr^2 network.
        
        Args:
            dataset_source: Source dataset name (e.g., 'epistr')
            dataset_reference: Reference dataset name (e.g., 'epistr')
            dataset_split_source: Split for source dataset ('train', 'val', 'test')
            dataset_split_reference: Split for reference dataset
            data_path: Base path for datasets
            checkpoint_path: Checkpoint directory (e.g., /path/to/checkpoints/stytr2/)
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
        
        # Official StyTr^2 preprocessing: Resize(512) -> RandomCrop(256)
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
        
        # Setup optimizer (train entire network)
        # Official implementation trains decoder only, but includes transformer
        # For full training, we train all parameters except frozen VGG
        trainable_params = [p for p in self.network.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=self.config['learning_rate'])
        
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
                            
        # Re-create iterators after prepare (they may have been modified)
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        # Training loop
        self.network.train()
        max_iter = self.config['max_iter']
        
        # Initialize loss variables
        loss = torch.tensor(0.0)
        loss_c = torch.tensor(0.0)
        loss_s = torch.tensor(0.0)
        loss_id1 = torch.tensor(0.0)
        loss_id2 = torch.tensor(0.0)

        for i in tqdm(range(start_iteration, max_iter)):
            # Adjust learning rate
            self._adjust_learning_rate(optimizer, i)
            
            # Get batch - handle both (image, label) tuple format and image-only format
            content_batch = next(content_iter)
            style_batch = next(style_iter)
            
            # Extract images from batch (handle tuple/list format from datasets)
            # Note: Accelerate handles device placement automatically
            if isinstance(content_batch, (tuple, list)):
                content_images = content_batch[0]
            else:
                content_images = content_batch
            
            if isinstance(style_batch, (tuple, list)):
                style_images = style_batch[0]
            else:
                style_images = style_batch
            
            # Forward pass with loss computation
            stylized_images, loss_dict = self.network(
                content_images,
                style_images,
                content_weight=self.config['content_weight'],
                style_weight=self.config['style_weight']
            )
            
            # Extract losses
            loss = loss_dict['loss']
            loss_c = loss_dict['loss_content']
            loss_s = loss_dict['loss_style']
            loss_id1 = loss_dict['loss_identity1']
            loss_id2 = loss_dict['loss_identity2']
            
            # Backward pass
            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()
            
            # Logging
            if (i + 1) % 100 == 0:
                accelerator.print(
                    f"[Iter {i+1}/{max_iter}] "
                    f"Loss: {loss.item():.4f} | "
                    f"Content: {loss_c.item():.4f} | "
                    f"Style: {loss_s.item():.4f} | "
                    f"ID1: {loss_id1.item():.4f} | "
                    f"ID2: {loss_id2.item():.4f} | "
                    f"LR: {optimizer.param_groups[0]['lr']:.6f}"
                )
            
            # WandB logging
            if use_wandb and accelerator.is_main_process:
                try:
                    import wandb
                    wandb.log({
                        'iteration': i + 1,
                        'loss/total': loss.item(),
                        'loss/content': loss_c.item(),
                        'loss/style': loss_s.item(),
                        'loss/identity1': loss_id1.item(),
                        'loss/identity2': loss_id2.item(),
                        'learning_rate': optimizer.param_groups[0]['lr']
                    })
                except ImportError:
                    pass
            
            # Save checkpoint at intervals
            if (i + 1) % self.config['save_interval'] == 0:
                accelerator.print(f"Saving checkpoint at iteration {i+1}...")
                accelerator.wait_for_everyone()
                
                # Use custom checkpointing utility
                metadata = {
                    'iteration': i + 1,
                    'loss': loss.item(),
                    'config': self.config
                }
                save_latest_checkpoint(accelerator, checkpoint_path, metadata)
                
                accelerator.print(f"✓ Checkpoint saved")
        
        # Training complete - save final model
        accelerator.print("\n" + "="*80)
        accelerator.print("Training complete! Saving final model...")
        accelerator.wait_for_everyone()
        
        # Save final model weights
        save_model(accelerator, self.network, final_model_path)
        
        # Rename latest checkpoint to final
        rename_latest_to_final(checkpoint_path)
        
        accelerator.print(f"✓ Final model saved to {final_model_path}")
        accelerator.print("="*80 + "\n")
