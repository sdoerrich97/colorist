"""
xAILab Bamberg
University of Bamberg

@description:
SANET method implementation for reference methods framework
Based on: https://github.com/GlebSBrykin/SANET

Paper: "Arbitrary Style Transfer with Style-Attentional Networks"
Authors: Dae Young Park, Kwang Hee Lee
Conference: CVPR 2019
"""

from pathlib import Path
import torch
import torch.nn as nn
import torch.utils.data as data
import numpy as np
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
from experiments.reference_methods.style_transfer.training_required.sanet.net import (
    SANETNet, vgg, decoder, mean_variance_norm
)


class SANETMethod:
    """
    SANET (Style-Attentional Network) style transfer method.
    
    Paper: "Arbitrary Style Transfer with Style-Attentional Networks"
    Authors: Dae Young Park, Kwang Hee Lee
    Conference: CVPR 2019
    
    SANET uses style-attentional modules to perform arbitrary style transfer by
    computing attention-weighted style features at multiple scales (relu4_1 and relu5_1).
    """
    
    def __init__(
        self,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        """
        Initialize SANET method.
        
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
        Get default configuration from official SANET implementation.
        
        CRITICAL: ALL values match official repository EXACTLY.
        
        Source references (from Train.ipynb):
        - learning_rate: line 391 (lr=1e-4)
        - lr_decay: line 392 (lr_decay=5e-5)
        - max_iter: line 393 (max_iter=160000)
        - batch_size: line 394 (batch_size=5)
        - content_weight: line 401 (content_weight=1.0)
        - style_weight: line 400 (style_weight=3.0)
        - identity weights: line 447 (l_identity1 * 50 + l_identity2 * 1)
        - save_model_interval: line 403 (save_model_interval=1000)
        - Image preprocessing: lines 348-351 (Resize 512, RandomCrop 256)
        """
        return {
            # Optimizer settings (from Train.ipynb lines 391-392, 431-436)
            'learning_rate': 1e-4,  # line 391
            'optimizer': 'adam',
            'beta1': 0.9,  # Adam default
            'beta2': 0.999,  # Adam default
            
            # Learning rate schedule (from Train.ipynb line 376)
            # Formula: lr = base_lr / (1.0 + lr_decay * iteration)
            'lr_policy': 'iteration_decay',
            'lr_decay': 5e-5,  # line 392
            
            # Training parameters (from Train.ipynb lines 393-394)
            'max_iter': 160000,  # line 393
            'batch_size': 5,  # line 394
            
            # Loss weights (from Train.ipynb lines 400-401, 447)
            'content_weight': 1.0,  # line 401
            'style_weight': 3.0,  # line 400
            'identity1_weight': 50.0,  # line 447 (l_identity1 * 50)
            'identity2_weight': 1.0,  # line 447 (l_identity2 * 1)
            
            # Checkpointing (from Train.ipynb line 403)
            'save_interval': 1000,  # line 403 (save_model_interval)
            
            # Image preprocessing (from Train.ipynb lines 348-351)
            'load_size': 512,  # line 349
            'crop_size': 256,  # line 350
            
            # Network initialization
            'init_type': 'default',  # Uses pretrained VGG
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """Return native image resolution from official implementation."""
        return 256  # From Train.ipynb line 350 (RandomCrop 256)
    
    def __call__(self, content, style, alpha=None):
        """
        Inference method.
        
        Args:
            content: Content image tensor (B, 3, H, W) in [0, 1]
            style: Style image tensor (B, 3, H, W) in [0, 1]
            alpha: Style strength (not used in SANET, kept for compatibility)
            
        Returns:
            Stylized image tensor (B, 3, H, W) in [0, 1]
        """
        if self.network is None:
            raise RuntimeError("Model not initialized. Call initialize_for_training() or load_checkpoint() first.")
        
        self.network.eval()
        with torch.no_grad():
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
            # Training mode: Load only VGG encoder weights
            print(f"Initializing SANET for training with VGG from {weights_path}")
            vgg_encoder = vgg
            vgg_encoder.load_state_dict(torch.load(weights_path, weights_only=True))
            vgg_encoder = nn.Sequential(*list(vgg_encoder.children())[:44])  # up to relu5_1
            decoder_net = decoder
            self.network = SANETNet(vgg_encoder, decoder_net)
            
            # Freeze encoder, enable decoder and transform modules training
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
            
            self.network.train()
            self.is_initialized = True
            print("✓ SANET initialized for training (encoder frozen, decoder trainable)")
        else:
            # Inference mode: Load complete trained model
            print(f"Loading SANET checkpoint from {weights_path}")
            vgg_encoder = vgg
            vgg_encoder = nn.Sequential(*list(vgg_encoder.children())[:44])
            decoder_net = decoder
            self.network = SANETNet(vgg_encoder, decoder_net)
            
            checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
            state_dict = checkpoint['network'] if isinstance(checkpoint, dict) and 'network' in checkpoint else checkpoint
            self.network.load_state_dict(state_dict)
            self.network.to(self.device)
            
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.eval()
            self.is_initialized = True
            print("✓ SANET model loaded for inference (all weights frozen)")
    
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
        Train SANET model using iteration-based training.
        
        CRITICAL: Uses official SANET hyperparameters and training procedure.
        
        Training procedure from Train.ipynb:
        - Iteration-based (not epoch-based)
        - Learning rate decay: lr = base_lr / (1.0 + lr_decay * iteration)
        - Loss: content + style + identity1*50 + identity2*1
        - Saves checkpoint every 1000 iterations
        
        Args:
            dataset_source: Source dataset name (content images)
            dataset_reference: Reference dataset name (style images)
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
        
        # Create datasets using project's data factory
        # Match official SANET preprocessing: Resize(512), RandomCrop(256), ToTensor
        transform = v2.Compose([
            v2.Resize(self.config['load_size']),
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
        
        # Create infinite data loaders (iteration-based training)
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
        
        # Setup optimizer with OFFICIAL hyperparameters
        # From Train.ipynb lines 431-436
        optimizer = torch.optim.Adam([
            {'params': self.network.decoder.parameters()},
            {'params': self.network.transform.parameters()}
        ], lr=self.config['learning_rate'])
        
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
                
                accelerator.print(f"Resuming from iteration {start_iter}")
            except Exception as e:
                accelerator.print(f"Error loading checkpoint: {e}")
                accelerator.print("Starting from scratch")
        
        # Initialize WandB if enabled
        if accelerator.is_main_process and use_wandb:
            run_name = f"{dataset_source}-{dataset_reference}_sanet"
            accelerator.init_trackers(
                project_name="colorist-pretraining",
                config=self.config,
                init_kwargs={"wandb": {"name": run_name}}
            )
        
        # ====================================================================
        # ITERATION-BASED TRAINING LOOP (from Train.ipynb lines 440-476)
        # ====================================================================
        max_iter = self.config['max_iter']
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        self.network.train()
        
        accelerator.print(f"\nStarting SANET training for {max_iter} iterations")
        accelerator.print(f"Batch size: {self.config['batch_size']}")
        accelerator.print(f"Initial learning rate: {self.config['learning_rate']}")
        accelerator.print(f"LR decay: {self.config['lr_decay']}")
        accelerator.print("="*80 + "\n")
        
        for i in tqdm(range(start_iter, max_iter), disable=not accelerator.is_main_process):
            # Adjust learning rate (official schedule from line 376)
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
                # Forward and compute loss (from Train.ipynb lines 445-447)
                loss_dict = self.network.compute_loss(content_images, style_images)
                
                # EXACT loss formula from official implementation (line 447)
                loss_c = self.config['content_weight'] * loss_dict['content']
                loss_s = self.config['style_weight'] * loss_dict['style']
                loss = loss_c + loss_s + \
                       loss_dict['identity1'] * self.config['identity1_weight'] + \
                       loss_dict['identity2'] * self.config['identity2_weight']
                
                # Backward
                optimizer.zero_grad()
                accelerator.backward(loss)
                optimizer.step()
            
            # Logging
            if (i + 1) % 100 == 0:
                if use_wandb and accelerator.is_main_process:
                    accelerator.log({
                        'loss/total': loss.item(),
                        'loss/content': loss_c.item(),
                        'loss/style': loss_s.item(),
                        'loss/identity1': loss_dict['identity1'].item(),
                        'loss/identity2': loss_dict['identity2'].item(),
                        'learning_rate': optimizer.param_groups[0]['lr'],
                    }, step=i + 1)
                
                accelerator.print(
                    f"Iter {i+1}/{max_iter}: "
                    f"Total={loss.item():.4f} "
                    f"Content={loss_c.item():.4f} "
                    f"Style={loss_s.item():.4f} "
                    f"ID1={loss_dict['identity1'].item():.4f} "
                    f"ID2={loss_dict['identity2'].item():.4f} "
                    f"LR={optimizer.param_groups[0]['lr']:.6f}"
                )
            
            # CRITICAL: Save checkpoint using project utilities
            if (i + 1) % self.config['save_interval'] == 0:
                accelerator.print(f"\nSaving checkpoint at iteration {i+1}")
                
                checkpoint_metadata = {
                    'iteration': i + 1,
                    'total_iters': max_iter,
                    'loss': loss.item(),
                    'learning_rate': optimizer.param_groups[0]['lr'],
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
        accelerator.print("SANET Training Complete!")
        accelerator.print("="*80)
        
        # Save final checkpoint with metadata
        final_metadata = {
            'iteration': max_iter,
            'training_complete': True,
            'final_lr': optimizer.param_groups[0]['lr'],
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
    
    def _adjust_learning_rate(self, optimizer, iteration, base_lr, lr_decay):
        """
        Adjust learning rate following official SANET implementation.
        
        Formula from Train.ipynb line 376:
        lr = base_lr / (1.0 + lr_decay * iteration)
        
        This is an iteration-based decay (not exponential or step-based).
        """
        lr = base_lr / (1.0 + lr_decay * iteration)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


class InfiniteSamplerWrapper(data.sampler.Sampler):
    """
    Wrapper for infinite sampling during iteration-based training.
    
    From Train.ipynb lines 315-328.
    """
    
    def __init__(self, data_source):
        self.num_samples = len(data_source)
    
    def __iter__(self):
        return iter(self._infinite_sampler())
    
    def _infinite_sampler(self):
        """Generate infinite random indices."""
        while True:
            order = np.random.permutation(self.num_samples)
            for idx in order:
                yield idx
    
    def __len__(self):
        return 2 ** 31
