"""
xAILab Bamberg
University of Bamberg

@description:
MAST (Multi-Adaptation Network) training method implementation
Based on: https://github.com/diyiiyiii/Arbitrary-Style-Transfer-via-Multi-Adaptation-Network
"""

import os
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from torchvision import transforms
from torchvision.transforms import v2
import torch.utils.data as data

from .net import vgg, decoder, MASTNet
from experiments.data import create_dataset
from experiments.utils.training import (
    get_resume_iteration,
    save_latest_checkpoint,
    rename_latest_to_final,
    save_model,
)
from experiments.reference_methods.style_transfer.training_required.adain.method import InfiniteSamplerWrapper


class MASTMethod:
    """
    MAST (Multi-Adaptation Network) for arbitrary style transfer.
    
    Paper: "Arbitrary Style Transfer via Multi-Adaptation Network" (ACM MM 2020)
    Official repo: https://github.com/diyiiyiii/Arbitrary-Style-Transfer-via-Multi-Adaptation-Network
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        pretrained_weights: str = None,
        for_training: bool = False,
        device: str = 'cpu',
    ):
        """
        Initialize MAST method.
        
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
        self.is_initialized = True
    
    def get_default_config(self) -> dict:
        """Get default configuration for MAST."""
        return {
            # Optimizer settings (official MAST values)
            'learning_rate': 1e-4,           # Base learning rate
            'lr_decay': 5e-5,                # Per-iteration learning rate decay
            'optimizer': 'adam',             # Adam optimizer
            'beta1': 0.9,                    # Adam beta1
            'beta2': 0.999,                  # Adam beta2
            
            # Training settings (iteration-based, NOT epoch-based)
            'max_iter': 160000,              # Total training iterations (official)
            'batch_size': 8,                 # Batch size (official)
            
            # Loss weights (official MAST values)
            'content_weight': 1.0,           # Content loss weight
            'style_weight': 5.0,             # Style loss weight
            'identity1_weight': 50,          # Image-level identity loss weight
            'identity2_weight': 1.0,         # Feature-level identity loss weight
            
            # Discrimination loss weights (official MAST: enabled when loss_c+loss_s < 10.0)
            'dis_content_weight': 1.0,       # k1 in paper (official implementation)
            'dis_style_weight': 1.0,         # k2 in paper (official implementation)
            
            # Checkpointing
            'save_interval': 10000,          # Save checkpoint every N iterations (official)
        }
    
    @staticmethod
    def get_native_image_size() -> int:
        """
        Get the native image size that the model was trained with.
        MAST uses 512x512 resize -> 256x256 crop during training.
        
        Returns:
            Native image size (256 for MAST)
        """
        return 256

    def __call__(self, content, style, alpha=None):
        """
        Inference method for MAST.
        
        Performs style transfer using Multi-Adaptation Network.
        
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
            output = self.network(content, style, alpha=alpha)
        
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
            print(f"Initializing MAST for training with VGG from {weights_path}")
            self.vgg_encoder = vgg
            self.vgg_encoder.load_state_dict(torch.load(weights_path, map_location='cpu'))
            self.decoder_net = decoder
            self.network = MASTNet(self.vgg_encoder, self.decoder_net)
            
            # Freeze encoder, enable MA module and decoder training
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
            for param in self.network.ma_module.parameters():
                param.requires_grad = True
            for param in self.network.decoder.parameters():
                param.requires_grad = True
            
            self.network.train()
            self.is_initialized = True
            print("✓ MAST initialized for training (encoder frozen, MA/decoder trainable)")
        else:
            # Inference mode: Load complete trained model
            print(f"Loading MAST checkpoint from {weights_path}")
            self.vgg_encoder = vgg
            self.decoder_net = decoder
            self.network = MASTNet(self.vgg_encoder, self.decoder_net)
            
            # Handle directory or file checkpoint
            if os.path.isdir(weights_path):
                decoder_path = weights_path / "decoder.pth"
                ma_module_path = weights_path / "ma_module.pth"
                if decoder_path.exists() and ma_module_path.exists():
                    self.network.decoder.load_state_dict(torch.load(decoder_path, map_location=self.device))
                    self.network.ma_module.load_state_dict(torch.load(ma_module_path, map_location=self.device))
                else:
                    state_dict_path = weights_path / "pytorch_model.bin"
                    if state_dict_path.exists():
                        self.network.load_state_dict(torch.load(state_dict_path, map_location=self.device))
                    else:
                        raise FileNotFoundError(f"Could not find model files in {weights_path}")
            else:
                state_dict = torch.load(weights_path, map_location=self.device)
                self.network.load_state_dict(state_dict)
            
            self.network.to(self.device)
            for param in self.network.parameters():
                param.requires_grad = False
            
            self.network.eval()
            self.is_initialized = True
            print("✓ MAST model loaded for inference (all weights frozen)")
            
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
        Train the MAST decoder and multi-adaptation module.
        
        Args:
            dataset_source: Source dataset name (e.g., 'chestmnist')
            dataset_reference: Reference dataset name (e.g., 'mscoco')
            dataset_split_source: Split for source dataset ('train', 'val', 'test')
            dataset_split_reference: Split for reference dataset
            data_path: Base path for datasets
            checkpoint_path: Checkpoint directory (e.g., /path/to/checkpoints/mast/)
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
        
        # Official MAST uses 512x512 resize -> 256x256 crop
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
        
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        # Setup optimizer (only train decoder and multi-adaptation module)
        trainable_params = list(self.network.decoder.parameters()) + \
                          list(self.network.ma_module.parameters())
        
        optimizer = torch.optim.Adam(
            trainable_params,
            lr=self.config['learning_rate'],
            betas=(self.config['beta1'], self.config['beta2'])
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
                            
        # Re-create iterators after prepare (they may have been modified)
        content_iter = iter(content_loader)
        style_iter = iter(style_loader)
        
        # Training loop
        self.network.train()
        max_iter = self.config['max_iter']
        
        # Initialize loss variables in case loop doesn't run
        total_loss = torch.tensor(0.0)
        loss_c = torch.tensor(0.0)
        loss_s = torch.tensor(0.0)
        loss_dis_c = torch.tensor(0.0)
        loss_dis_s = torch.tensor(0.0)
        loss_identity1 = torch.tensor(0.0)
        loss_identity2 = torch.tensor(0.0)

        for i in tqdm(range(start_iteration, max_iter)):
            # Adjust learning rate
            self._adjust_learning_rate(optimizer, i)
            
            # Get batch - handle both (image, label) tuple format and image-only format
            content_batch = next(content_iter)
            style_batch = next(style_iter)
            
            # Get second batch for discrimination losses
            content_batch1 = next(content_iter)
            style_batch1 = next(style_iter)
            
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
            
            if isinstance(content_batch1, (tuple, list)):
                content_images1 = content_batch1[0]
            else:
                content_images1 = content_batch1
            
            if isinstance(style_batch1, (tuple, list)):
                style_images1 = style_batch1[0]
            else:
                style_images1 = style_batch1
            
            # Wrap in gradient accumulation context
            with accelerator.accumulate(self.network):
                # Forward pass
                losses = self.network.compute_loss(
                    content_images, content_images1,
                    style_images, style_images1
                )
                
                # Combine losses with official weights
                loss_c = self.config['content_weight'] * losses['content']
                loss_s = self.config['style_weight'] * losses['style']
                loss_identity1 = self.config['identity1_weight'] * losses['identity1']
                loss_identity2 = self.config['identity2_weight'] * losses['identity2']
                
                # Discrimination losses (official MAST warmup logic: loss-based threshold)
                # When (loss_c + loss_s) < 10.0, enable discrimination losses
                if (loss_c + loss_s).item() < 10.0:
                    k1 = self.config['dis_content_weight']  # Should be 1.0 to match official
                    k2 = self.config['dis_style_weight']    # Should be 1.0 to match official
                else:
                    k1 = 0.0
                    k2 = 0.0
                
                loss_dis_c = k1 * losses['dis_content']
                loss_dis_s = k2 * losses['dis_style']
                
                # Total loss (official MAST loss combination)
                total_loss = loss_c + loss_s + loss_dis_c + loss_dis_s + loss_identity1 + loss_identity2
                
                # Backward pass with Accelerate
                optimizer.zero_grad()
                accelerator.backward(total_loss)
                optimizer.step()
            
            # Log progress and metrics
            if (i + 1) % 100 == 0:
                # Log to WandB if enabled
                if use_wandb and accelerator.is_main_process:
                    accelerator.log({
                        'loss/total': total_loss.item(),
                        'loss/content': loss_c.item(),
                        'loss/style': loss_s.item(),
                        'loss/dis_content': loss_dis_c.item(),
                        'loss/dis_style': loss_dis_s.item(),
                        'loss/identity1': loss_identity1.item(),
                        'loss/identity2': loss_identity2.item(),
                        'learning_rate': optimizer.param_groups[0]['lr'],
                    },
                    step=i + 1)
                
                accelerator.print(f"\nIter {i+1}/{max_iter}: Loss: {total_loss.item():.4f} (Content: {loss_c.item():.4f}, Style: {loss_s.item():.4f}, DisC: {loss_dis_c.item():.4f}, DisS: {loss_dis_s.item():.4f})")
                
            # Save checkpoint every save_interval iterations
            if (i + 1) % self.config['save_interval'] == 0:
                accelerator.print(f"Saving checkpoint at iteration {i + 1}...")
                
                # Get WandB run ID if available
                checkpoint_metadata = {
                    'iteration': i + 1,
                    'loss': total_loss.item(),
                    'loss_content': loss_c.item(),
                    'loss_style': loss_s.item(),
                    'loss_dis_content': loss_dis_c.item(),
                    'loss_dis_style': loss_dis_s.item(),
                    'loss_identity1': loss_identity1.item(),
                    'loss_identity2': loss_identity2.item()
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
            'loss': total_loss.item(),
            'loss_content': loss_c.item(),
            'loss_style': loss_s.item(),
            'loss_dis_content': loss_dis_c.item(),
            'loss_dis_style': loss_dis_s.item(),
            'loss_identity1': loss_identity1.item(),
            'loss_identity2': loss_identity2.item(),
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


    def _adjust_learning_rate(self, optimizer, iteration):
        """Adjust learning rate during training."""
        base_lr = self.config['learning_rate']
        lr_decay = self.config['lr_decay']
        lr = base_lr / (1.0 + lr_decay * iteration)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
