"""
Stylizing ViT Method Implementation
"""

import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from torchvision import transforms
from torchvision.transforms import v2
from timm.scheduler import CosineLRScheduler
import torch.optim as optim

from experiments.data import create_dataset
from experiments.utils.training import (
    get_resume_epoch,
    save_latest_checkpoint,
    save_model,
    rename_latest_to_final,
)

from .net import StylizingViTNet


class StylizingViTMethod:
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
        
        if pretrained_weights and Path(pretrained_weights).exists():
            self._initialize_network(Path(pretrained_weights))
        elif for_training:
            self.network = StylizingViTNet(
                 backbone=self.config['backbone'],
                 train=True,
                 input_size=self.config['input_size'],
                 in_channel=3,
                 encoder_patch_size=self.config['patch_size'],
                 encoder_embed_dim=self.config['embed_dim'],
                 encoder_depth=self.config['depth'],
                 encoder_num_heads=self.config['num_heads']
            )
            self.network.to(self.device)
        else:
            raise ValueError("Must provide pretrained_weights or set for_training=True")

    def get_default_config(self) -> dict:
        return {
            'backbone': 'base',
            'input_size': 224,
            'patch_size': 16,
            'embed_dim': 768,
            'depth': 12,
            'num_heads': 12,
            
            'epochs': 50,
            'batch_size': 32,  # originally 64 but we use 2 GPUs a 32 to fit in memory,
            'learning_rate': 1e-3,
            'weight_decay': 0.05,
            'save_interval': 5,
            
            # Loss Weights
            'lambda_identity': 70.0,
            'lambda_consistency': 1.0,
            'lambda_anatomical': 7.0,
            'lambda_style': 10.0,
        }

    @property
    def native_size(self) -> int:
        """Return the native input size for the model."""
        return self.config['input_size']

    def get_native_image_size(self) -> int:
        """Return the native input size for the model."""
        return self.config['input_size']

    def _initialize_network(self, weights_path: Path):
        print(f"Loading StylizingViT from {weights_path}")
        self.network = StylizingViTNet(
                 backbone=self.config['backbone'],
                 train=self.for_training,
                 input_size=self.config['input_size'],
                 in_channel=3,
                 encoder_patch_size=self.config['patch_size'],
                 encoder_embed_dim=self.config['embed_dim'],
                 encoder_depth=self.config['depth'],
                 encoder_num_heads=self.config['num_heads']
        )
        # Try loading state dict
        state_dict = torch.load(weights_path, map_location=self.device)
        
        # Filter out vgg_encoder keys if model doesn't have vgg_encoder (inference mode)
        # The vgg_encoder is only initialized when train=True, but checkpoints may contain it
        if not self.for_training:
            state_dict = {
                k: v for k, v in state_dict.items()
                if not k.startswith('vgg_encoder.')
            }
            print("Filtered out vgg_encoder weights for inference mode")
        
        self.network.load_state_dict(state_dict)

        self.network.encoder.requires_grad_(True)
        self.network.bottleneck.requires_grad_(True)
        self.network.post_process_conv.requires_grad_(True)

        # Set vgg_encoder to eval mode and ensure its parameters are not updated
        # (only exists when for_training=True)
        if hasattr(self.network, 'vgg_encoder') and self.network.vgg_encoder is not None:
            self.network.vgg_encoder.requires_grad_(False)
            self.network.vgg_encoder.eval()
             
        self.network.to(self.device)
        if not self.for_training:
            self.network.eval()
            
    def __call__(self, content, style):
        """
        Inference Style Transfer
        """
        if self.network is None:
            raise RuntimeError("Network not initialized")
        
        self.network.eval()
        with torch.no_grad():
            output = self.network(content, style)
            
        return output.clamp(0, 1)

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
        
        transform = transforms.Compose([
            v2.Resize((self.config['input_size'], self.config['input_size'])),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])
        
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
            num_workers=4
        )
        
        # Optimizer
        params_to_optimize = (
            list(self.network.encoder.parameters())
            + list(self.network.bottleneck.parameters())
            + list(self.network.post_process_conv.parameters())
        )
    
        optimizer = optim.AdamW(
            params_to_optimize,
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        
        lr_scheduler = CosineLRScheduler(optimizer, t_initial=self.config['epochs'])
        
        self.network, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            self.network, optimizer, dataloader, lr_scheduler
        )
        
        start_epoch = 0
        if resume_from_checkpoint:
            try:
                accelerator.load_state(str(checkpoint_path))
                start_epoch = get_resume_epoch(checkpoint_path)
                accelerator.print(f"Resumed from epoch {start_epoch}")
            except Exception as e:
                accelerator.print(f"Failed to resume: {e}")
                
        # Set the model to train mode
        self.network.module.encoder.train()
        self.network.module.bottleneck.train()
        self.network.module.post_process_conv.train()
        
        for epoch in tqdm(range(start_epoch, self.config['epochs']), disable=not accelerator.is_main_process):
            epoch_loss = 0.0
            steps = 0
            
            for batch in dataloader:
                if isinstance(batch, (list, tuple)):
                    x = batch[0]
                else:
                    x = batch

                # Forward
                with accelerator.accumulate(self.network):
                    # Run the forward pass
                    loss, _ = self.network(x)

                    # Calculate the total loss
                    loss_train = (
                        self.config['lambda_identity'] * loss.identity
                        + self.config['lambda_consistency'] * loss.consistency
                        + self.config['lambda_anatomical'] * loss.anatomical
                        + self.config['lambda_style'] * loss.style
                    )
                    
                    optimizer.zero_grad()
                    # Backward pass, weight and lr scheduler update
                    accelerator.backward(loss_train)

                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                    optimizer.step()
                    # lr_scheduler.step_update(
                    #     num_updates=num_updates
                    # )  # Good practice to update timm scheduler twice
                    
                epoch_loss += loss_train.item()
                steps += 1
                
            avg_loss = epoch_loss / steps if steps > 0 else 0
            if lr_scheduler is not None:
                lr_scheduler.step(epoch + 1)
                 
            # Logging
            accelerator.print(f"Epoch {epoch+1}/{self.config['epochs']}: Avg Loss {avg_loss:.4f}")
            if use_wandb and accelerator.is_main_process:
                accelerator.log({
                    'loss/total': loss_train.item(),
                    'learning_rate': optimizer.param_groups[0]['lr'],
                },
                step=epoch + 1)
            
            # Save
            if (epoch + 1) % self.config['save_interval'] == 0:
                checkpoint_metadata = {
                    'epoch': epoch + 1,
                    'loss': avg_loss
                }

                if use_wandb and hasattr(accelerator, 'get_tracker'):
                    try:
                        wandb_tracker = accelerator.get_tracker("wandb")
                        if wandb_tracker and hasattr(wandb_tracker, 'run'):
                            checkpoint_metadata['wandb_run_id'] = wandb_tracker.run.id
                    except:
                        pass

                save_latest_checkpoint(accelerator, checkpoint_path, metadata=checkpoint_metadata)

        # Training complete - save final checkpoint
        accelerator.print("\n" + "="*80)
        accelerator.print("Training Complete!")
        accelerator.print("="*80)

        # Final Save
        final_meta = {
            'epoch': self.config['epochs'], 
            'loss': avg_loss, 
            'completed': True
        }
        save_latest_checkpoint(accelerator, checkpoint_path, metadata=final_meta)
        
        if accelerator.is_main_process:
            rename_latest_to_final(checkpoint_path)
             
        save_model(accelerator, self.network, final_model_path)
        accelerator.print(f"Saved model to {final_model_path}")
