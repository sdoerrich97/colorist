"""
SGVIT (Self-supervised Vision Transformers for Generative Domain Generalization)
Method Implementation

Adapted from: https://github.com/sdoerrich97/vits-are-generative-models
"""

import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional
from tqdm import tqdm
from torchvision import transforms
from torchvision.transforms import v2
import numpy as np
from copy import deepcopy
from timm.optim import AdamW
from timm.scheduler import CosineLRScheduler

from experiments.data import create_dataset
from experiments.utils.training import (
    get_resume_epoch,
    save_latest_checkpoint,
    rename_latest_to_final,
    save_model,
)

from .net import SGVITSNet

class SGVITSMethod:
    """
    SGVITS (Self-supervised Vision Transformers for Generative Domain Generalization) Method for Generative Domain Generalization / Style Transfer.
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
        self.batch_size = self.config['batch_size']
        
        # Initialize
        if pretrained_weights and Path(pretrained_weights).exists():
           self._initialize_network(Path(pretrained_weights))
        elif for_training:
            # Initialize fresh network
             self.network = SGVITSNet(
                img_size=self.config['img_size'],
                in_channel=3,
                num_mixes=self.config['num_mixes'],
                patch_size=self.config['patch_size'],
                embedding_dim=self.config['embedding_dim'],
                depth=self.config['depth'],
                num_heads=self.config['num_heads'],
                mlp_ratio=self.config['mlp_ratio'],
                norm_layer=self.config['norm_layer']
            )
             self.network.to(self.device)
        else:
            raise ValueError("Must provide valid pretrained_weights for inference or set for_training=True")

    def get_default_config(self) -> dict:
        """Hyperparameters from official config."""
        return {
            'learning_rate': 0.001,
            'weight_decay': 0.05,
            'batch_size': 32,  # 64 (original)
            'epochs': 50,
            'save_interval': 5,
            
            # Model Params
            'img_size': 224,
            'num_mixes': 4,
            'patch_size': 16,
            'embedding_dim': 768,
            'depth': 12,
            'num_heads': 16,
            'mlp_ratio': 4.0,
            'norm_layer': 'nn.LayerNorm',
            
            # Loss weights (implicit in official code sum=1.0)
            'loss_weight_recon': 1.0,
            'loss_weight_cons': 1.0, 
        }

    @staticmethod
    def get_native_image_size() -> int:
        return 224
        
    def _initialize_network(self, weights_path: Path):
        print(f"Loading SGVITS model from {weights_path}")
        self.network = SGVITSNet(
            img_size=self.config['img_size'],
            in_channel=3,
            num_mixes=self.config['num_mixes'],
            patch_size=self.config['patch_size'],
            embedding_dim=self.config['embedding_dim'],
            depth=self.config['depth'],
            num_heads=self.config['num_heads'],
            mlp_ratio=self.config['mlp_ratio'],
            norm_layer=self.config['norm_layer']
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
            output = self.network.mix(content, style)
            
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
        **kwargs # Ignore others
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

        # Transforms for Pretraining
        transform = transforms.Compose([
            v2.Resize((self.config['img_size'], self.config['img_size'])),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])

        # Dataset (Only source needed for self-supervision)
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
        )
        
        # Gradient accumulation (matching official code)
        gradient_accumulation_steps = 1

        # Optimizer (timm AdamW matching official code)
        optimizer = AdamW(
            self.network.parameters(),
            lr=self.config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.config['weight_decay']
        )
        
        # Scheduler
        lr_scheduler = CosineLRScheduler(optimizer, t_initial=self.config['epochs'])

        self.network, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            self.network, optimizer, dataloader, lr_scheduler
        )
        
        start_epoch = 0
        if resume_from_checkpoint:
             try:
                accelerator.load_state(str(checkpoint_path))
                start_epoch = get_resume_epoch(checkpoint_path)
                accelerator.print(f"Resumed from epoch {start_epoch})")
             except Exception as e:
                accelerator.print(f"Failed to resume: {e}")

        self.network.train()
        
        for epoch in tqdm(range(start_epoch, self.config['epochs']), disable=not accelerator.is_main_process):
            epoch_loss = 0.0
            steps = 0
             
            for i, batch in enumerate(dataloader):
                if isinstance(batch, (list, tuple)):
                    images = batch[0]
                else:
                    images = batch

                # Forward pass
                l_rec, l_con_a, l_con_c, psnr, _, _ = self.network(images)

                # Calculate the total loss
                loss = l_rec + l_con_a + l_con_c
                loss = loss / gradient_accumulation_steps

                # Backward pass and update weights
                accelerator.backward(loss)

                if (i + 1) % gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                epoch_loss += loss.item()
                steps += 1
             
            avg_loss = epoch_loss / steps if steps > 0 else 0
            
            # Update scheduler (per epoch as in original)
            if lr_scheduler is not None:
                lr_scheduler.step(epoch)
            
            # Logging
            accelerator.print(f"Epoch {epoch+1}/{self.config['epochs']}: Avg Loss {avg_loss:.4f}")
            if use_wandb and accelerator.is_main_process:
                accelerator.log({
                    'loss/total': loss.item(),
                    'loss/rec': l_rec.item(),
                    'loss/con_a': l_con_a.item(),
                    'loss/con_c': l_con_c.item(),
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

