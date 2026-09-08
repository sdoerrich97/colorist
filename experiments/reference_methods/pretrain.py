"""
xAILab Bamberg
University of Bamberg

@description:
Common pretraining script for all reference methods that require training.
"""

import argparse
import sys
from pathlib import Path

from accelerate import Accelerator

# AdaAttN, AesPA-Net and CAST are integrated but not reported in the paper and
# are not part of the public release; they are imported inside their own dispatch
# branch so this module stays importable without them.
from experiments.reference_methods.medical_color_transfer.contrimix.method import ContriMixMethod
from experiments.reference_methods.medical_color_transfer.sgvits.method import SGVITSMethod
from experiments.reference_methods.medical_color_transfer.stylizing_vit.method import (
    StylizingViTMethod,
)
from experiments.reference_methods.style_transfer.training_required.adain.method import AdaINMethod
from experiments.reference_methods.style_transfer.training_required.artflow.method import (
    ArtFlowMethod,
)
from experiments.reference_methods.style_transfer.training_required.efdm.method import EFDMMethod
from experiments.reference_methods.style_transfer.training_required.iecontrast.method import (
    IEContrASTMethod,
)
from experiments.reference_methods.style_transfer.training_required.mast.method import MASTMethod
from experiments.reference_methods.style_transfer.training_required.sanet.method import SANETMethod
from experiments.reference_methods.style_transfer.training_required.styleformer.method import (
    StyleFormerMethod,
)
from experiments.reference_methods.style_transfer.training_required.stytr2.method import (
    StyTr2Method,
)
from experiments.utils.training import get_wandb_run_id, init_trackers_resilient


def get_available_training_methods() -> dict[str, str]:
    """Get dictionary of methods that require training and their import paths."""
    return {
        "adain": "style_transfer.training_required.adain.AdaINMethod",
        "adaattn": "future.style_transfer.adaattn.AdaAttNMethod",
        "aespanet": "future.style_transfer.aespanet.AesPANetMethod",
        "artflow": "style_transfer.training_required.artflow.ArtFlowMethod",
        "cast": "future.style_transfer.cast.CASTMethod",
        "efdm": "style_transfer.training_required.efdm.EFDMMethod",
        "iecontrast": "style_transfer.training_required.iecontrast.IEContrASTMethod",
        "mast": "style_transfer.training_required.mast.MASTMethod",
        "sanet": "style_transfer.training_required.sanet.SANETMethod",
        "styleformer": "style_transfer.training_required.styleformer.StyleFormerMethod",
        "stytr2": "style_transfer.training_required.stytr2.StyTr2Method",
        "photowct2": "photorealistic_color_transfer.training_required.photowct2.PhotoWCT2Method",
        "photonas": "photorealistic_color_transfer.training_required.photonas.PhotoNASMethod",
        "sgvits": "medical_color_transfer.sgvits.SGVITSMethod",
        "contrimix": "medical_color_transfer.contrimix.ContriMixMethod",
        "stylizing_vit": "medical_color_transfer.stylizing_vit.StylizingViTMethod",
    }


def train_method(
    method_name: str,
    dataset_source: str,
    dataset_reference: str,
    dataset_split_source: str = "train",
    dataset_split_reference: str = "train",
    data_path: str = "/data/local/colorist/data",
    checkpoint_base_path: str = "/data/local/colorist/reference_methods/checkpoints",
    output_path: str = "/data/local/colorist/models/pretrain",
    seed_source: int = 265017005,
    seed_reference: int = 123456789,
    resume_from_checkpoint: bool = False,
    use_wandb: bool = False,
    wandb_project: str = "colorist-pretraining",
    wandb_entity: str = "ofu-xai",
    wandb_path: str | None = None,
    gradient_accumulation_steps: int = 1,
):
    """
    Train a reference method with multi-GPU support using Accelerate.

    Args:
        method_name: Name of the method to train
        dataset_source: Source dataset name
        dataset_reference: Reference dataset name
        dataset_split_source: Source dataset split
        dataset_split_reference: Reference dataset split
        data_path: Path to datasets
        checkpoint_base_path: Base directory for checkpoints
        seed_source: Random seed for source dataset
        seed_reference: Random seed for reference dataset
        resume_from_checkpoint: Whether to resume from latest checkpoint if available
        use_wandb: Whether to enable WandB tracking
        wandb_project: WandB project name
        wandb_entity: WandB entity name
        wandb_path: Directory for WandB logs (default: wandb/ in current directory)
        gradient_accumulation_steps: Number of gradient accumulation steps
    """
    # Determine checkpoint save directory and final model weights filename
    checkpoint_path = Path(checkpoint_base_path) / method_name
    latest_checkpoint_path = checkpoint_path / f"{dataset_source}-{dataset_reference}_latest"
    latest_checkpoint_path.mkdir(parents=True, exist_ok=True)

    run_name = f"{dataset_source}-{dataset_reference}_{method_name}"
    final_model_path = Path(output_path) / f"{run_name}.pth"

    # Set WandB directory if specified
    if wandb_path is not None:
        import os

        os.environ["WANDB_DIR"] = wandb_path
        # Create directory if it doesn't exist
        Path(wandb_path).mkdir(parents=True, exist_ok=True)

    # Initialize accelerator with gradient accumulation, and logging
    log_with = ["wandb"] if use_wandb else None
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps, log_with=log_with
    )

    # Method-specific initialization
    if method_name == "adain":
        # VGG encoder must be in checkpoint_path (see adain/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/adain/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/adain/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/adain/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize AdaIN method with VGG weights from {pretrained_vgg}")
        method = AdaINMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "adaattn":
        # VGG encoder must be in checkpoint_path (see adaattn/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/adaattn/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/adaattn/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/adaattn/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize AdaAttN method with VGG weights from {pretrained_vgg}")
        from experiments.reference_methods.future.style_transfer.adaattn.method import AdaAttNMethod
        method = AdaAttNMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "aespanet":
        # VGG encoder must be in checkpoint_path (see aespanet/__init__.py for instructions)
        # Local:  /data/local/colorist/checkpoints/reference_methods/aespanet/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/aespanet/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print(
                "Please copy vgg_normalised.pth to the aespanet checkpoint directory."
            )
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/aespanet/__init__.py for instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize AesPA-Net method with VGG weights from {pretrained_vgg}")
        from experiments.reference_methods.future.style_transfer.aespanet.method import (
            AesPANetMethod,
        )
        method = AesPANetMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "artflow":
        # VGG encoder must be in checkpoint_path (see artflow/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/artflow/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/artflow/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/artflow/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize ArtFlow method with VGG weights from {pretrained_vgg}")
        method = ArtFlowMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "efdm":
        # VGG encoder must be in checkpoint_path (see efdm/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/efdm/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/efdm/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/efdm/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize EFDM method with VGG weights from {pretrained_vgg}")
        method = EFDMMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "iecontrast":
        # VGG encoder must be in checkpoint_path (see iecontrast/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/iecontrast/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/iecontrast/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/iecontrast/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize IEContrAST method with VGG weights from {pretrained_vgg}")
        method = IEContrASTMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "sanet":
        # VGG encoder must be in checkpoint_path (see sanet/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/sanet/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/sanet/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/sanet/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize SANET method with VGG weights from {pretrained_vgg}")
        method = SANETMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "styleformer":
        # VGG-16 weights must be in checkpoint_path (see styleformer/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/styleformer/vgg16-397923af.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/styleformer/vgg16-397923af.pth
        pretrained_vgg = checkpoint_path / "vgg16-397923af.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG-16 not found at {pretrained_vgg}")
            accelerator.print("Please download vgg16-397923af.pth:")
            accelerator.print("  wget https://download.pytorch.org/models/vgg16-397923af.pth")
            accelerator.print(f"  mv vgg16-397923af.pth {pretrained_vgg}")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/styleformer/__init__.py for details."
            )
            sys.exit(1)

        accelerator.print(
            f"Initialize StyleFormer method with VGG-16 weights from {pretrained_vgg}"
        )
        method = StyleFormerMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "stytr2":
        # VGG normalised weights must be in checkpoint_path (see stytr2/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/stytr2/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/stytr2/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/stytr2/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize StyTr2 method with VGG weights from {pretrained_vgg}")
        method = StyTr2Method(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "cast":
        # CAST requires both VGG encoder and style VGG (see cast/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/cast/vgg_normalised.pth
        #         /data/local/colorist/checkpoints/reference_methods/cast/style_vgg.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/cast/vgg_normalised.pth
        #          $WORK/colorist/checkpoints/reference_methods/cast/style_vgg.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"
        pretrained_style_vgg = checkpoint_path / "style_vgg.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/cast/__init__.py for download instructions."
            )
            sys.exit(1)

        if not pretrained_style_vgg.exists():
            accelerator.print(f"\nError: Pre-trained style VGG not found at {pretrained_style_vgg}")
            accelerator.print("Please download style_vgg.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/cast/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize CAST method with VGG weights from {pretrained_vgg}")
        accelerator.print(f"  and style VGG weights from {pretrained_style_vgg}")
        from experiments.reference_methods.future.style_transfer.cast.method import CASTMethod
        method = CASTMethod(
            pretrained_weights=pretrained_vgg,
            pretrained_style_vgg_path=pretrained_style_vgg,
            for_training=True,
        )

    elif method_name == "mast":
        # MAST VGG encoder must be in checkpoint_path (see mast/__init__.py for download links)
        # Local:  /data/local/colorist/checkpoints/reference_methods/mast/vgg_normalised.pth
        # Cluster: $WORK/colorist/checkpoints/reference_methods/mast/vgg_normalised.pth
        pretrained_vgg = checkpoint_path / "vgg_normalised.pth"

        if not pretrained_vgg.exists():
            accelerator.print(f"\nError: Pre-trained VGG not found at {pretrained_vgg}")
            accelerator.print("Please download vgg_normalised.pth manually.")
            accelerator.print(
                "See experiments/reference_methods/style_transfer/training_required/mast/__init__.py for download instructions."
            )
            sys.exit(1)

        accelerator.print(f"Initialize MAST method with VGG weights from {pretrained_vgg}")
        method = MASTMethod(pretrained_weights=pretrained_vgg, for_training=True)

    elif method_name == "sgvits":
        accelerator.print("Initialize SGVITS method (trained from scratch, no VGG required)")
        method = SGVITSMethod(for_training=True, device=accelerator.device)

    elif method_name == "stylizing_vit":
        accelerator.print("Initialize Stylizing ViT method (trained from scratch)")
        method = StylizingViTMethod(for_training=True, device=accelerator.device)

    elif method_name == "contrimix":
        accelerator.print("Initialize ContriMix method (trained from scratch)")
        method = ContriMixMethod(for_training=True)

    else:
        raise ValueError(f"Method initialization not implemented for: {method_name}")

    # Get method-specific configurations
    config = method.get_default_config()

    accelerator.print("\\nMethod Configuration:")
    for key, value in config.items():
        accelerator.print(f"  {key}: {value}")
    accelerator.print("=" * 80)

    if accelerator.is_main_process:
        # Initialize WandB if enabled
        if use_wandb:
            print("\nInitializing WandB tracking...")
            wandb_config = {
                "method": method_name,
                "dataset_source": dataset_source,
                "dataset_reference": dataset_reference,
                "dataset_split_source": dataset_split_source,
                "dataset_split_reference": dataset_split_reference,
                "seed_source": seed_source,
                "seed_reference": seed_reference,
            }
            wandb_config.update(config)  # Add method config to WandB config

            # Check if resuming from checkpoint and get WandB run ID
            wandb_run_id = None
            wandb_resume = "never"  # Default: don't resume

            if resume_from_checkpoint and latest_checkpoint_path.exists():
                wandb_run_id = get_wandb_run_id(latest_checkpoint_path)
                if wandb_run_id:
                    wandb_resume = "allow"  # Resume if run exists, create new if not
                    print(f"Found WandB run ID: {wandb_run_id}")
                    print(f"WandB will attempt to resume run: {wandb_run_id}")

            # Initialize trackers with proper init_kwargs for wandb
            wandb_init_kwargs = {"entity": wandb_entity, "name": run_name, "resume": wandb_resume}

            # Add run ID if resuming
            if wandb_run_id:
                wandb_init_kwargs["id"] = wandb_run_id

            init_trackers_resilient(
                accelerator,
                project_name=wandb_project,
                config=wandb_config,
                init_kwargs={"wandb": wandb_init_kwargs},
            )
            print("✓ WandB initialized successfully")
        print(f"✓ {method_name} initialized successfully")

    # Train the method (pass accelerator for distributed training)
    method.train(
        dataset_source=dataset_source,
        dataset_reference=dataset_reference,
        dataset_split_source=dataset_split_source,
        dataset_split_reference=dataset_split_reference,
        data_path=data_path,
        checkpoint_path=latest_checkpoint_path,
        final_model_path=final_model_path,
        seed_source=seed_source,
        seed_reference=seed_reference,
        accelerator=accelerator,  # Pass accelerator for multi-GPU support
        resume_from_checkpoint=resume_from_checkpoint,  # Pass resume flag
        use_wandb=use_wandb,  # Pass WandB flag
    )

    accelerator.print("\n" + "=" * 80)
    accelerator.print("✓ Training Complete!")
    accelerator.print("=" * 80)
    accelerator.end_training()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(
        description="Train reference methods that require training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Method selection
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=list(get_available_training_methods().keys()),
        help="Method to train",
    )

    # Dataset arguments
    parser.add_argument(
        "--data_path", type=str, default="/data/local/colorist/data", help="Path to datasets"
    )
    parser.add_argument("--dataset_source", type=str, required=True, help="Source dataset name")
    parser.add_argument(
        "--dataset_reference", type=str, required=True, help="Reference dataset name"
    )
    parser.add_argument(
        "--dataset_split_source", type=str, default="train", help="Source dataset split"
    )
    parser.add_argument(
        "--dataset_split_reference", type=str, default="train", help="Reference dataset split"
    )
    parser.add_argument(
        "--seed_source", type=int, default=265017005, help="Random seed for source dataset"
    )
    parser.add_argument(
        "--seed_reference", type=int, default=123456789, help="Random seed for reference dataset"
    )
    parser.add_argument(
        "--checkpoint_base_path",
        type=str,
        default="/data/local/colorist/checkpoints",
        help="Base directory for checkpoints",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="/data/local/colorist/models/pretrain",
        help="Output directory for final model weights",
    )

    # Accelerate-specific arguments
    parser.add_argument(
        "--resume_from_checkpoint",
        action="store_true",
        help="Resume training from latest checkpoint if available",
    )
    parser.add_argument(
        "--use_wandb", action="store_true", help="Enable WandB tracking for experiment logging"
    )
    parser.add_argument(
        "--wandb_project", type=str, default="colorist-pretraining", help="WandB project name"
    )
    parser.add_argument("--wandb_entity", type=str, default="ofu-xai", help="WandB entity name")
    parser.add_argument(
        "--wandb_path",
        type=str,
        default=None,
        help="Directory for WandB logs (default: wandb/ in current directory",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps (effective batch size = batch_size * gradient_accumulation_steps * num_gpus)",
    )

    args = parser.parse_args()

    # Train the method
    train_method(
        method_name=args.method,
        dataset_source=args.dataset_source,
        dataset_reference=args.dataset_reference,
        dataset_split_source=args.dataset_split_source,
        dataset_split_reference=args.dataset_split_reference,
        data_path=args.data_path,
        checkpoint_base_path=args.checkpoint_base_path,
        output_path=args.output_path,
        seed_source=args.seed_source,
        seed_reference=args.seed_reference,
        resume_from_checkpoint=args.resume_from_checkpoint,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_path=args.wandb_path,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )


if __name__ == "__main__":
    main()
