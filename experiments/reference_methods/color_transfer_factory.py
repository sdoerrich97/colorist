"""
xAILab Bamberg
University of Bamberg

@description:
Factory for creating reference-based augmentation method instances.

Provides a unified interface for loading different reference-based methods
(AdaIN, AdaAttN, photorealistic methods, etc.) for use as data augmentation or direct inference.
"""

from typing import Optional
from pathlib import Path
from torch import nn

# Import training-required style transfer methods
from experiments.reference_methods.style_transfer.training_required.adain.method import AdaINMethod
from experiments.reference_methods.style_transfer.training_required.artflow.method import ArtFlowMethod
from experiments.reference_methods.style_transfer.training_required.efdm.method import EFDMMethod
from experiments.reference_methods.style_transfer.training_required.iecontrast.method import IEContrASTMethod
from experiments.reference_methods.style_transfer.training_required.mast.method import MASTMethod
from experiments.reference_methods.style_transfer.training_required.sanet.method import SANETMethod
from experiments.reference_methods.style_transfer.training_required.styleformer.method import StyleFormerMethod
from experiments.reference_methods.style_transfer.training_required.stytr2.method import StyTr2Method

# The nine methods that were integrated but are not reported in the paper
# (AdaAttN, AesPA-Net, CAST, StyleID, StyleSSP, InstantStyle, DiffStyle,
# DeepPreset, PhotoNAS) plus DiffuseIT are imported inside their own dispatch
# branch rather than here. They pull in heavy optional stacks (diffusers, CLIP,
# BLIP2) and are not part of the public release, so a module-scope import would
# make the whole factory unimportable without them.

# Import training-free photorealistic color transfer methods
from experiments.reference_methods.photorealistic_color_transfer.training_free.modflows.method import ModFlowsMethod
from experiments.reference_methods.photorealistic_color_transfer.training_free.wct2.method import WCT2Method

# Import medical color transfer methods
from experiments.reference_methods.medical_color_transfer.sgvits.method import SGVITSMethod
from experiments.reference_methods.medical_color_transfer.contrimix.method import ContriMixMethod
from experiments.reference_methods.medical_color_transfer.stylizing_vit.method import StylizingViTMethod


def create_color_transfer_method(
    method_name: str,
    pretrained_weights: Optional[str] = None,
):
    """
    Create a reference-based augmentation method instance.
    
    Args:
        method_name: Name of the method ('adain', 'adaattn', 'styleid', 'diffuseit', etc.)
        pretrained_weights: Path to pretrained checkpoint (not required for training-free methods)
        
    Returns:
        Tuple of (method instance, model for inference)
        
    Note:
        Training-free methods (styleid, diffuseit) use default configurations defined
        in their respective method.py files. To customize parameters, edit the
        _get_default_config_values() method in the specific method implementation.
    """
    method_name = method_name.lower()

    if method_name in [
        'adain', 'adaattn', 'aespanet', 'artflow', 'cast',
        'efdm', 'iecontrast', 'mast', 'sanet', 'styleformer', 'stytr2', 'photowct2', 'photonas',
        'sgvits', 'contrimix', 'stylizing_vit'
    ] and pretrained_weights is None:
        raise ValueError(f"pretrained_weights must be provided for method '{method_name}'")
    
    # Training-required methods
    if method_name == 'adain':
        method = AdaINMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'adaattn':
        from experiments.reference_methods.future.style_transfer.adaattn.method import AdaAttNMethod
        method = AdaAttNMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'aespanet':
        from experiments.reference_methods.future.style_transfer.aespanet.method import (
            AesPANetMethod,
        )
        method = AesPANetMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'artflow':
        method = ArtFlowMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'efdm':
        method = EFDMMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'iecontrast':
        method = IEContrASTMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'sanet':
        method = SANETMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'styleformer':
        method = StyleFormerMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'stytr2':
        method = StyTr2Method(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'cast':
        from experiments.reference_methods.future.style_transfer.cast.method import CASTMethod
        method = CASTMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    elif method_name == 'mast':
        method = MASTMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network
    
    # Training-free methods
    elif method_name == 'styleid':
        from experiments.reference_methods.future.diffusion.styleid.method import StyleIDMethod
        method = StyleIDMethod()

        # Combine all model components into a single module container for accelerator
        # StyleID uses: UNet (diffusion), VAE (encoder/decoder), text_encoder (for embeddings)
        network = nn.ModuleDict({
            'unet': method.unet,
            'vae': method.vae,
            'text_encoder': method.text_encoder  # Required for text embeddings
        })
    
    elif method_name == 'stylessp':
        from experiments.reference_methods.future.diffusion.stylessp.method import StyleSSPMethod
        method = StyleSSPMethod(pretrained_weights=pretrained_weights)

        # Combine all model components into a single module container for accelerator
        # StyleSSP uses: UNet, VAE, text_encoder, text_encoder_2, image_encoder, BLIP2
        network = nn.ModuleDict({
            'unet': method.unet,
            'vae': method.vae,
            'text_encoder': method.text_encoder,
            'text_encoder_2': method.text_encoder_2,
            'image_encoder': method.image_encoder,
            'blip2_model': method.blip2_model
        })
    
    elif method_name == 'diffuseit':
        from experiments.reference_methods.future.diffusion.diffuseit.method import DiffuseITMethod
        method = DiffuseITMethod(checkpoint_path=pretrained_weights)

        # Combine all model components into a single module container for accelerator
        # DiffuseIT uses: diffusion_model (UNet), multiple CLIP models, ViT Loss (DINO)
        network = nn.ModuleDict({
            'diffusion_model': method.diffusion_model if method.diffusion_model is not None else nn.Identity(),
            'vit_loss_model': method.vit_loss_model if method.vit_loss_model is not None else nn.Identity(),
            **{f'clip_{name}': model for name, model in method.clip_models_dict.items()}
        })
    
    elif method_name == 'instantstyle':
        from experiments.reference_methods.future.diffusion.instantstyle.method import (
            InstantStyleMethod,
        )
        method = InstantStyleMethod()

        # Combine all model components into a single module container for accelerator
        network = nn.ModuleDict({
            'unet': method.pipe.unet,
            'vae': method.pipe.vae,
            'text_encoder': method.pipe.text_encoder,
            'text_encoder_2': method.pipe.text_encoder_2,
            'controlnet': method.controlnet,
            'inv_unet': method.pipe_inversion.unet,
        })

    elif method_name == 'diffstyle':
        from experiments.reference_methods.future.diffusion.diffstyle.method import DiffStyleMethod
        method = DiffStyleMethod(model_path=pretrained_weights)
        network = method.model

    elif method_name == 'modflows':
        method = ModFlowsMethod(pretrained_weights=pretrained_weights)
        network = method.encoder

    elif method_name == 'wct2':
        method = WCT2Method(pretrained_weights=pretrained_weights)
        network = nn.ModuleDict({
            'encoder': method.wct2.encoder,
            'decoder': method.wct2.decoder
        })

    elif method_name == 'deeppreset':
        from experiments.reference_methods.future.photorealistic.deeppreset.method import (
            DeepPresetMethod,
        )
        method = DeepPresetMethod(pretrained_weights=pretrained_weights)
        network = method.model.G

    elif method_name == 'photonas':
        from experiments.reference_methods.future.photorealistic.photonas.method import (
            PhotoNASMethod,
        )
        method = PhotoNASMethod(pretrained_weights=pretrained_weights)
        network = nn.ModuleDict({
            'encoder': method.encoder,
            'decoder': method.decoder
        })

    elif method_name == 'sgvits':
        method = SGVITSMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network

    elif method_name == 'contrimix':
        method = ContriMixMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network

    elif method_name == 'stylizing_vit':
        method = StylizingViTMethod(pretrained_weights=pretrained_weights, for_training=False)
        network = method.network

    else:
        raise ValueError(
            f"Unknown style transfer method: {method_name}. "
            f"Available training-required methods: 'adain', 'adaattn', 'aespanet', 'artflow', 'cast', 'efdm', 'iecontrast', 'mast', 'sanet', 'styleformer', 'stytr2', 'photowct2', 'photonas'. "
            f"Available training-free methods: 'styleid', 'stylessp', 'diffuseit', 'instantstyle', 'diffstyle', 'modflows', 'wct2', 'deeppreset'. "
            f"Available medical methods: 'sgvits', 'contrimix', 'stylizing_vit'."
        )
    
    # Set the network to eval mode and disable gradients
    network.eval()
    network.requires_grad_(False)

    # Return both the method itself as well as the network
    return method, network
