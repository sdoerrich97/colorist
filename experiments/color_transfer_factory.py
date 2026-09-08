"""
xAILab Bamberg
University of Bamberg

@description:
Factory for creating color space transfer method instances.

Thin wrapper over the package-level registry in ``colorist._factory`` so the
experiment layer and the library cannot disagree about which color spaces
exist. Kept as a separate name because the experiment scripts import it.
"""

from typing import Callable, List

from colorist import create_color_transfer, list_color_spaces


def create_color_transfer_method(color_space: str) -> Callable:
    """Create a color space transfer function.

    Args:
        color_space: Color space name, case-insensitive. See
            ``available_color_spaces()`` for the supported set.

    Returns:
        Transfer function for the specified color space.

    Raises:
        ValueError: If the color space is not supported.
    """
    return create_color_transfer(color_space)


def available_color_spaces() -> List[str]:
    """Return the supported color space names, sorted."""
    return list_color_spaces()
