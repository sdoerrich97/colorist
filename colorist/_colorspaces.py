"""
xAILab Bamberg
University of Bamberg

@description:
Color-space conversions that scikit-image does not provide.

HSD (Hue-Saturation-Density) and HSI (Hue-Saturation-Intensity) are used in
the color-space comparison but have no scikit-image equivalent, so they are
implemented here. All other spaces in the study come from skimage.color.
"""

import numpy as np


def rgb2hsd(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB to HSD (Hue-Saturation-Density) color space.

    Based on van der Laak et al. formulation for histopathology:
    The HSD space uses optical density:
    D = -log10((R + G + B) / 3 + eps)

    Similar to HSI but with density instead of intensity:
    - Density represents optical density (absorption)
    - Higher density means darker colors (more absorption)

    Args:
        rgb: RGB image array in [0, 1] range, shape [H, W, 3]

    Returns:
        HSD image array, shape [H, W, 3]
        - H in [0, 1] (normalized from [0, 2π])
        - S in [0, 1]
        - D in [0, ~2.5] (typical optical density range)
    """
    # Ensure RGB is in [0, 1]
    rgb = rgb.astype(np.float64)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    eps = 1e-10

    # Calculate optical density
    # D = -log10(I) where I is normalized intensity
    intensity_norm = (r + g + b) / 3.0
    density = -np.log10(intensity_norm + eps)
    density = np.clip(density, 0, 3)  # Typical OD range is 0-3

    # Minimum of RGB channels
    min_rgb = np.minimum(np.minimum(r, g), b)

    # Saturation (same as HSI)
    saturation = 1.0 - (3.0 * min_rgb / (r + g + b + eps))
    saturation = np.clip(saturation, 0, 1)

    # Hue calculation (same as HSI)
    numerator = 0.5 * ((r - g) + (r - b))
    denominator = np.sqrt((r - g) ** 2 + (r - b) * (g - b) + eps)

    theta = np.arccos(np.clip(numerator / denominator, -1, 1))

    # Hue depends on whether B > G
    hue = np.where(b <= g, theta, 2 * np.pi - theta)

    # Normalize hue to [0, 1]
    hue = hue / (2 * np.pi)

    # Stack channels
    hsd = np.stack([hue, saturation, density], axis=2)

    return hsd


def hsd2rgb(hsd: np.ndarray) -> np.ndarray:
    """
    Convert HSD to RGB color space.

    Args:
        hsd: HSD image array, shape [H, W, 3]
             - H in [0, 1] (representing [0, 2π])
             - S in [0, 1]
             - D in [0, ~3] (optical density)

    Returns:
        RGB image array in [0, 1] range, shape [H, W, 3]
    """
    h = hsd[:, :, 0] * 2 * np.pi  # Convert back to radians [0, 2π]
    s = hsd[:, :, 1]
    d = hsd[:, :, 2]

    # Convert density back to intensity
    # D = -log10(I) => I = 10^(-D)
    i = np.power(10, -d)
    i = np.clip(i, 0, 1)

    # Initialize RGB arrays
    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)

    # RG sector (0 <= H < 2π/3)
    mask_rg = (h >= 0) & (h < 2 * np.pi / 3)
    b[mask_rg] = i[mask_rg] * (1 - s[mask_rg])
    r[mask_rg] = i[mask_rg] * (1 + s[mask_rg] * np.cos(h[mask_rg]) / np.cos(np.pi / 3 - h[mask_rg]))
    g[mask_rg] = 3 * i[mask_rg] - (r[mask_rg] + b[mask_rg])

    # GB sector (2π/3 <= H < 4π/3)
    mask_gb = (h >= 2 * np.pi / 3) & (h < 4 * np.pi / 3)
    h_gb = h[mask_gb] - 2 * np.pi / 3
    r[mask_gb] = i[mask_gb] * (1 - s[mask_gb])
    g[mask_gb] = i[mask_gb] * (1 + s[mask_gb] * np.cos(h_gb) / np.cos(np.pi / 3 - h_gb))
    b[mask_gb] = 3 * i[mask_gb] - (r[mask_gb] + g[mask_gb])

    # BR sector (4π/3 <= H < 2π)
    mask_br = (h >= 4 * np.pi / 3) & (h <= 2 * np.pi)
    h_br = h[mask_br] - 4 * np.pi / 3
    g[mask_br] = i[mask_br] * (1 - s[mask_br])
    b[mask_br] = i[mask_br] * (1 + s[mask_br] * np.cos(h_br) / np.cos(np.pi / 3 - h_br))
    r[mask_br] = 3 * i[mask_br] - (g[mask_br] + b[mask_br])

    # Stack and clip to [0, 1]
    rgb = np.stack([r, g, b], axis=2)
    rgb = np.clip(rgb, 0, 1)

    return rgb


def rgb2hsi(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB to HSI color space.

    Based on van der Laak et al. formulation:
    I = (R + G + B) / 3
    S = 1 - 3 * min(R, G, B) / (R + G + B + eps)
    H = arccos((0.5 * ((R - G) + (R - B))) / sqrt((R - G)^2 + (R - B) * (G - B) + eps))

    Args:
        rgb: RGB image array in [0, 1] range, shape [H, W, 3]

    Returns:
        HSI image array, shape [H, W, 3]
        - H in [0, 1] (normalized from [0, 2π])
        - S in [0, 1]
        - I in [0, 1]
    """
    # Ensure RGB is in [0, 1]
    rgb = rgb.astype(np.float64)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    eps = 1e-10

    # Intensity: average of RGB channels
    intensity = (r + g + b) / 3.0

    # Minimum of RGB channels
    min_rgb = np.minimum(np.minimum(r, g), b)

    # Saturation
    saturation = 1.0 - (3.0 * min_rgb / (r + g + b + eps))
    saturation = np.clip(saturation, 0, 1)

    # Hue calculation
    numerator = 0.5 * ((r - g) + (r - b))
    denominator = np.sqrt((r - g) ** 2 + (r - b) * (g - b) + eps)

    theta = np.arccos(np.clip(numerator / denominator, -1, 1))

    # Hue depends on whether B > G
    hue = np.where(b <= g, theta, 2 * np.pi - theta)

    # Normalize hue to [0, 1]
    hue = hue / (2 * np.pi)

    # Stack channels
    hsi = np.stack([hue, saturation, intensity], axis=2)

    return hsi


def hsi2rgb(hsi: np.ndarray) -> np.ndarray:
    """
    Convert HSI to RGB color space.

    Args:
        hsi: HSI image array, shape [H, W, 3]
             - H in [0, 1] (representing [0, 2π])
             - S in [0, 1]
             - I in [0, 1]

    Returns:
        RGB image array in [0, 1] range, shape [H, W, 3]
    """
    h = hsi[:, :, 0] * 2 * np.pi  # Convert back to radians [0, 2π]
    s = hsi[:, :, 1]
    i = hsi[:, :, 2]

    # Initialize RGB arrays
    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)

    # RG sector (0 <= H < 2π/3)
    mask_rg = (h >= 0) & (h < 2 * np.pi / 3)
    b[mask_rg] = i[mask_rg] * (1 - s[mask_rg])
    r[mask_rg] = i[mask_rg] * (1 + s[mask_rg] * np.cos(h[mask_rg]) / np.cos(np.pi / 3 - h[mask_rg]))
    g[mask_rg] = 3 * i[mask_rg] - (r[mask_rg] + b[mask_rg])

    # GB sector (2π/3 <= H < 4π/3)
    mask_gb = (h >= 2 * np.pi / 3) & (h < 4 * np.pi / 3)
    h_gb = h[mask_gb] - 2 * np.pi / 3
    r[mask_gb] = i[mask_gb] * (1 - s[mask_gb])
    g[mask_gb] = i[mask_gb] * (1 + s[mask_gb] * np.cos(h_gb) / np.cos(np.pi / 3 - h_gb))
    b[mask_gb] = 3 * i[mask_gb] - (r[mask_gb] + g[mask_gb])

    # BR sector (4π/3 <= H < 2π)
    mask_br = (h >= 4 * np.pi / 3) & (h <= 2 * np.pi)
    h_br = h[mask_br] - 4 * np.pi / 3
    g[mask_br] = i[mask_br] * (1 - s[mask_br])
    b[mask_br] = i[mask_br] * (1 + s[mask_br] * np.cos(h_br) / np.cos(np.pi / 3 - h_br))
    r[mask_br] = 3 * i[mask_br] - (g[mask_br] + b[mask_br])

    # Stack and clip to [0, 1]
    rgb = np.stack([r, g, b], axis=2)
    rgb = np.clip(rgb, 0, 1)

    return rgb
