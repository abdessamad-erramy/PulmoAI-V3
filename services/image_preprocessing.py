"""
Image Preprocessing for X-Ray Medical Images
Preserves important lung regions and handles aspect ratios correctly
"""

import numpy as np
import cv2
from PIL import Image


def preprocess_image_xray(img_path, target_size=(224, 224), preserve_aspect=True, normalize=True):
    """
    Preprocess X-ray image while preserving important lung regions

    Args:
        img_path: Path to image file
        target_size: Target size (height, width)
        preserve_aspect: If True, use padding instead of stretching
        normalize: If True, scale pixels to 0-1.
                   Set to False if the model already contains a Rescaling
                   layer (otherwise pixels get divided by 255 twice).

    Returns:
        np.array: Preprocessed image (1, H, W, 3), float32
    """

    # 1. Load image with OpenCV (better for medical images)
    img = cv2.imread(img_path)

    if img is None:
        # Fallback to PIL if OpenCV fails
        img_pil = Image.open(img_path).convert('RGB')
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # 2. Make sure we have 3 channels
    if len(img.shape) == 2:  # Grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:  # RGBA
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # 3. Enhance contrast for better lung visibility
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
    img = cv2.cvtColor(img_lab, cv2.COLOR_LAB2BGR)

    # 4. Resize with aspect ratio preservation
    if preserve_aspect:
        img = resize_with_padding(img, target_size)
    else:
        img = cv2.resize(img, (target_size[1], target_size[0]))

    # 5. Convert to RGB (OpenCV uses BGR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 6. Convert to float (optionally normalize to 0-1)
    img_array = img.astype('float32')
    if normalize:
        img_array /= 255.0

    # 7. Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def resize_with_padding(img, target_size=(224, 224), fill_color=0):
    """
    Resize image to target size while preserving aspect ratio
    Uses padding instead of stretching

    Args:
        img: Input image (OpenCV format)
        target_size: Target (height, width)
        fill_color: Color for padding (0=black)

    Returns:
        np.array: Resized image with padding
    """
    h, w = img.shape[:2]
    target_h, target_w = target_size

    # Calculate scaling factor to fit image in target box
    scale = min(target_w / w, target_h / h)

    # Resize image
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    img_resized = cv2.resize(img, (new_w, new_h))

    # Create canvas
    canvas = np.full((target_h, target_w, 3), fill_color, dtype=img.dtype)

    # Center the image on canvas
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2

    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized

    return canvas