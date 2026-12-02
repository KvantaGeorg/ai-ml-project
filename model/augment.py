"""Simple data augmentation for handwritten line images (training only).

Each training image gets a few small random changes, so the model sees slightly
different handwriting every epoch instead of memorising the exact pictures.
The text label does not change.
"""

import random

from PIL import Image, ImageFilter


def augment(img: Image.Image) -> Image.Image:
    """img: grayscale line image (dark ink on white paper). Returns a changed copy."""

    # 1. Slight rotation (lines are not always written perfectly straight)
    if random.random() < 0.5:
        angle = random.uniform(-1, 1)  # small: long lines would lose letters at the ends
        img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)

    # 2. Stretch or squeeze the width (some people write wider or narrower)
    if random.random() < 0.5:
        new_width = int(img.width * random.uniform(0.8, 1.2))
        img = img.resize((new_width, img.height), Image.Resampling.BILINEAR)

    # 3. Thicker or thinner pen strokes
    r = random.random()
    if r < 0.2:
        img = img.filter(ImageFilter.MinFilter(3))  # thicker ink
    elif r < 0.4:
        img = img.filter(ImageFilter.MaxFilter(3))  # thinner ink

    # 4. A little blur (like a slightly out-of-focus scan)
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

    return img
