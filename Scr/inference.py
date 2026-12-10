"""
Inference Script for SE-Attention Global-Residual U-Net (350 x 350).

Loads trained weights (saved by Train.py) and restores a single image or a folder
of LRRA / blurred images, saving 8-bit grayscale PNG outputs.
"""

import argparse
import gc
import glob
import os
import time
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from model import build_se_unet


IMG_SIZE = (350, 350)
IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def collect_images(input_path: str) -> list:
    """Collect image file(s) from a single image path or a directory."""
    if os.path.isfile(input_path):
        return [input_path]
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(input_path, ext)))
        files.extend(glob.glob(os.path.join(input_path, ext.upper())))
    return sorted(set(files))


def read_image(img_path: str) -> np.ndarray:
    """Read image, resize to 350x350, convert to RGB float32 normalized in [0, 1]."""
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def save_grayscale_png(pred_rgb: np.ndarray, out_path: str) -> None:
    """Convert [0, 1] predicted tensor to 8-bit grayscale PNG and save."""
    arr = np.clip(pred_rgb, 0.0, 1.0)
    if arr.ndim == 3:
        arr = np.mean(arr, axis=-1)
    arr_u8 = (arr * 255.0).round().astype(np.uint8)
    Image.fromarray(arr_u8, mode="L").save(out_path)


def run_inference(
    input_path: str,
    weights_path: str,
    output_dir: str,
    batch_size: int = 8,
) -> None:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    files = collect_images(input_path)
    if not files:
        raise FileNotFoundError(f"No images found at: {input_path}")

    os.makedirs(output_dir, exist_ok=True)

    model = build_se_unet(input_shape=(350, 350, 3))
    model.load_weights(weights_path)
    print(f"Loaded weights: {weights_path}")
    print(f"Running inference on {len(files)} image(s)...")

    t0 = time.time()
    for start in range(0, len(files), batch_size):
        batch_paths = files[start:start + batch_size]
        x_batch = np.stack([read_image(p) for p in batch_paths], axis=0)
        preds = model.predict(x_batch, batch_size=len(batch_paths), verbose=0)

        for path, pred in zip(batch_paths, preds):
            stem = os.path.splitext(os.path.basename(path))[0]
            out_path = os.path.join(output_dir, f"{stem}.png")
            save_grayscale_png(pred, out_path)

        print(f"Saved [{min(start + batch_size, len(files))}/{len(files)}]")

    print(f"Completed in {time.time() - t0:.2f}s -> {output_dir}")

    del model
    tf.keras.backend.clear_session()
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="Inference for SE-Residual U-Net (350x350)")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder (e.g., LRRA/n=1500)")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.weights.h5 or .h5)")
    parser.add_argument("--output", type=str, default="./predicted", help="Output folder for restored images")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    args = parser.parse_args()

    run_inference(
        input_path=args.input,
        weights_path=args.weights,
        output_dir=args.output,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()