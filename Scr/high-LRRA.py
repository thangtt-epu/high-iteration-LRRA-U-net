"""
High-Iteration LRRA (Lucy-Richardson-Rosen Algorithm) for M x N Grayscale Images.

Pipeline:
1. Load input image(s), convert to grayscale, and resize to M x N (default: 350 x 350).
2. Generate a centered M x N Gaussian PSF and convolve with replicate boundary padding.
3. Run LRRA deconvolution for N_max iterations and save restorations at specified checkpoints.
"""

import argparse
import glob
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gaussian_psf(height: int, width: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Create a centered M x N Gaussian Point Spread Function (PSF)."""
    ay = torch.arange(height, dtype=torch.float32, device=device) - (height - 1) / 2.0
    ax = torch.arange(width, dtype=torch.float32, device=device) - (width - 1) / 2.0
    yy, xx = torch.meshgrid(ay, ax, indexing="ij")
    h = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return h / h.sum()


def load_grayscale(path: str, height: int = 350, width: int = 350) -> np.ndarray:
    """Load an image, convert to grayscale, resize to (height, width), and scale to [0, 255]."""
    img = Image.open(path).convert("L")
    if height is not None and width is not None:
        img = img.resize((width, height), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    max_val = arr.max()
    if max_val > 0:
        arr = arr / max_val * 255.0
    return arr


def save_uint8(tensor_2d: torch.Tensor, path: str) -> None:
    """Save a 2D tensor as an 8-bit grayscale image."""
    arr = tensor_2d.detach().cpu().numpy()
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=95)


def blur_with_psf(img_batch: torch.Tensor, psf: torch.Tensor) -> torch.Tensor:
    """Convolve (B, M, N) image batch with (M, N) PSF using replicate boundary padding."""
    kh, kw = psf.shape
    pad_top, pad_bottom = kh // 2, kh - 1 - kh // 2
    pad_left, pad_right = kw // 2, kw - 1 - kw // 2
    padded = F.pad(img_batch.unsqueeze(1), (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    kernel = psf.unsqueeze(0).unsqueeze(0)
    return F.conv2d(padded, kernel).squeeze(1)


def run_lrra_batch(
    paths: list,
    out_dir: str,
    alpha: float,
    beta: float,
    sigma: float,
    iters: list,
    height: int = 350,
    width: int = 350,
    eps: float = 1e-8,
    device: torch.device = torch.device("cpu"),
) -> None:
    """Simulate Gaussian blur and run LRRA deconvolution on a batch of images."""
    gt_dir = os.path.join(out_dir, "GT_Images")
    blur_dir = os.path.join(out_dir, "Blur_Images")
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(blur_dir, exist_ok=True)

    iter_dirs = {n: os.path.join(out_dir, "LRRA", f"n={n}") for n in iters}
    for d in iter_dirs.values():
        os.makedirs(d, exist_ok=True)

    names = [os.path.basename(p) for p in paths]
    arrays = [load_grayscale(p, height=height, width=width) for p in paths]
    gt_batch = torch.from_numpy(np.stack(arrays)).to(device)  # (B, M, N)

    m_h, n_w = gt_batch.shape[-2], gt_batch.shape[-1]
    psf = gaussian_psf(m_h, n_w, sigma, device=device)

    # Normalized OTF
    otf = torch.fft.fft2(psf)
    otf = otf / otf.abs().max()
    otf_shifted = torch.fft.fftshift(otf, dim=(-2, -1)).unsqueeze(0)
    otf_conj_term = torch.conj((otf.abs() ** alpha) * torch.exp(-1j * torch.angle(otf))).unsqueeze(0)

    # Save Ground Truth
    for k, name in enumerate(names):
        save_uint8(gt_batch[k], os.path.join(gt_dir, name))

    # Simulate forward blur
    observed = blur_with_psf(gt_batch, psf)
    for k, name in enumerate(names):
        save_uint8(observed[k], os.path.join(blur_dir, name))

    # Iterative LRRA reconstruction
    estimate = observed.clone()
    iter_set = set(iters)
    max_iter = max(iter_set)

    for j in range(1, max_iter + 1):
        est_f = torch.fft.fftshift(torch.fft.fft2(estimate), dim=(-2, -1))
        forward_conv = torch.abs(
            torch.fft.ifftshift(torch.fft.ifft2(torch.fft.ifftshift(est_f * otf_shifted, dim=(-2, -1))), dim=(-2, -1))
        )

        ratio = observed / (forward_conv + eps)
        ratio_beta = ratio ** beta
        ratio_f = torch.fft.fft2(ratio_beta)

        residue = torch.abs(
            torch.fft.ifftshift(torch.fft.ifft2(torch.fft.ifftshift(otf_conj_term * ratio_f, dim=(-2, -1))), dim=(-2, -1))
        )
        estimate = residue * estimate

        if j in iter_set:
            for k, name in enumerate(names):
                save_uint8(estimate[k], os.path.join(iter_dirs[j], name))


def collect_images(input_path: str) -> list:
    """Collect image file(s) from a single image path or a directory."""
    if os.path.isfile(input_path):
        return [input_path]
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(input_path, ext)))
        files.extend(glob.glob(os.path.join(input_path, ext.upper())))
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description="High-Iteration LRRA Deconvolution for M x N Images")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder path")
    parser.add_argument("--output", type=str, required=True, help="Output root directory")
    parser.add_argument("--sigma", type=float, default=2.0, help="Gaussian PSF standard deviation")
    parser.add_argument("--alpha", type=float, default=0.5, help="LRRA OTF nonlinear exponent alpha")
    parser.add_argument("--beta", type=float, default=0.3, help="LRRA ratio nonlinear exponent beta")
    parser.add_argument("--height", type=int, default=350, help="Target image height M (default: 350)")
    parser.add_argument("--width", type=int, default=350, help="Target image width N (default: 350)")
    parser.add_argument("--iters", type=int, nargs="+", default=[8, 50, 150, 400, 1000, 1500],
                        help="Iteration checkpoints to save")
    parser.add_argument("--batch_size", type=int, default=20, help="Batch size for GPU/CPU processing")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = collect_images(args.input)
    if not files:
        raise FileNotFoundError(f"No images found at: {args.input}")

    print(f"Device: {device} | Images: {len(files)} | Size: {args.height}x{args.width}")
    print(f"Params: sigma={args.sigma}, alpha={args.alpha}, beta={args.beta}, iters={args.iters}")

    t0 = time.time()
    for start in range(0, len(files), args.batch_size):
        batch = files[start:start + args.batch_size]
        run_lrra_batch(
            paths=batch,
            out_dir=args.output,
            alpha=args.alpha,
            beta=args.beta,
            sigma=args.sigma,
            iters=args.iters,
            height=args.height,
            width=args.width,
            device=device,
        )
        print(f"Processed [{min(start + args.batch_size, len(files))}/{len(files)}]")

    print(f"Completed in {time.time() - t0:.2f}s -> {args.output}")


if __name__ == "__main__":
    main()
