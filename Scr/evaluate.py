"""
Quantitative Evaluation Script for Image Deblurring (350 x 350 Grayscale).

Metrics computed against Ground Truth (GT):
- PSNR (dB)
- SSIM
- MSE (normalized [0, 1])
- Ringing Metric (Canny edge dilation)
- HaloMSE (peri-edge ringing energy on smooth background halo mask M_halo)
- W_10-90 (10%-90% edge transition width in pixels) & S_edge (normalized edge slope)
- Delta PSD_HF (high-frequency radial power spectral error in [0.20, 0.50] cycles/pixel)
"""

import argparse
import os
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, map_coordinates, sobel
from skimage.feature import canny
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_gray_350(path: str, size: tuple = (350, 350)) -> np.ndarray:
    """Load grayscale image resized to 350x350 in float64 [0, 1]."""
    img = Image.open(path).convert("L")
    if img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return np.asarray(img, dtype=np.float64) / 255.0


def find_matching_file(folder: str, stem: str):
    for ext in IMG_EXTS:
        candidate = os.path.join(folder, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def compute_ringing_metric(gt: np.ndarray, restored: np.ndarray, r: int = 8, gt_dilate: int = 2, sigma: float = 1.5) -> float:
    """Canny-based ringing metric counting spurious edges inside the dilated GT edge region."""
    e_gt = canny(gt, sigma=sigma)
    e_gt_dilate = binary_dilation(e_gt, iterations=gt_dilate)
    e_ring_region = binary_dilation(e_gt, iterations=r // 2)
    e_res = canny(restored, sigma=sigma)
    e_false = np.logical_and.reduce([e_ring_region, e_res, ~e_gt_dilate])
    sum_gt = float(np.sum(e_gt))
    return float(np.sum(e_false)) / sum_gt if sum_gt > 0 else 0.0


def sobel_gradient(img: np.ndarray) -> tuple:
    """Return (gx, gy, mag) normalized Sobel gradients."""
    gx = sobel(img, axis=1, mode="reflect") / 8.0
    gy = sobel(img, axis=0, mode="reflect") / 8.0
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def compute_halo_mse(gt: np.ndarray, restored: np.ndarray) -> float:
    """
    Peri-edge ringing energy HaloMSE over M_halo:
    - Top 12% Sobel edges of GT dilated to 2-5 px band around M_edge
    - Restricted to smooth GT background regions (|grad GT| < 65th percentile).
    """
    _, _, grad_mag = sobel_gradient(gt)
    edge_thresh = np.percentile(grad_mag, 88)
    bg_thresh = np.percentile(grad_mag, 65)

    m_edge = grad_mag >= edge_thresh
    dil_outer = binary_dilation(m_edge, iterations=5)
    dil_inner = binary_dilation(m_edge, iterations=1)
    m_halo = np.logical_and.reduce([dil_outer, ~dil_inner, grad_mag < bg_thresh])

    if np.sum(m_halo) == 0:
        return 0.0
    return float(np.mean((restored[m_halo] - gt[m_halo]) ** 2))


def compute_edge_sharpness(
    gt: np.ndarray,
    restored: np.ndarray,
    max_anchors: int = 30,
    min_spacing: int = 13,
) -> tuple:
    """
    Mask-independent 1D edge sharpness (W_10-90 and S_edge) following ISO 12233 ESF.
    Returns (mean_W_10_90, mean_S_edge).
    """
    gx, gy, grad_mag = sobel_gradient(gt)
    h, w = gt.shape
    margin = 12
    anchor_thresh = np.percentile(grad_mag, 94)

    ys, xs = np.where(grad_mag >= anchor_thresh)
    valid = (ys >= margin) & (ys < h - margin) & (xs >= margin) & (xs < w - margin)
    ys, xs = ys[valid], xs[valid]
    if len(ys) == 0:
        return np.nan, np.nan

    order = np.argsort(grad_mag[ys, xs])[::-1]
    selected = []
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        if all((y - sy) ** 2 + (x - sx) ** 2 >= min_spacing ** 2 for sy, sx in selected):
            selected.append((y, x))
        if len(selected) >= max_anchors:
            break

    t_vals = np.linspace(-10.0, 10.0, 81)  # 0.25 px step
    dt = t_vals[1] - t_vals[0]
    w10_90_list, s_edge_list = [], []

    for y, x in selected:
        g = grad_mag[y, x]
        if g < 1e-8:
            continue
        nx, ny = gx[y, x] / g, gy[y, x] / g
        sample_x = x + t_vals * nx
        sample_y = y + t_vals * ny

        prof_gt = map_coordinates(gt, [sample_y, sample_x], order=1, mode="nearest")
        prof_res = map_coordinates(restored, [sample_y, sample_x], order=1, mode="nearest")

        # Keep clean monotonic step edges with stable endpoints
        low_gt, high_gt = np.mean(prof_gt[:5]), np.mean(prof_gt[-5:])
        if abs(high_gt - low_gt) < 0.15:
            continue
        if high_gt < low_gt:
            prof_gt = prof_gt[::-1]
            prof_res = prof_res[::-1]
            low_gt, high_gt = high_gt, low_gt

        # Normalize using GT plateaus
        norm_res = (prof_res - low_gt) / (high_gt - low_gt)
        idx_10 = np.where(norm_res >= 0.10)[0]
        idx_90 = np.where(norm_res >= 0.90)[0]
        if len(idx_10) > 0 and len(idx_90) > 0:
            t10 = t_vals[idx_10[0]]
            t90 = t_vals[idx_90[0]]
            if t90 > t10:
                w10_90_list.append(float(t90 - t10))

        # Edge slope ratio S_edge within |t| <= 2.5 px
        center_mask = np.abs(t_vals) <= 2.5
        d_gt = np.max(np.abs(np.gradient(prof_gt, dt)[center_mask]))
        d_res = np.max(np.abs(np.gradient(prof_res, dt)[center_mask]))
        if d_gt > 1e-8:
            s_edge_list.append(float(d_res / d_gt))

    w_mean = float(np.mean(w10_90_list)) if w10_90_list else np.nan
    s_mean = float(np.mean(s_edge_list)) if s_edge_list else np.nan
    return w_mean, s_mean


def compute_delta_psd_hf(gt: np.ndarray, restored: np.ndarray, f_min: float = 0.20, f_max: float = 0.50, eps: float = 1e-12) -> float:
    """High-frequency radial power spectral error Delta PSD_HF over [0.20, 0.50] cycles/pixel."""
    h, w = gt.shape
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    win = wy * wx

    fft_gt = np.fft.fftshift(np.fft.fft2((gt - np.mean(gt)) * win))
    fft_res = np.fft.fftshift(np.fft.fft2((restored - np.mean(restored)) * win))
    psd_gt = np.abs(fft_gt) ** 2 / (h * w)
    psd_res = np.abs(fft_res) ** 2 / (h * w)

    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    freq_r = np.hypot(fx, fy)

    hf_mask = (freq_r >= f_min) & (freq_r <= f_max)
    if np.sum(hf_mask) == 0:
        return 0.0
    log_err = np.abs(np.log10((psd_res[hf_mask] + eps) / (psd_gt[hf_mask] + eps)))
    return float(np.mean(log_err))


def evaluate_folder(pred_dir: str, gt_dir: str) -> dict:
    """Evaluate all matched images in pred_dir against gt_dir."""
    gt_files = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith(IMG_EXTS)])
    metrics = {k: [] for k in ("psnr", "ssim", "mse", "ringing", "halo_mse", "w10_90", "s_edge", "delta_psd_hf")}

    for fname in gt_files:
        stem = os.path.splitext(fname)[0]
        pred_path = find_matching_file(pred_dir, stem)
        if pred_path is None:
            continue

        gt = load_gray_350(os.path.join(gt_dir, fname))
        pr = load_gray_350(pred_path)

        metrics["psnr"].append(psnr_metric(gt, pr, data_range=1.0))
        metrics["ssim"].append(ssim_metric(gt, pr, data_range=1.0))
        metrics["mse"].append(float(np.mean((gt - pr) ** 2)))
        metrics["ringing"].append(compute_ringing_metric(gt, pr))
        metrics["halo_mse"].append(compute_halo_mse(gt, pr))

        w_val, s_val = compute_edge_sharpness(gt, pr)
        if not np.isnan(w_val):
            metrics["w10_90"].append(w_val)
        if not np.isnan(s_val):
            metrics["s_edge"].append(s_val)

        metrics["delta_psd_hf"].append(compute_delta_psd_hf(gt, pr))

    count = len(metrics["psnr"])
    if count == 0:
        raise RuntimeError(f"No matched images found between {pred_dir} and {gt_dir}")

    summary = {"count": count}
    for k, vals in metrics.items():
        arr = np.asarray(vals, dtype=np.float64)
        summary[k] = float(np.mean(arr)) if len(arr) > 0 else np.nan
        summary[f"{k}_std"] = float(np.std(arr)) if len(arr) > 0 else np.nan
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate Deblurring Metrics (PSNR, SSIM, Ringing, HaloMSE, W10-90, S_edge, DeltaPSD_HF)")
    parser.add_argument("--pred_dir", type=str, required=True, help="Folder containing restored/predicted images")
    parser.add_argument("--gt_dir", type=str, required=True, help="Folder containing Ground Truth images")
    args = parser.parse_args()

    res = evaluate_folder(args.pred_dir, args.gt_dir)
    print("\n" + "=" * 68)
    print(f"Evaluation Results ({res['count']} images, 350 x 350)")
    print("=" * 68)
    print(f"  PSNR (dB)        : {res['psnr']:.4f} +/- {res['psnr_std']:.4f}")
    print(f"  SSIM             : {res['ssim']:.4f} +/- {res['ssim_std']:.4f}")
    print(f"  MSE (0-1)        : {res['mse']:.6f}")
    print(f"  Ringing Metric   : {res['ringing']:.4f} +/- {res['ringing_std']:.4f}")
    print(f"  HaloMSE (x1e-3)  : {res['halo_mse'] * 1e3:.4f}")
    print(f"  W10-90 (px)      : {res['w10_90']:.4f}")
    print(f"  S_edge           : {res['s_edge']:.4f}")
    print(f"  Delta PSD_HF     : {res['delta_psd_hf']:.4f}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
