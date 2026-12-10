# Unleashing High-Iteration LRRA via U-Net for Image Deblurring

Clean reference implementation of the two-stage non-blind deblurring pipeline (350 x 350):

- `high-LRRA.py`: Grayscale conversion, M x N Gaussian PSF blur simulation (replicate boundary conditions), and high-iteration LRRA deconvolution saving outputs at specified iteration checkpoints.
- `model.py`: SE-Attention Global-Residual U-Net (`350 x 350 x 3`).
- `Train.py`: Two-stage training script using `(1 - lambda) L2 + lambda L1` loss (`0.85 MSE + 0.15 L1`).
- `evaluate.py`: Quantitative evaluation of `PSNR`, `SSIM`, `MSE`, `Ringing Metric`, `HaloMSE`, `W_10-90`, `S_edge`, and `Delta PSD_HF`.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Blurred & LRRA Intermediate Images
```bash
python high-LRRA.py --input path/to/gt_images --output path/to/output --sigma 2 --alpha 0.5 --beta 0.3 --height 350 --width 350 --iters 8 50 150 400 1000 1500
```

### 2. Inspect SE-Residual U-Net Architecture
```bash
python model.py
```

### 3. Train SE-Residual U-Net
```bash
python Train.py --input_dir path/to/output/LRRA/n=1500 --gt_dir path/to/output/GT_Images --weights_dir ./weights --ckpt_dir ./checkpoints --tag n1500
```

### 4. Evaluate Quantitative & Mechanistic Metrics
```bash
python evaluate.py --pred_dir path/to/restored_images --gt_dir path/to/output/GT_Images
```
