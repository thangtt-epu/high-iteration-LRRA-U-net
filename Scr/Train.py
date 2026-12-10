"""
Two-Stage Training Script for SE-Attention Global-Residual U-Net (350 x 350).

Loss: (1 - lambda) * L2 + lambda * L1  (default: 0.85 * MSE + 0.15 * L1)
Schedule:
  - Stage 1: 40 epochs, lr = 5e-4, EarlyStopping on val_loss
  - Stage 2: 10 epochs, lr = 1e-4
"""

import argparse
import gc
import os
import random
import cv2
import numpy as np
import tensorflow as tf

from model import build_se_unet


IMG_SIZE = (350, 350)
LAMBDA_L2 = 0.85
LAMBDA_L1 = 0.15


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def combined_mse_l1_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    mse_loss = tf.reduce_mean(tf.square(y_true - y_pred))
    l1_loss = tf.reduce_mean(tf.abs(y_true - y_pred))
    return LAMBDA_L2 * mse_loss + LAMBDA_L1 * l1_loss


def psnr_metric(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.image.psnr(y_true, y_pred, max_val=1.0)


def ssim_metric(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.image.ssim(y_true, y_pred, max_val=1.0)


def read_image(img_path: str) -> np.ndarray:
    """Read image, resize to 350x350, convert to RGB float32 normalized in [0, 1]."""
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def build_file_lists(input_folder: str, gt_folder: str, seed: int = 42) -> tuple:
    """Split matched image filenames into 80% train and 20% validation."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    files = sorted([f for f in os.listdir(gt_folder) if f.lower().endswith(exts)])
    files = [f for f in files if os.path.exists(os.path.join(input_folder, f))]
    if not files:
        raise RuntimeError(f"No matched image pairs found between {input_folder} and {gt_folder}")

    rng = np.random.RandomState(seed)
    rng.shuffle(files)
    split_idx = int(0.8 * len(files))
    return files[:split_idx], files[split_idx:]


def image_generator(input_folder: str, gt_folder: str, file_list: list, batch_size: int):
    """Infinite batch generator yielding (LQ_batch, GT_batch) of shape (B, 350, 350, 3)."""
    while True:
        for start in range(0, len(file_list), batch_size):
            batch_files = file_list[start:start + batch_size]
            x_batch, y_batch = [], []
            for fname in batch_files:
                img_x = read_image(os.path.join(input_folder, fname))
                img_y = read_image(os.path.join(gt_folder, fname))
                x_batch.append(img_x)
                y_batch.append(img_y)
            yield np.asarray(x_batch, dtype=np.float32), np.asarray(y_batch, dtype=np.float32)


def train(
    input_dir: str,
    gt_dir: str,
    weights_dir: str,
    ckpt_dir: str,
    tag: str = "n1500",
    batch_size: int = 16,
    epochs_stage1: int = 40,
    epochs_stage2: int = 10,
    lr_stage1: float = 5e-4,
    lr_stage2: float = 1e-4,
    patience: int = 10,
    seed: int = 42,
) -> str:
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    set_seed(seed)

    train_list, val_list = build_file_lists(input_dir, gt_dir, seed=seed)
    print(f"[{tag}] Train: {len(train_list)} | Val: {len(val_list)}")

    train_gen = image_generator(input_dir, gt_dir, train_list, batch_size)
    val_gen = image_generator(input_dir, gt_dir, val_list, batch_size)
    steps_train = int(np.ceil(len(train_list) / batch_size))
    steps_val = int(np.ceil(len(val_list) / batch_size))

    model = build_se_unet(input_shape=(350, 350, 3))

    ckpt1_path = os.path.join(ckpt_dir, f"{tag}_stage1_best.h5")
    ckpt2_path = os.path.join(ckpt_dir, f"{tag}_stage2_best.h5")
    csv1_path = os.path.join(ckpt_dir, f"{tag}_stage1_log.csv")
    csv2_path = os.path.join(ckpt_dir, f"{tag}_stage2_log.csv")
    final_weights_path = os.path.join(weights_dir, f"{tag}_final.weights.h5")

    # ==================== STAGE 1 ====================
    print(f"\n--- Stage 1: {epochs_stage1} epochs, LR={lr_stage1} ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_stage1, beta_1=0.9, beta_2=0.999),
        loss=combined_mse_l1_loss,
        metrics=[psnr_metric, ssim_metric],
    )
    callbacks_1 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=ckpt1_path, monitor="val_loss", mode="min",
            save_best_only=True, save_weights_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(csv1_path),
    ]
    model.fit(
        train_gen,
        steps_per_epoch=steps_train,
        epochs=epochs_stage1,
        validation_data=val_gen,
        validation_steps=steps_val,
        callbacks=callbacks_1,
    )
    if os.path.exists(ckpt1_path):
        model.load_weights(ckpt1_path)

    # ==================== STAGE 2 ====================
    print(f"\n--- Stage 2: {epochs_stage2} epochs, LR={lr_stage2} ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_stage2, beta_1=0.9, beta_2=0.999),
        loss=combined_mse_l1_loss,
        metrics=[psnr_metric, ssim_metric],
    )
    callbacks_2 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=ckpt2_path, monitor="val_loss", mode="min",
            save_best_only=True, save_weights_only=True, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(csv2_path),
    ]
    model.fit(
        train_gen,
        steps_per_epoch=steps_train,
        epochs=epochs_stage2,
        validation_data=val_gen,
        validation_steps=steps_val,
        callbacks=callbacks_2,
    )
    if os.path.exists(ckpt2_path):
        model.load_weights(ckpt2_path)

    model.save_weights(final_weights_path)
    print(f"\nSaved final weights -> {final_weights_path}")

    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return final_weights_path


def main():
    parser = argparse.ArgumentParser(description="Train SE-Residual U-Net (350x350)")
    parser.add_argument("--input_dir", type=str, required=True, help="Folder of LQ inputs (e.g., LRRA n=1500)")
    parser.add_argument("--gt_dir", type=str, required=True, help="Folder of Ground Truth images")
    parser.add_argument("--weights_dir", type=str, default="./weights", help="Directory to save final weights")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints", help="Directory for checkpoints and CSV logs")
    parser.add_argument("--tag", type=str, default="n1500", help="Model tag name")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--epochs_stage1", type=int, default=40)
    parser.add_argument("--epochs_stage2", type=int, default=10)
    parser.add_argument("--lr_stage1", type=float, default=5e-4)
    parser.add_argument("--lr_stage2", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        input_dir=args.input_dir,
        gt_dir=args.gt_dir,
        weights_dir=args.weights_dir,
        ckpt_dir=args.ckpt_dir,
        tag=args.tag,
        batch_size=args.batch_size,
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        lr_stage1=args.lr_stage1,
        lr_stage2=args.lr_stage2,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
