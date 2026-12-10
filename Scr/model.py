"""
SE-Attention Global-Residual U-Net for 350 x 350 Image Deblurring.
"""

import tensorflow as tf


def SE_Block(x: tf.Tensor, ratio: int = 8) -> tf.Tensor:
    """Squeeze-and-Excitation channel attention block."""
    channels = x.shape[-1]
    se = tf.keras.layers.GlobalAveragePooling2D()(x)
    se = tf.keras.layers.Reshape((1, 1, channels))(se)
    se = tf.keras.layers.Dense(
        channels // ratio,
        activation="relu",
        kernel_initializer="he_normal",
    )(se)
    se = tf.keras.layers.Dense(
        channels,
        activation="sigmoid",
        kernel_initializer="he_normal",
    )(se)
    return tf.keras.layers.Multiply()([x, se])


def build_se_unet(input_shape: tuple = (350, 350, 3)) -> tf.keras.Model:
    """
    Build the SE-Attention Global-Residual U-Net.

    Features:
    - 4 encoder stages (32 -> 64 -> 128 -> 256) + bottleneck (512) with SE attention
    - Bilinear UpSampling2D + 3x3 Conv2D in decoder to suppress checkerboard artifacts
    - Single Cropping2D((0, 1), (0, 1)) at decoder stage 2 to align 176x176 -> 175x175
    - Linear 1x1 Conv2D predicting global residual added to input
    """
    out_channels = input_shape[-1]
    inputs = tf.keras.layers.Input(shape=input_shape, name="input_layer")

    # ==================== ENCODER ====================
    # Stage 1 (350x350 -> 175x175)
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(inputs)
    x = tf.keras.layers.Dropout(0.1)(x)
    enc1 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    enc1 = SE_Block(enc1, ratio=8)
    pool1 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), padding="same")(enc1)

    # Stage 2 (175x175 -> 88x88)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(pool1)
    x = tf.keras.layers.Dropout(0.1)(x)
    enc2 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    enc2 = SE_Block(enc2, ratio=8)
    pool2 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), padding="same")(enc2)

    # Stage 3 (88x88 -> 44x44)
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(pool2)
    x = tf.keras.layers.Dropout(0.2)(x)
    enc3 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    enc3 = SE_Block(enc3, ratio=8)
    pool3 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), padding="same")(enc3)

    # Stage 4 (44x44 -> 22x22)
    x = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(pool3)
    x = tf.keras.layers.Dropout(0.2)(x)
    enc4 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    enc4 = SE_Block(enc4, ratio=8)
    pool4 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), padding="same")(enc4)

    # ==================== BOTTLENECK (22x22) ====================
    x = tf.keras.layers.Conv2D(512, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(pool4)
    x = tf.keras.layers.Dropout(0.3)(x)
    bn = tf.keras.layers.Conv2D(512, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    bn = SE_Block(bn, ratio=8)

    # ==================== DECODER ====================
    # Stage 4 (22x22 -> 44x44)
    x = tf.keras.layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(bn)
    x = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.concatenate([x, enc4])
    x = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    dec4 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)

    # Stage 3 (44x44 -> 88x88)
    x = tf.keras.layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(dec4)
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.concatenate([x, enc3])
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    dec3 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)

    # Stage 2 (88x88 -> 176x176 -> crop to 175x175)
    x = tf.keras.layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(dec3)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.Cropping2D(cropping=((0, 1), (0, 1)))(x)
    x = tf.keras.layers.concatenate([x, enc2])
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    dec2 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)

    # Stage 1 (175x175 -> 350x350)
    x = tf.keras.layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(dec2)
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.concatenate([x, enc1])
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    dec1 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)

    # ==================== GLOBAL RESIDUAL LEARNING ====================
    residual = tf.keras.layers.Conv2D(out_channels, (1, 1), activation="linear", padding="same")(dec1)
    outputs = tf.keras.layers.Add()([inputs, residual])

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="SE_Residual_UNet")


def UNet2(input_shape: tuple = (350, 350, 3)) -> tf.keras.Model:
    """Alias for build_se_unet."""
    return build_se_unet(input_shape=input_shape)


if __name__ == "__main__":
    model = build_se_unet()
    print(f"Total layers: {len(model.layers)}")
    model.summary()
