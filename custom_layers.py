import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras import layers, losses
import keras


class ReflectConv2D(layers.Layer):
    """
    Drop-in replacement for Conv2D using Reflection Padding instead of Zero Padding.
    Eliminates border artifacts on 24x24 patches and works inside Sequential models.
    """
    def __init__(
        self,
        filters,
        kernel_size,
        activation=None,
        name=None,
        kernel_regularizer=None,
        strides=1,
        **kwargs
    ):
        super().__init__(name=name, **kwargs)
        self.filters = filters
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.pad_h = self.kernel_size[0] // 2
        self.pad_w = self.kernel_size[1] // 2

        self.conv = layers.Conv2D(
            filters=filters,
            kernel_size=self.kernel_size,
            activation=activation,
            padding='valid',
            strides=strides,
            kernel_regularizer=kernel_regularizer,
            name='conv'
        )

    def call(self, inputs):
        padded = tf.pad(
            inputs,
            [[0, 0], [self.pad_h, self.pad_h], [self.pad_w, self.pad_w], [0, 0]],
            mode='REFLECT'
        )
        return self.conv(padded)

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'activation': tf.keras.activations.serialize(self.conv.activation),
            'kernel_regularizer': tf.keras.regularizers.serialize(self.conv.kernel_regularizer),
        })
        return config


def compute_diffusion_mask(
    h: int, w: int, inpaint_size: int, layer_depth: int, bayesian_decay: float = 0.25
) -> np.ndarray:
    mask_np = np.ones((1, h, w, 1), dtype=np.float32)
    if inpaint_size <= 0:
        return mask_np

    if layer_depth <= 0 or not np.isfinite(bayesian_decay) or bayesian_decay <= 0.0:
        mask_np[:, -inpaint_size:, -inpaint_size:, 0] = 0.0
    else:
        # Convert grid step k = 1..inpaint_size into physical input pixels: dx = k * 2^layer_depth
        scale = float(2 ** layer_depth)
        ys = np.arange(1, inpaint_size + 1, dtype=np.float32)[:, None] * scale
        xs = np.arange(1, inpaint_size + 1, dtype=np.float32)[None, :] * scale
        dist = np.minimum(ys, xs)
        mask_np[:, -inpaint_size:, -inpaint_size:, 0] = np.exp(
            -(dist ** 2) * float(bayesian_decay) / (4.0 * float(layer_depth))
        )
    corner_2d = mask_np[0, -inpaint_size:, -inpaint_size:, 0]
    print(
        f"[DiffusionMask] depth={layer_depth}, grid=({h}x{w}), hole={inpaint_size}x{inpaint_size}, decay={bayesian_decay}:\n"
        f"{np.array2string(corner_2d, precision=3, floatmode='fixed', suppress_small=True)}"
    )
    return mask_np


class PartialReflectConv2D(layers.Layer):
    def __init__(self, filters, kernel_size=3, strides=1,
                 activation=None, inpaint_size=0, layer_depth: int = 0, bayesian_decay=np.inf, **kwargs):
        """
        :param filters:
        :param kernel_size:
        :param strides:
        :param activation:
        :param inpaint_size:
        :param bayesian_decay:  bayesian_decay = 0.3  for weak connection, to switch into Heaviside 2D step use np.inf
        :param kwargs:
        """
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.strides = strides
        self.activation = keras.activations.get(activation)
        self.inpaint_size = inpaint_size
        self.bayesian_decay = bayesian_decay
        self.layer_depth = layer_depth

    def build(self, input_shape):
        _, h, w, in_channels = input_shape
        # 1. First weight: kernel (3, 3, in_channels, filters) -> matches ReflectConv2D order!
        self.kernel = self.add_weight(
            name='kernel',
            shape=(self.kernel_size, self.kernel_size, in_channels, self.filters),
            initializer='glorot_uniform',
            trainable=True
        )
        # 2. Second weight: bias (filters,) -> matches ReflectConv2D order!
        self.bias = self.add_weight(
            name='bias',
            shape=(self.filters,),
            initializer='zeros',
            trainable=True
        )

        if self.inpaint_size > 0:
            mask_np = compute_diffusion_mask(h, w, self.inpaint_size, self.layer_depth, self.bayesian_decay)
            self.in_mask = tf.constant(mask_np, dtype=tf.float32)

            pad = self.kernel_size // 2
            m_pad = tf.pad(self.in_mask, [[0, 0], [pad, pad], [pad, pad], [0, 0]], mode='CONSTANT', constant_values=0.0)
            ones_kernel = tf.ones((self.kernel_size, self.kernel_size, 1, 1), dtype=tf.float32)
            valid_sum = tf.nn.conv2d(m_pad, ones_kernel, strides=self.strides, padding='VALID')
            window_area = float(self.kernel_size * self.kernel_size)
            self.scale_map = tf.where(valid_sum > 0.0, window_area / tf.maximum(valid_sum, 1.0), 0.0)
        else:
            self.in_mask = None
            self.scale_map = None

    def call(self, x):
        pad = self.kernel_size // 2
        if self.in_mask is not None:
            x = x * self.in_mask

        x_pad = tf.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]], mode='REFLECT')
        out = tf.nn.conv2d(x_pad, self.kernel, strides=self.strides, padding='VALID')

        if self.scale_map is not None:
            out = out * self.scale_map

        out = out + self.bias
        if self.activation is not None:
            out = self.activation(out)

        if self.scale_map is not None:
            out = out * tf.cast(self.scale_map > 0.0, tf.float32)
        return out


class LatentCornerInterpolator(layers.Layer):
    def __init__(self, target_pos=(2, 2), sigma=1.0, bayesian_decay=np.inf, layer_depth=3, **kwargs):
        super().__init__(**kwargs)
        self.target_pos = tuple(target_pos)
        self.sigma = float(sigma)
        self.bayesian_decay = float(bayesian_decay)
        self.layer_depth = int(layer_depth)

    def build(self, input_shape):
        # input_shape: (B, H, W, C), e.g., (B, 3, 3, 8)
        _, h, w, _ = input_shape

        mask = compute_diffusion_mask(
            h=h, w=w, inpaint_size=1, layer_depth=self.layer_depth, bayesian_decay=self.bayesian_decay
        )
        corner_diffusion_weight = mask[0, :, :, 0]

        tr, tc = self.target_pos
        tr = tr if tr >= 0 else h + tr
        tc = tc if tc >= 0 else w + tc

        # Build Gaussian spatial weights for all known nodes around target_pos
        weights = np.zeros((h, w), dtype=np.float32)
        for r in range(h):
            for c in range(w):
                dist_sq = float((r - tr) ** 2 + (c - tc) ** 2)
                weights[r, c] = np.exp(-dist_sq / (2.0 * (self.sigma ** 2)))

        # Normalize weights so their sum equals 1.0
        weights *= corner_diffusion_weight
        weights /= np.sum(weights)
        # Shape [1, H, W, 1] for broadcasting across batch and channels
        self.gauss_weights = tf.constant(weights[None, :, :, None], dtype=tf.float32)

        # Binary mask [1, H, W, 1]: 1.0 at target_pos, 0.0 elsewhere
        target_mask = np.zeros((1, h, w, 1), dtype=np.float32)
        target_mask[0, tr, tc, 0] = 1.0
        self.target_mask = tf.constant(target_mask, dtype=tf.float32)

    def call(self, z):
        # Weighted Gaussian sum over all known nodes -> [B, 1, 1, C]
        interp_val = tf.reduce_sum(z * self.gauss_weights, axis=[1, 2], keepdims=True)
        interp_val = tf.clip_by_value(interp_val, -1.0, 1.0)
        return z * (1.0 - self.target_mask) + interp_val * self.target_mask


def make_area_balanced_huber(shape=(24, 24), inpaint_size=8, hole_ratio=0.6, delta=3.0/255.0):
    """
    """
    if inpaint_size == 0:
        return losses.Huber(delta=delta)
    h, w = shape[:2]
    total_area = float(h * w)
    hole_area = float(inpaint_size * inpaint_size)
    ctx_area = max(total_area - hole_area, 1.0)

    weight_map = np.ones((1, h, w, 1), dtype=np.float32)
    if inpaint_size > 0 and hole_area < total_area:
        w_hole = (hole_ratio / (1.0 - hole_ratio)) * (ctx_area / hole_area)
        weight_map[:, -inpaint_size:, -inpaint_size:, :] = w_hole

    weight_map /= np.mean(weight_map)
    weight_tensor = tf.constant(weight_map, dtype=tf.float32)

    huber = tf.keras.losses.Huber(delta=delta, reduction=tf.keras.losses.Reduction.NONE)

    def balanced_huber(y_true, y_pred):
        loss_map = huber(y_true, y_pred)
        if len(loss_map.shape) == 3:
            loss_map = tf.expand_dims(loss_map, axis=-1)
        return tf.reduce_mean(loss_map * weight_tensor)

    return balanced_huber


def make_area_balanced_mse(shape, inpaint_size: int, hole_weight_ratio: float = 0.85):
    """
    Area-balanced MSE loss for inpainting.
    Assigns `hole_weight_ratio` of total gradient energy to the unknown bottom-right
    (inpaint_size x inpaint_size) corner and `(1 - hole_weight_ratio)` to the known L-context.
    """
    if inpaint_size == 0:
        return losses.MeanSquaredError()

    h, w = shape[:2]
    total_pixels = float(h * w)
    hole_pixels = float(inpaint_size * inpaint_size)
    ctx_pixels = max(total_pixels - hole_pixels, 1.0)

    # Per-pixel weights normalized so mean weight across the (H, W) patch equals 1.0
    w_hole = (hole_weight_ratio * total_pixels) / hole_pixels
    w_ctx = ((1.0 - hole_weight_ratio) * total_pixels) / ctx_pixels

    weight_map = np.full((1, h, w, 1), w_ctx, dtype=np.float32)
    weight_map[:, -inpaint_size:, -inpaint_size:, :] = w_hole
    weight_tensor = tf.constant(weight_map, dtype=tf.float32)

    def area_balanced_mse(y_true, y_pred):
        sq_err = tf.square(tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32))
        return tf.reduce_mean(sq_err * weight_tensor)

    return area_balanced_mse
