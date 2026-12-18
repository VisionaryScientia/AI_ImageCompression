import tensorflow as tf


class LatentQuantizerInt8(tf.keras.layers.Layer):
    """
    Quantizes float32 latent vectors into an int8 grid [-127, 127] during forward pass
    and uses a Straight-Through Estimator (STE) to pass gradients unaltered during backprop.
    Contains no trainable weights.
    """
    def __init__(self, bound=1.0, **kwargs):
        super().__init__(**kwargs)
        self.bound = float(bound)
        self.scale = 127.0 / self.bound

    def call(self, inputs, training=None):
        # Clamp values to [-bound, bound] (already guaranteed if preceded by UnitNormalization(bound=1.0))
        clipped = tf.clip_by_value(inputs, -self.bound, self.bound)
        
        # Quantize to integer grid and dequantize back to float32
        quantized_int = tf.round(clipped * self.scale)
        dequantized = quantized_int / self.scale
        
        # Straight-Through Estimator: forward pass uses quantized values, backward pass uses identity gradients
        return clipped + tf.stop_gradient(dequantized - clipped)

    def to_int8(self, inputs):
        """Compresses float32 latent tensor into actual tf.int8 tensor for storage/transmission."""
        clipped = tf.clip_by_value(inputs, -self.bound, self.bound)
        return tf.cast(tf.round(clipped * self.scale), tf.int8)

    def from_int8(self, int8_inputs):
        """Dequantizes tf.int8 tensor back to float32 for decoding."""
        return tf.cast(int8_inputs, tf.float32) / self.scale
