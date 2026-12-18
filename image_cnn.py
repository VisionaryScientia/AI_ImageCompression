import tensorflow as tf
from tensorflow import keras as keras
import os
import sys
import re
from image_dataset import create_dataset
from evaluate_image import evaluate_image
import numpy as np
from settings import settings
from custom_layers import ReflectConv2D, LatentCornerInterpolator, PartialReflectConv2D
from custom_layers import make_area_balanced_huber, make_area_balanced_mse
# Check if a GPU is available
gpu_devices = tf.config.list_physical_devices('GPU')

if gpu_devices:
    print(f"TensorFlow is using the following GPU(s): {gpu_devices}")
else:
    print("TensorFlow is using the CPU.")

print("Tensorflow: ", tf.version.VERSION)
print("Keras: ", keras.__version__)

from keras.callbacks import LearningRateScheduler
from keras.callbacks import TensorBoard
from keras.layers import Conv2D, MaxPooling2D, AveragePooling2D, UpSampling2D, Input
from keras.layers import Flatten, Dense, Reshape
from keras.models import Model
from keras import losses
from quantizer import LatentQuantizerInt8


def psnr(y_true, y_pred):
    return tf.minimum(tf.image.psnr(y_true, y_pred, max_val=1.0), 100.0)


def ssim(y_true, y_pred):
    # filter_size=7 optimal for the small patches 24x24 (the standard one 11 is too big)
    return tf.image.ssim(y_true, y_pred, max_val=1.0, filter_size=7)


class PureDummyModel:
    """Zero-output dummy predictor forcing 100% MED selection without modifying pipeline."""
    def __init__(self, input_shape: tuple = (24, 24, 1)):
        self.input_shape = input_shape

    def __call__(self, x, training=False):
        b = tf.shape(x)[0]
        return tf.zeros((b, *self.input_shape), dtype=tf.float32)

    def predict(self, x, verbose=0, **kwargs):
        return np.zeros((len(x), *self.input_shape), dtype=np.float32)


class SimpleAutoencoder(Model):
    """
    Definition of the Example autoencoder model as a subclass of the TensorFlow Model class
    """
    def __init__(self, latent_dimensions, data_shape):
        super(SimpleAutoencoder, self).__init__()
        self.latent_dimensions = latent_dimensions
        self.data_shape = data_shape
        self.encoded_data = None

        # Encoder architecture using a Sequential model
        self.encoder = tf.keras.Sequential([
            Flatten(),
            Dense(latent_dimensions, activation='relu'),
        ])

        # Decoder architecture using another Sequential model
        self.decoder = tf.keras.Sequential([
            Dense(tf.math.reduce_prod(data_shape), activation='sigmoid'),
            Reshape(data_shape)
        ])
        self.compile(optimizer='adam', loss=losses.MeanSquaredError())

    # Forward pass method defining the encoding and decoding steps
    def call(self, input_data):
        self.encoded_data = self.encoder(input_data)
        decoded_data = self.decoder(self.encoded_data)
        return decoded_data


class ConvAutoencoder(Model):
    """
    Definition of the Autoencoder model as a subclass of the TensorFlow Model class
    """
    def __init__(self, input_shape, loss,
                 learning_rate=0.001, epsilon=1.e-7,
                 quantize_latent=False, inpaint_size=0,
                 bayesian_decay: float=np.inf):
        super(ConvAutoencoder, self).__init__()
        self.shape = input_shape
        print("Input shape", input_shape, loss)
        if inpaint_size == 0:
            self.encoder = tf.keras.Sequential([
                Input(shape=input_shape, name='enc_input'),
                ReflectConv2D(16, 3, strides=2, activation='leaky_relu', name='enc_conv1'),
                ReflectConv2D(8, 3, strides=2, activation='leaky_relu', name='enc_conv2'),
                ReflectConv2D(8, 3, strides=2, activation='tanh', name='enc_conv3'),
            ], name='encoder')

            self.quantizer = LatentQuantizerInt8(bound=1.0, name='quantizer_int8') if quantize_latent else None

            self.decoder = tf.keras.Sequential([
                Input(shape=self.encoder.output_shape[1:], name='dec_input'),
                ReflectConv2D(8, 3, activation='leaky_relu', name='dec_conv1'),
                UpSampling2D((2, 2), interpolation='bilinear', name='dec_up1'),
                ReflectConv2D(8, 3, activation='leaky_relu', name='dec_conv2'),
                UpSampling2D((2, 2), interpolation='bilinear', name='dec_up2'),
                ReflectConv2D(16, 3, activation='leaky_relu', name='dec_conv3'),
                UpSampling2D((2, 2), interpolation='bilinear', name='dec_up3'),
                ReflectConv2D(1, 3, activation='sigmoid', name='dec_out')
            ], name='decoder')
        else:
            # Functional encoder exposing multi-scale features for zero-weight Add() skips
            enc_in = Input(shape=input_shape, name='enc_input')
            s1 = PartialReflectConv2D(16, 3, strides=2, inpaint_size=inpaint_size, layer_depth=0,
                                      activation='leaky_relu', name='enc_conv1', bayesian_decay=np.inf)(enc_in)

            #s1 = AveragePooling2D((2, 2), name='enc_pool1')(x)

            s2 = PartialReflectConv2D(8, 3, strides=2, inpaint_size=inpaint_size // 2, layer_depth=1,
                                      activation='leaky_relu', name='enc_conv2', bayesian_decay=bayesian_decay)(s1)
            #s2 = AveragePooling2D((2, 2), name='enc_pool2')(x)
            s3 = PartialReflectConv2D(8, 3, strides=2, inpaint_size=inpaint_size // 4, layer_depth=2,
                                      activation='tanh', name='enc_conv3', bayesian_decay=bayesian_decay)(s2)
            #s3 = AveragePooling2D((2, 2), name='enc_pool3')(x)
            lat = LatentCornerInterpolator(name='latent_interp', layer_depth=3, bayesian_decay=bayesian_decay)(s3)
            self.encoder = tf.keras.Model(inputs=enc_in, outputs=[lat, s2, s1], name='encoder')
            self.quantizer = None

            # Functional decoder fusing encoder skips at 6x6 (8ch) and 12x12 (16ch) with 0 extra weights
            dec_in_lat = Input(shape=lat.shape[1:], name='dec_input')
            dec_in_s2 = Input(shape=s2.shape[1:], name='dec_skip_s2')
            dec_in_s1 = Input(shape=s1.shape[1:], name='dec_skip_s1')

            x = ReflectConv2D(8, 3, activation='leaky_relu', name='dec_conv1')(dec_in_lat)
            x = UpSampling2D((2, 2), interpolation='bilinear', name='dec_up1')(x)
            x = ReflectConv2D(8, 3, activation='leaky_relu', name='dec_conv2')(x)
            x = tf.keras.layers.Add(name='skip_add_6x6')([x, dec_in_s2])
            x = UpSampling2D((2, 2), interpolation='bilinear', name='dec_up2')(x)
            x = ReflectConv2D(16, 3, activation='leaky_relu', name='dec_conv3')(x)
            x = tf.keras.layers.Add(name='skip_add_12x12')([x, dec_in_s1])
            x = UpSampling2D((2, 2), interpolation='bilinear', name='dec_up3')(x)
            dec_out = ReflectConv2D(1, 3, activation='sigmoid', name='dec_out')(x)
            self.decoder = tf.keras.Model(inputs=[dec_in_lat, dec_in_s2, dec_in_s1], outputs=dec_out, name='decoder')

        eval_metrics = [psnr]

        if loss == 'binary_crossentropy':
            optimizer = keras.optimizers.Adadelta(learning_rate=learning_rate, epsilon=epsilon)
            self.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=eval_metrics)
        elif loss == 'mean_squared_error' or loss == 'mse':
            loss = make_area_balanced_mse(shape=input_shape, inpaint_size=inpaint_size)
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate, epsilon=epsilon)
            self.compile(optimizer=optimizer, loss=loss, metrics=eval_metrics)
        elif loss == 'mean_absolute_error' or loss == 'mae':
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate, epsilon=epsilon)
            self.compile(optimizer=optimizer, loss=losses.MeanAbsoluteError(), metrics=eval_metrics)
        elif loss == 'huber':
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate, epsilon=epsilon)
            loss = make_area_balanced_huber(shape=input_shape, inpaint_size=inpaint_size, delta=3.0 / 255.0)
            self.compile(optimizer=optimizer, loss=loss, metrics=eval_metrics)
        else:
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate, epsilon=epsilon)
            self.compile(optimizer=optimizer, loss=loss, metrics=eval_metrics)

    def call(self, input_data):
        self.encoded_data = self.encoder(input_data)
        decoded_data = self.decoder(self.encoded_data)
        return decoded_data

    def init_weights(self, block_size: int, inpaint_size: int):
        checkpoint_path = "./weights_" + \
            str(block_size) + "_" + str(inpaint_size) + "/cp-{epoch:04d}.weights.h5"
        checkpoint_dir = os.path.dirname(checkpoint_path)
        self.build(input_shape=(None,) + self.shape)
        return checkpoint_path, 0

    def load_weights(self, block_size: int, inpaint_size: int, inference_only: bool):
        checkpoint_path = f"./weights_{block_size}_{inpaint_size}/cp-{{epoch:04d}}.weights.h5"
        checkpoint_dir = os.path.dirname(checkpoint_path)
        latest = tf.train.latest_checkpoint(checkpoint_dir)
        
        if latest is None and os.path.exists(checkpoint_dir):
            h5_files = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith(".weights.h5")])
            if h5_files:
                latest = os.path.join(checkpoint_dir, h5_files[-1])

        self.build(input_shape=(None,) + self.shape)
        initial_epoch = 0

        if latest is not None and (os.path.exists(latest) or os.path.exists(latest + ".index")):
            print("Loading weights from " + latest + "...")
            super().load_weights(latest)            
            epoch_str = re.search(r'cp-(\d+)', latest)
            if epoch_str:
                initial_epoch = int(epoch_str.group(1))
        else:
            print("Warning: Loading weights from " + checkpoint_dir + " failed")

        return checkpoint_path, initial_epoch


def make_model(settings):
    input_shape = (settings.input_size, settings.input_size, 1)
    bayesian_decay = np.inf    # Heaviside 2D
    if hasattr(settings, "bayesian_decay"):
        bayesian_decay = settings.bayesian_decay
    return ConvAutoencoder(input_shape, settings.loss, settings.learning_rate,
        epsilon=settings.epsilon,
        quantize_latent=settings.quantize_latent,
        inpaint_size=settings.inpaint_size, bayesian_decay=bayesian_decay)


def lr_drop_scheduler(epoch, learning_rate):
    drop_rate = 0.8
    epochs_drop = 5
    if epoch // epochs_drop > 0:
        return learning_rate
    else:
        return learning_rate * drop_rate


if __name__ == "__main__":
    from logger import ExperimentLogger
    # Create an instance of the Autoencoder model
    autoencoder = make_model(settings)
    data_path = "./images"
    steps_per_epoch = settings.steps_per_epoch if hasattr(settings, "steps_per_epoch") and settings.steps_per_epoch > 0 else 0
    train, test, train_steps, validate_steps = create_dataset(
        data_path, settings.batch_size, settings.inpaint_size, autoencoder.shape, steps_per_epoch)

    if hasattr(settings, "steps_per_epoch") and settings.steps_per_epoch > 0:
        train_steps = min(train_steps, settings.steps_per_epoch)

    if len(sys.argv) > 1 and sys.argv[1] == 'init':
        train_epoch_count = 1
        checkpoint_path, initial_epoch = autoencoder.init_weights(
            settings.input_size, settings.inpaint_size)
    else:
        train_epoch_count = int(sys.argv[1]) if len(sys.argv) > 1 else 0
        checkpoint_path, initial_epoch = autoencoder.load_weights(
            settings.input_size, settings.inpaint_size, inference_only=False)

    save_freq = 'epoch'
    print("initial epoch:", initial_epoch, "batches#:", train_steps)
    use_tensorboard = len(sys.argv) > 2 and sys.argv[2] == "TensorBoard"

    if train_epoch_count > 0:
        import ctypes
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED (don't sleep)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000002)
        callbacks = []
        # Create a callback that saves the model's weights
        cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,
                                                         save_weights_only=True, verbose=1, save_freq=save_freq)
        callbacks.append(cp_callback)
        csv_path = os.path.join(os.path.dirname(checkpoint_path), "history.csv")
        csv_logger = ExperimentLogger(csv_path)
        callbacks.append(csv_logger)

        if use_tensorboard:
            tb_callback = TensorBoard(log_dir='./log')
            callbacks.append(tb_callback)

        lr_scheduler_callback = LearningRateScheduler(lr_drop_scheduler)
        callbacks.append(lr_scheduler_callback)
        version_parts = tf.__version__.split('.')
        if float(version_parts[0] + '.' + version_parts[1] ) >= 2.16:
            autoencoder.fit(train, epochs=initial_epoch + train_epoch_count, initial_epoch=initial_epoch,
                        steps_per_epoch=train_steps,
                        shuffle=False,
                        validation_data=test,
                        validation_steps=validate_steps,
                        callbacks=callbacks)
        else:
            autoencoder.fit(train, epochs=initial_epoch + train_epoch_count, initial_epoch=initial_epoch,
                        steps_per_epoch=train_steps,
                        shuffle=False,
                        validation_data=test,
                        validation_steps=validate_steps,
                        use_multiprocessing=True,
                        workers=1,
                        callbacks=callbacks)
 
    else:
        autoencoder.build((settings.batch_size,) + autoencoder.shape)

    autoencoder.summary()
    # preview test
    files = tf.data.Dataset.list_files(data_path + "/test/*.JPG")
    out_path = "./output"
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    for image_path in files:
        result_image, original_image = evaluate_image(
            autoencoder, image_path, settings.inpaint_size, settings.max_dim, autoencoder.shape)
        base = os.path.basename(image_path.numpy().decode())
        tf.io.write_file(os.path.join(out_path, base + "_result.png"),
                         tf.io.encode_png(result_image.astype(np.uint8)))
        tf.io.write_file(os.path.join(out_path, base + "_original.png"),
                         tf.io.encode_png(original_image.astype(np.uint8)))
