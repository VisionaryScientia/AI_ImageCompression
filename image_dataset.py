import os
import random
import numpy as np
import tensorflow as tf
from evaluate_image import calculate_psnr
from zlib import adler32


def augment_batch(x, y):
    op = tf.random.uniform((), minval=0, maxval=8, dtype=tf.int32)
    if op >= 4:
        x = tf.image.flip_left_right(x)
        y = tf.image.flip_left_right(y)
    x = tf.image.rot90(x, k=op % 4)
    y = tf.image.rot90(y, k=op % 4)
    if op == 7:
        x = x * 0.6667
        y = y * 0.6667
    return x, y


def list_image_files(data_dir: str):
    return [os.path.join(data_dir, os.fsdecode(file)) for file in os.listdir(data_dir)
        if os.fsdecode(file).lower().endswith(".jpg") or os.fsdecode(file).lower().endswith(".png")]


def count_blocks_in_image(filename: str, inpaint_size: int, shape: (int, int, int)):
    data = tf.io.read_file(filename)
    image = tf.io.decode_jpeg(data, channels=shape[2])
    h, w = image.shape[:2]
    if inpaint_size > 0:
        y_count = max(0, (h - shape[0]) // inpaint_size + 1)
        x_count = max(0, (w - shape[1]) // inpaint_size + 1)
    else:
        step = shape[0]
        y_count = max(0, (h - shape[0]) // step + 1)
        x_count = max(0, (w - shape[1]) // step + 1)
    return y_count * x_count


def count_dataset_blocks(data_dir: str, inpaint_size: int, input_shape: (int, int, int)):
    return sum(count_blocks_in_image(filename, inpaint_size, input_shape) for filename in list_image_files(data_dir))


def despeckle_tf(image, max_diff=3.0):
    """
    PSNR  > 43-47 dB.
    """
    is_3d = (len(image.shape) == 3)
    x = tf.expand_dims(image, axis=0) if is_3d else image

    padded = tf.pad(x, [[0, 0], [1, 1], [1, 1], [0, 0]], mode='REFLECT')
    blurred = tf.nn.avg_pool2d(padded, ksize=3, strides=1, padding='VALID')

    diff = tf.clip_by_value(blurred - x, -max_diff, max_diff)
    clean = x + diff

    return tf.squeeze(clean, axis=0) if is_3d else clean


def read_image(filename: str, inpaint_size: int, shape: (int, int, int),
               augment: bool, denoise: bool = False, max_samples=0):
    """
    Load the raw data from the image, compute despeckled target once per image,
    and split both into synchronized blocks (raw input -> clean target).
    max_samples: the number of samples retrieved from the given image, 0 means extract the all samples
    """
    if not augment:
        file_seed = adler32(os.path.basename(filename).encode("utf-8"))
        rng = random.Random(file_seed)
    else:
        rng = random

    data = tf.io.read_file(filename)
    image = tf.cast(tf.io.decode_jpeg(data, channels=shape[2]), tf.float32)
    if denoise:
        clean = despeckle_tf(image)
        psnr_val = calculate_psnr(clean, image)
        print(f"{filename[-28:]:>28} | psnr = {psnr_val:5.2f} dB")
        image = image * (1.0 / 255.0)
        clean = clean * (1.0 / 255.0)
    else:
        image = image * (1.0 / 255.0)
        clean = image

    h, w = image.shape[:2]
    bh, bw, ch = shape
    y_limit = h - bh
    x_limit = w - bw

    if inpaint_size > 0:
        step = inpaint_size
        y_offset = rng.randint(0, max(0, step - 1)) if y_limit > 0 else 0
        x_offset = rng.randint(0, max(0, step - 1)) if x_limit > 0 else 0
        coords = [
            (y, x)
            for y in range(y_offset, y_limit + 1, step)
            for x in range(x_offset, x_limit + 1, step)
        ]

        if max_samples > 0 and len(coords) > max_samples:
            coords = rng.sample(coords, max_samples)

        # Prebuild static mask [bh, bw, 1]: 1.0 on known context, 0.0 inside bottom-right hole
        mask_np = np.ones((bh, bw, 1), dtype=np.float32)
        mask_np[-inpaint_size:, -inpaint_size:, :] = 0.0
        known_mask = tf.constant(mask_np, dtype=tf.float32)
        hole_mask = 1.0 - known_mask
        known_pixels_count = float((bh * bw - inpaint_size * inpaint_size) * ch)

        for y, x in coords:
            a_raw = image[y:y + bh, x:x + bw]
            a_clean = clean[y:y + bh, x:x + bw]
            if augment:
                a_raw, a_clean = augment_batch(a_raw, a_clean)

            # Compute mean strictly over known L-shaped context (no leakage from hole!)
            known_part = a_raw * known_mask
            mean_v = tf.reduce_sum(known_part) / known_pixels_count
            b = known_part + hole_mask * mean_v
            yield (b, a_clean)
    else:
        y_offset = rng.randint(0, max(0, bh - 1)) if y_limit > 0 else 0
        x_offset = rng.randint(0, max(0, bw - 1)) if x_limit > 0 else 0
        coords = [
            (y, x)
            for y in range(y_offset, y_limit + 1, bh)
            for x in range(x_offset, x_limit + 1, bw)
        ]
        if max_samples > 0 and len(coords) > max_samples:
            coords = rng.sample(coords, max_samples)
        for y, x in coords:
            a_raw = image[y:y + bh, x:x + bw]
            a_clean = clean[y:y + bh, x:x + bw]
            if augment:
                a_raw, a_clean = augment_batch(a_raw, a_clean)
            yield (a_raw, a_clean)


def process_path(data_dir: str, inpaint_size: int, shape: (int, int, int),
                 augment: bool, denoise: bool = False, max_samples_per_image=0):
    """
    :param data_dir: imput directory with train images
    :param inpaint_size: inpainted block dimensions, right down corner of the context
    :param shape: context block dimensions (32,32,3)
    :return:
    """
    dir_path = data_dir.decode()
    if dir_path.lower().endswith(".jpg") or dir_path.lower().endswith(".png"):
        for r in read_image(dir_path, inpaint_size, shape, augment, denoise, max_samples_per_image):
            yield r
    else:
        files = list_image_files(dir_path)
        random.shuffle(files)
        for filename in files:
            for r in read_image(filename, inpaint_size, shape, augment, denoise, max_samples_per_image):
                yield r


def create_dataset(data_dir: str, batch_size: int,
                   inpaint_size: int, input_shape: (int,int,int), steps_per_epoch=0):

    capacity_bytes = 300 * 1024**2
    bytes_per_sample = 2 * int(np.prod(input_shape)) * 4  # 2 float32 tensors (4 bytes each)
    buffer_size = capacity_bytes // bytes_per_sample
    assert buffer_size > 0
    total_train_samples = count_dataset_blocks(data_dir + "/train", inpaint_size, input_shape)
    total_validation_samples = count_dataset_blocks(data_dir + "/validate", inpaint_size, input_shape)
    train_steps = max(1, total_train_samples // batch_size)
    validate_steps = max(1, total_validation_samples // batch_size)
    if steps_per_epoch > 0:
        train_steps = min(train_steps, steps_per_epoch)
        validate_steps = min(validate_steps, steps_per_epoch//5)

    train_images_count = len(list_image_files(data_dir + "/train"))
    validate_images_count = len(list_image_files(data_dir + "/validate"))
    train_samples_per_image = (train_steps * batch_size) // train_images_count + 1
    validate_samples_per_image = (validate_steps * batch_size) // validate_images_count + 1
    augment = False    # augmentation is provided by mapping
    denoise = True
    train_block_ds = tf.data.Dataset.from_generator(process_path,
        args=[data_dir + "/train", inpaint_size, input_shape, augment, denoise, train_samples_per_image],
        output_types=(tf.float32, tf.float32), output_shapes=(input_shape, input_shape))
    train_ds = (
        train_block_ds
            .cache()
            .shuffle(buffer_size=min(train_steps * batch_size, buffer_size), reshuffle_each_iteration=True)
            .batch(batch_size)
            .map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
            .repeat()
            .prefetch(tf.data.AUTOTUNE)
    )

    augment = False
    denoise = False
    test_block_ds = tf.data.Dataset.from_generator(process_path,
        args=[data_dir + "/validate", inpaint_size, input_shape, augment, denoise, validate_samples_per_image],
        output_types=(tf.float32, tf.float32), output_shapes=(input_shape, input_shape))
    test_ds = (
        test_block_ds
            .batch(batch_size)
            .take(validate_steps)
            .cache()
            .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, test_ds, train_steps, validate_steps


if __name__ == "__main__":
    VIEW_BLOCK = False
    if VIEW_BLOCK: 
        import cv2 as cv
    input_data_dir = "./images"
    inpaint_size = 16
    batch_size = 8
    shape = (32, 32, 3)
    train_ds, validate_ds, _, _ = create_dataset(input_data_dir, batch_size, inpaint_size, shape)
    count = 0
    COUNT_N = batch_size * 100
    key = 0
    for im0, im1 in train_ds:
        for k in range(batch_size):
            if VIEW_BLOCK:
                v = (np.hstack([im0[k].numpy(), im1[k].numpy()]) * 255).astype(np.uint8)
                cv.imshow("test", v)
                key = cv.waitKey(0)
                if key == 27:
                    count = COUNT_N
        count += 1
        if count >= COUNT_N:
            break
    print("Batch Blocks generation test:", "succeeded" if count == COUNT_N else "failed")
