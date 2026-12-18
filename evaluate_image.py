import numpy as np
import math
import tensorflow as tf
import os
from differentiate import *
from image_zlib import \
    decode_datadiff, encode_datadiff,\
    decode_latent, encode_latent
from gilbert_curve import gilbert2d_coords

import cv2
scale = 127.

DEBUG_VIEW = False
VERBOSE = True
if DEBUG_VIEW:
    import cv2 as cv


def KLdiv(data, cdf, bins=60, percentile=0.1, eps=1.e-12):
    if not (0.0 <= percentile < 50.0):
        raise ValueError("percentile must be in [0.0, 50.0)")

    arr = np.asarray(data).ravel()
    low, high = np.percentile(arr, [percentile, 100.0 - percentile])

    if low == high:
        return 0.0, 0.0

    in_range = (arr >= low) & (arr <= high)
    tail_share = float(1.0 - np.mean(in_range))
    clipped_data = arr[in_range]

    counts, bin_edges = np.histogram(clipped_data, bins=bins, density=False)
    non_empty = counts > 0

    p = counts[non_empty] / counts.sum()

    q_all = np.diff(cdf(bin_edges))
    q = q_all[non_empty]

    q_safe = np.clip(q, eps, None)
    q_safe /= q_safe.sum()

    kl_clipped = float(np.sum(p * np.log(p / q_safe)))
    return kl_clipped, tail_share


def calculate_psnr(img1, img2, max_pixel_value=255.0):
    """
    Calculates the Peak Signal-to-Noise Ratio (PSNR) between two images.

    Args:
        img1 (np.ndarray): The first image (e.g., original).
        img2 (np.ndarray): The second image (e.g., compressed or denoised).
        max_pixel_value (float): The maximum possible pixel value (default is 255.0 for 8-bit images).

    Returns:
        float: The PSNR value in decibels (dB).
    """
    # Ensure images have float64 data type for accurate calculations
    img1 = np.asarray(img1, np.float32)
    img2 = np.asarray(img2, np.float32)

    # Calculate Mean Squared Error (MSE)
    mse = np.mean((img1 - img2) ** 2)

    # If MSE is 0, the images are identical, and PSNR is considered infinity
    if mse == 0:
        return float('inf')

    # Calculate PSNR using the formula
    psnr_value = 20 * math.log10(max_pixel_value / math.sqrt(mse))
    return psnr_value


def entropy(labels):
    """ Computes entropy of label distribution. """
    labels_num = len(labels)
    if labels_num <= 1:
        return 0
    values, counts = np.unique(labels, return_counts=True)
    if len(values) <= 1:
        return 0
    probs = counts / labels_num
    return -(probs * np.log2(probs)).sum()


def block_golomb_bits(res_i8: np.ndarray) -> int:
    """Exact Golomb-Rice bit count for an int8 block using power-of-two thresholds (1 << k)."""
    x = res_i8.ravel().astype(np.int16)
    u = np.where(x >= 0, x << 1, (-x << 1) - 1)
    mean_u = int(u.sum()) // u.size
    k = 0
    while k < 7 and (1 << (k + 1)) <= mean_u:
        k += 1
    return int(np.sum((u >> k) + 1 + k))


@tf.function
def fast_infer_single(model, x):
    return model(x[tf.newaxis, ...], training=False)[0]


def compress_image(model, image: np.ndarray, input_shape, block_size, debug: bool = False):
    image_u8 = np.asarray(image, dtype=np.uint8)
    image_f32 = image_u8.astype(np.float32) * (1.0 / 255.0)
    h, w = image_u8.shape[:2]
    bh, bw = input_shape[:2]
    y_offset = bh - block_size
    x_offset = bw - block_size

    gh, gw = h // block_size, w // block_size
    coords = [(gy * block_size, gx * block_size) for gy, gx in gilbert2d_coords(gw, gh)]
    mask = np.zeros(len(coords), dtype=np.uint8)
    pred_image = image_u8.copy() if debug else None

    blocks = []
    for idx, (y, x) in enumerate(coords):
        # 1. Seed border strips on top and left (modular int8 2D diff_crop)
        if y < y_offset or x < x_offset:
            continue
        # 2. Collect L-shaped context blocks for batched inference
        block = image_f32[y - y_offset:y + block_size, x - x_offset:x + block_size].copy()
        mean_v = (block[:-block_size, :].mean() + block[:, :-block_size].mean()) / 2.0
        block[-block_size:, -block_size:] = mean_v
        smoothed = cv2.GaussianBlur(block, (3, 3), sigmaX=0.6, borderType=cv2.BORDER_REFLECT_101)
        blocks.append(smoothed)

    preds = model.predict(np.asarray(blocks, dtype=np.float32), batch_size=128)
    diff_blocks = np.zeros((len(coords), block_size, block_size, 1), dtype=np.int8)
    pred_idx = 0
    for idx, (y, x) in enumerate(coords):
        # 1. Seed border strips on top and left (modular int8 2D diff_crop)
        if y < y_offset or x < x_offset:
            shift_x = 1 if x > 0 else 0
            shift_y = 1 if y > 0 else 0
            crop = image_u8[y - shift_y:y + block_size, x - shift_x:x + block_size]
            diff_blocks[idx] = med_crop(crop)[shift_y:, shift_x:].astype(np.int8)
            continue

        pred = preds[pred_idx]
        pred_idx += 1
        pred_u8 = np.clip(np.rint(pred[-block_size:, -block_size:] * 255.0), 0, 255).astype(np.uint8)
        if debug:
            pred_image[y:y + block_size, x:x + block_size] = pred_u8

        # 3. Direct residual selector: compare what actually goes into the entropy coder
        orig_patch = image_u8[y:y + block_size, x:x + block_size]
        nn_res = (orig_patch - pred_u8).view(np.int8)

        crop = image_u8[y - 1:y + block_size, x - 1:x + block_size].copy()
        delta_res = med_crop(crop)[1:, 1:].astype(np.int8)
        # L1 energy (mean |residual|) directly correlates with Golomb-Rice bit length
        nn_cost = np.mean(np.abs(nn_res.astype(np.int16)))
        delta_cost = np.mean(np.abs(delta_res.astype(np.int16)))
        if nn_cost <= delta_cost:
            mask[idx] = 1
            diff_blocks[idx] = nn_res
        else:
            diff_blocks[idx] = delta_res

    return diff_blocks.reshape(h, w, 1), mask.reshape((gh, gw)), pred_image


def _compress_image(model, image: np.ndarray, input_shape, block_size, debug: bool = False):
    """ Experimental with SVM block classification"""
    image_u8 = np.asarray(image, dtype=np.uint8)
    image_f32 = image_u8.astype(np.float32) * (1.0 / 255.0)
    h, w = image_u8.shape[:2]
    bh, bw = input_shape[:2]
    y_offset = bh - block_size
    x_offset = bw - block_size

    gh, gw = h // block_size, w // block_size
    coords = [(gy * block_size, gx * block_size) for gy, gx in gilbert2d_coords(gw, gh)]
    mask = np.zeros(len(coords), dtype=np.uint8)
    l1_map = np.zeros((gh, gw, 2), dtype=np.float32)  # ch 0: nn_cost, ch 1: delta_cost
    pred_image = image_u8.copy() if debug else None

    blocks = []
    for idx, (y, x) in enumerate(coords):
        if y < y_offset or x < x_offset:
            continue
        block = image_f32[y - y_offset:y + block_size, x - x_offset:x + block_size].copy()
        mean_v = (block[:-block_size, :].mean() + block[:, :-block_size].mean()) / 2.0
        block[-block_size:, -block_size:] = mean_v
        smoothed = cv2.GaussianBlur(block, (3, 3), sigmaX=0.6, borderType=cv2.BORDER_REFLECT_101)
        blocks.append(smoothed)

    preds = model.predict(np.asarray(blocks, dtype=np.float32), batch_size=128)
    diff_blocks = np.zeros((len(coords), block_size, block_size, 1), dtype=np.int8)
    pred_idx = 0
    for idx, (y, x) in enumerate(coords):
        gy, gx = y // block_size, x // block_size
        if y < y_offset or x < x_offset:
            shift_x = 1 if x > 0 else 0
            shift_y = 1 if y > 0 else 0
            crop = image_u8[y - shift_y:y + block_size, x - shift_x:x + block_size]
            delta_res = med_crop(crop)[shift_y:, shift_x:].astype(np.int8)
            diff_blocks[idx] = delta_res
            med_c = float(np.mean(np.abs(delta_res.astype(np.int16))))
            l1_map[gy, gx, 0] = med_c
            l1_map[gy, gx, 1] = med_c
            continue

        pred = preds[pred_idx]
        pred_idx += 1
        pred_u8 = np.clip(np.rint(pred[-block_size:, -block_size:] * 255.0), 0, 255).astype(np.uint8)
        if debug:
            pred_image[y:y + block_size, x:x + block_size] = pred_u8

        orig_patch = image_u8[y:y + block_size, x:x + block_size]
        nn_res = (orig_patch - pred_u8).view(np.int8)

        crop = image_u8[y - 1:y + block_size, x - 1:x + block_size].copy()
        delta_res = med_crop(crop)[1:, 1:].astype(np.int8)

        nn_cost = float(np.mean(np.abs(nn_res.astype(np.int16))))
        delta_cost = float(np.mean(np.abs(delta_res.astype(np.int16))))
        l1_map[gy, gx, 0] = nn_cost
        l1_map[gy, gx, 1] = delta_cost

        if nn_cost <= delta_cost:
            mask[idx] = 1
            diff_blocks[idx] = nn_res
        else:
            diff_blocks[idx] = delta_res

    _eval_causal_svm_9f(l1_map, y_offset // block_size, x_offset // block_size)
    return diff_blocks.reshape(h, w, 1), mask.reshape((gh, gw)), pred_image


def _eval_causal_svm_2ch(l1_map: np.ndarray, start_gy: int, start_gx: int):
    """Builds 6-feature vectors from 2-channel l1_map [T, L, TL], trains LinearSVC, and prints metrics."""
    from sklearn.svm import LinearSVC

    gh, gw, _ = l1_map.shape
    y0 = max(1, start_gy)
    x0 = max(1, start_gx)

    # Vectorized extraction of 3 causal neighbors: Top (y-1, x), Left (y, x-1), Top-Left (y-1, x-1)
    top = l1_map[y0 - 1:gh - 1, x0:gw, :]       # (H', W', 2)
    left = l1_map[y0:gh, x0 - 1:gw - 1, :]      # (H', W', 2)
    tl = l1_map[y0 - 1:gh - 1, x0 - 1:gw - 1, :]  # (H', W', 2)
    cur = l1_map[y0:gh, x0:gw, :]               # (H', W', 2)

    X = np.concatenate([top, left, tl], axis=-1).reshape(-1, 6)
    gain = (cur[..., 1] - cur[..., 0]).reshape(-1)  # delta_cost - nn_cost
    y = (gain >= 0.0).astype(np.int32)
    w_gain = np.abs(gain)

    if len(np.unique(y)) < 2:
        print("Causal SVM (2-ch): single class only.")
        return

    mid = len(X) // 2
    clf = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    clf.fit(X[:mid], y[:mid], sample_weight=w_gain[:mid] + 1e-3)

    preds = clf.predict(X[mid:])
    y_test = y[mid:]
    g_test = w_gain[mid:]

    acc = 100.0 * float(np.mean(preds == y_test))
    tp = int(np.sum((preds == 1) & (y_test == 1)))
    fp = int(np.sum((preds == 1) & (y_test == 0)))
    fn = int(np.sum((preds == 0) & (y_test == 1)))
    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, tp + fn)

    oracle_gain = float(np.sum(g_test[y_test == 1]))
    svm_gain = float(np.sum(np.where(preds == 1, np.where(y_test == 1, g_test, -g_test), 0.0)))
    capture_pct = 100.0 * svm_gain / max(1e-6, oracle_gain)

    print(
        f"Causal SVM (no mask): Acc={acc:.1f}% | Prec={prec:.1f}% | Rec={rec:.1f}% | "
        f"L1 Gain Captured={capture_pct:.1f}% of oracle",
        flush=True,
    )


def _eval_causal_svm_9f(l1_map: np.ndarray, start_gy: int, start_gx: int):
    """
    Builds 9-feature vectors [nn_cost_if_used, delta_cost, is_cnn_used] for 3 causal neighbors (T, L, TL),
    trains LinearSVC on top half, and evaluates accuracy & captured L1 gain on bottom half.
    """
    from sklearn.svm import LinearSVC

    gh, gw, _ = l1_map.shape
    y0 = max(1, start_gy)
    x0 = max(1, start_gx)

    # Convert 2-ch l1_map [nn_cost, delta_cost] into 3-ch observable state_map [nn_cost_if_used, delta_cost, is_cnn_used]
    nn_c = l1_map[..., 0]
    delta_c = l1_map[..., 1]
    is_cnn = (nn_c < delta_c).astype(np.float32)  # strictly 0.0 on border where nn_c == delta_c
    state_map = np.stack([nn_c * is_cnn, delta_c, is_cnn], axis=-1)  # (gh, gw, 3)
    state_map[..., :2] *= (1.0 / 32.0)
    # Vectorized extraction of 3 causal neighbors: Top (y-1, x), Left (y, x-1), Top-Left (y-1, x-1)
    top = state_map[y0 - 1:gh - 1, x0:gw, :]
    left = state_map[y0:gh, x0 - 1:gw - 1, :]
    tl = state_map[y0 - 1:gh - 1, x0 - 1:gw - 1, :]
    cur = l1_map[y0:gh, x0:gw, :]

    X = np.concatenate([top, left, tl], axis=-1).reshape(-1, 9)
    gain = (cur[..., 1] - cur[..., 0]).reshape(-1)  # delta_cost - nn_cost
    y = (gain >= 0.0).astype(np.int32)
    w_gain = np.abs(gain)

    if len(np.unique(y)) < 2:
        print("Causal SVM (9-feat): single class only.")
        return

    mid = len(X) // 2
    clf = LinearSVC(C=1.0, dual=False, max_iter=10000, random_state=42)
    clf.fit(X[:mid], y[:mid], sample_weight=w_gain[:mid] + 1e-3)

    preds = clf.predict(X[mid:])
    y_test = y[mid:]
    g_test = w_gain[mid:]

    acc = 100.0 * float(np.mean(preds == y_test))
    tp = int(np.sum((preds == 1) & (y_test == 1)))
    fp = int(np.sum((preds == 1) & (y_test == 0)))
    fn = int(np.sum((preds == 0) & (y_test == 1)))
    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, tp + fn)

    oracle_gain = float(np.sum(g_test[y_test == 1]))
    svm_gain = float(np.sum(np.where(preds == 1, np.where(y_test == 1, g_test, -g_test), 0.0)))
    capture_pct = 100.0 * svm_gain / max(1e-6, oracle_gain)

    print(
        f"Causal SVM (9f, no mask): Acc={acc:.1f}% | Prec={prec:.1f}% | Rec={rec:.1f}% | "
        f"L1 Gain Captured={capture_pct:.1f}% of oracle",
        flush=True,
    )


def restore_image(model, diff: np.ndarray, mask: np.ndarray, input_shape, block_size):
    if diff.ndim == 2:
        diff = diff[..., np.newaxis]
    h, w = diff.shape[:2]
    bh, bw = input_shape[:2]
    y_offset = bh - block_size
    x_offset = bw - block_size

    gh, gw = h // block_size, w // block_size
    coords = [(gy * block_size, gx * block_size) for gy, gx in gilbert2d_coords(gw, gh)]

    diff_blocks = diff.reshape(len(coords), block_size, block_size, 1)
    result_image = np.empty((h, w, 1), dtype=np.uint8)
    mask_grid = np.zeros((gh, gw), dtype=np.uint8)
    mask = np.asarray(mask).ravel()
    for idx, (y, x) in enumerate(coords):
        result_image[y:y + block_size, x:x + block_size] = diff_blocks[idx].view(np.uint8)
        mask_grid[y // block_size, x // block_size] = mask[idx]

    mask = mask_grid
    #result_image = diff.astype(np.uint8)
    #mask = mask.reshape(h // block_size, w // block_size)

    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            if mask[y // block_size, x // block_size]:
                block = result_image[y - y_offset:y + block_size, x - x_offset:x + block_size, :].astype(np.float32) * (
                            1.0 / 255.0)
                mean_v = (block[:-block_size, :].mean() + block[:, :-block_size].mean()) / 2.0
                block[-block_size:, -block_size:] = mean_v
                smoothed = cv2.GaussianBlur(block, (3, 3), sigmaX=0.6, borderType=cv2.BORDER_REFLECT_101)
                predict = fast_infer_single(model, smoothed)
                #predict = fast_infer_single(model, block)
                pred_u8 = np.clip(np.rint(predict[-block_size:, -block_size:, :] * 255.0), 0, 255).astype(np.uint8)
                result_image[y:y + block_size, x:x + block_size, :] += pred_u8
            else:
                shift_x = 1 if x > 0 else 0
                shift_y = 1 if y > 0 else 0
                inv_med_crop_inplace(result_image[y - shift_y:y + block_size, x - shift_x:x + block_size, :])

    return result_image


def _restore_image(model, diff : np.array, mask: np.array, input_shape, block_size):
    image_shape = diff.shape
    h, w = image_shape[:2]
    bh, bw = input_shape[:2]
    y_offset = bh - block_size
    result_image = np.array(diff, np.float32)
    mask=mask.reshape(h//block_size, w//block_size)
    x_offset = bw - block_size
    if DEBUG_VIEW:
        delim = np.ones([bh,1,1], np.float32)
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            if mask[y//block_size,x//block_size]:
                block = result_image[y - y_offset: y + block_size, x - x_offset: x + block_size, :].copy()
                mean_v = (block[: -block_size, :].mean() + block[:, : -block_size].mean()) / 2
                block[-block_size:, -block_size:] = mean_v
                predict = model(block[np.newaxis, ...]/255.)[0,...]
                result_image[ y: y + block_size, x: x + block_size, :] = int_image(diff[y: y + block_size, x: x + block_size, :]) + \
                    np.clip(predict[ -block_size:, -block_size:, :] * 255, 0, 255)
            else:
                shift_x = 1 if x > 0 else 0
                shift_y = 1 if y > 0 else 0
                int_crop_inplace(result_image[y - shift_y: y + block_size, x - shift_x: x + block_size, :])
            if DEBUG_VIEW:
                v = np.hstack([block, delim,
                   result_image[y - y_offset: y + block_size, x - x_offset : x + block_size]]) * 255
                v = cv.resize(v, (0,0), fx=4, interpolation=cv.INTER_NEAREST)
                cv.imshow("preview", np.clip(v, 0, 255).astype(np.uint8))
                cv.waitKey()

    return result_image.astype(np.uint8)


def restore_image_from_file(model, compressed_file_path : str, input_shape, block_size, batch_size):
    """
    :param model:
    :param compressed_file_path:
    :param input_shape:
    :param block_size:
    :return: restored image
    """
    with open(compressed_file_path, "rb") as f:
        buf = f.read()
    if block_size > 0:
        diff, mask = decode_datadiff(buf)
        return restore_image(model, diff[...,np.newaxis], mask, input_shape, block_size)
    else:
        latent, diff = decode_latent(buf)
        return latent_restore_image(model, latent, diff, input_shape, batch_size)


def compress_image_to_file(model, image: np.array,
                           compressed_file_path : str, input_shape, block_size, batch_size, zero_diff = 0):
    """
    :param model:
    :param compressed_file_path:
    :param input_shape:
    :param block_size:
    :return: diff - for statistics evaluation
    """
    if block_size > 0:
        diff, mask, _ = compress_image(model, image, input_shape, block_size)
        if VERBOSE:
            print("CNN predicted blocks", mask.sum(), "of", mask.shape[0] * mask.shape[1],
                "ratio", mask.sum() / (mask.shape[0] * mask.shape[1]))
        compressed_data = encode_datadiff(diff, mask)
    else:
        latent, diff = latent_compress_image(model, image, input_shape, batch_size)
        if zero_diff == 1:
           diff.fill(0)
        compressed_data = encode_latent(latent, diff)

    total_bytes = image.shape[0] * image.shape[1]
    if VERBOSE:
        print(len(compressed_data), "CR", (1. * total_bytes) / len(compressed_data))
    with open(compressed_file_path, "wb") as f:
        f.write(compressed_data)
    return diff


def prepare_image(image_path: str, max_dim: int, block_shape: np.array, inpaint_block_size: int):
    """
    Load image of needed size adjusted for block shape, values is normalized to [0..1]
    :param image_path:
    :param max_dim: the image is resized to this size
    :param block_shape: input size to autoencoder
    :param inpaint_block_size: if 0 no inpainting is applied, should be less than block_shape dimensions
    :return:
    """
    data = tf.io.read_file(image_path)
    _, extension = os.path.splitext(image_path if type(image_path) is str else image_path.numpy().decode("utf-8"))
    extension = extension.lower()
    if extension == ".jpg":
        image = tf.io.decode_jpeg(data, channels=block_shape[2])
    elif extension == ".png":
        image = tf.io.decode_png(data, channels=block_shape[2])
    elif extension == ".bmp":
        image = tf.io.decode_bmp(data, channels=block_shape[2])
    elif extension == ".gif":
        image = tf.io.decode_gif(data)[0]
        image = tf.image.rgb_to_grayscale(image)
    else:
        return None
    h, w = image.shape[:2]
    h_orig, w_orig = h, w
    if h > max_dim and w > max_dim:
        if h > w:
            w = w * max_dim // h
            h = max_dim
        else:
            h = h * max_dim // w
            w = max_dim

    # padding
    if inpaint_block_size > 0:
        pad_h = (h - block_shape[0] + inpaint_block_size) // inpaint_block_size * inpaint_block_size + block_shape[0] - inpaint_block_size
        pad_w = (w - block_shape[1] + inpaint_block_size) // inpaint_block_size * inpaint_block_size + block_shape[1] - inpaint_block_size
    else:
        pad_h = h // block_shape[0] * block_shape[0]
        pad_w = w // block_shape[1] * block_shape[1]

    if h_orig != h or w_orig != w:
        image = tf.image.resize(image, (h, w), method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)  # preserve original noise
        if VERBOSE:
            print("Input is resized to max acceptable dimension")
    if pad_w > w or pad_h > h:
        image = tf.image.pad_to_bounding_box(image, 0, 0, pad_h, pad_w)
        if VERBOSE:
            print("Input is padded to fit block shape")
    if pad_w < w or pad_h < h:
        dh = (h - pad_h)//2
        dw = (w - pad_w)//2
        image = tf.image.crop_to_bounding_box(image, dh, dw, pad_h, pad_w)
        if VERBOSE:
            print(f"Input {w}x{h} is cropped to fit block shape {pad_w}x{pad_h}")
    return tf.cast(image, np.uint8), tf.shape(image)[:2]


def latent_compress_image(model, image_n: np.array, input_shape, batch_size):
    image = np.asarray(image_n, np.float32) / 255.0
    h, w = image.shape[:2]
    bh, bw = input_shape[:2]

    gh, gw = h // bh, w // bw
    coords = [(gy * bh, gx * bw) for gy, gx in gilbert2d_coords(gw, gh)]
    #coords = [(y, x) for y in range(0, h, bh) for x in range(0, w, bw)]

    image_blocks = np.array([image[y:y + bh, x:x + bw] for y, x in coords], dtype=np.float32)

    latent_f32 = model.encoder.predict(image_blocks, batch_size=batch_size)
    latent_int8 = np.clip(np.rint(latent_f32 * scale), -scale-1, scale)
    latent_dequant = latent_int8 / scale
    result = model.decoder.predict(latent_dequant, batch_size=batch_size)

    result_image = np.empty_like(image)
    for idx, (y, x) in enumerate(coords):
        result_image[y:y + bh, x:x + bw] = result[idx]

    pred_u8 = np.clip(np.rint(result_image * 255.0), 0, 255).astype(np.uint8)
    diff = np.asarray(image_n, np.uint8) - pred_u8
    latent_int8 = encode_latent_delta(latent_int8.astype(np.int8))
    return latent_int8, diff.view(np.int8)


def latent_restore_image(model, latent_int8: np.array, diff: np.array, input_shape, batch_size):
    h, w = diff.shape[:2]
    bh, bw = input_shape[:2]
    #coords = [(y, x) for y in range(0, h, bh) for x in range(0, w, bw)]
    gh, gw = h // bh, w // bw
    coords = [(gy * bh, gx * bw) for gy, gx in gilbert2d_coords(gw, gh)]

    latent_int8 = decode_latent_delta(latent_int8) 
    latent_dequant = np.asarray(latent_int8, np.float32) / scale
    result = model.decoder.predict(latent_dequant, batch_size=batch_size)
    result_image = np.empty(diff.shape, dtype=np.float32)
    for idx, (y, x) in enumerate(coords):
        result_image[y:y + bh, x:x + bw] = result[idx]

    pred_u8 = np.clip(np.rint(result_image * 255.0), 0, 255).astype(np.uint8)
    return (pred_u8 + diff.view(np.uint8)).astype(np.uint8)


def evaluate_image(model, image_path, inpaint_block_size, max_dim, input_shape, batch_size=64):
    """
    Calculates difference between the original and autoencoder output image.
    This can be useful for estimation of the residual statistics.
    :param model: CNN autoencoder
    :param image_path: test image path
    :param inpaint_block_size: discarded subblock size for inpaining
    :param max_dim: maximum image processing size
    :param input_shape: CNN input shape
    :param batch_size: batch for inference
    :return: reconstructed and original image (resized to maximum size)
    """
    image, (h, w) = prepare_image(image_path, inpaint_block_size=inpaint_block_size, max_dim=max_dim, block_shape=input_shape)
    image = image.numpy().astype(np.float32) / 255.
    image_blocks = []
    if inpaint_block_size > 0:
        for y in range(0, h - input_shape[0], inpaint_block_size):
            for x in range(0, w - input_shape[1], inpaint_block_size):
                block = image[y:y + input_shape[0], x:x + input_shape[1]].copy()
                block[-inpaint_block_size:, -inpaint_block_size:] = block.mean()
                image_blocks.append(block)
    else:
        for y in range(0, h, input_shape[0]):
            for x in range(0, w, input_shape[1]):
                block = image[y:y + input_shape[0], x:x + input_shape[1]]
                image_blocks.append(block)

    test_block_ds = tf.data.Dataset.from_tensor_slices(image_blocks)
    test_ds = test_block_ds.batch(batch_size)
    latent = model.encoder.predict(test_ds)
    latent_block_ds = tf.data.Dataset.from_tensor_slices(latent)
    latent_ds = latent_block_ds.batch(batch_size)
    result = model.decoder.predict(latent_ds)
    idx = 0
    result_image = np.zeros(image.shape, np.float32)
    if inpaint_block_size > 0:
        b = inpaint_block_size
        for y in range(input_shape[1] - b, h - b, b):
            for x in range(input_shape[0] - b, w - b, b):
                result_image[y:y + b, x:x + b] = result[idx][-b:, -b:]
                idx += 1
    else:
        for y in range(0, h, input_shape[0]):
            for x in range(0, w, input_shape[1]):
                result_image[y:y + input_shape[0], x:x + input_shape[1]] = result[idx][:, :]
                idx += 1

    result_image *= 255.
    image *= 255.
    return result_image.astype(np.uint8), image.astype(np.uint8)


if __name__ == "__main__":
    image, (h, w) = prepare_image("./images/train/Test_chart_11.jpg", max_dim=512, block_shape=(28,28,1), inpaint_block_size=8)

    if tf.shape(image)[0] == h and tf.shape(image)[1] == w:
        print("Image prepared correctly")
    else:
        print("Image preparation failed")