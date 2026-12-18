import numpy as np


def diff_image_inplace(image: np.ndarray):
    if image.ndim < 2:
        raise ValueError("Expected at least 2D array")
    if image.shape[1] > 1:
        image[:, 1:] -= image[:, :-1]
    if image.shape[0] > 1:
        image[1:, :] -= image[:-1, :]


def int_image_inplace(diff: np.ndarray):
    if diff.ndim < 2:
        raise ValueError("Expected at least 2D array")
    if diff.shape[0] > 1:
        np.cumsum(diff[1:, :], axis=0, out=diff[1:, :])
        diff[1:, :] += diff[0:1, :]
    if diff.shape[1] > 1:
        np.cumsum(diff[:, 1:], axis=1, out=diff[:, 1:])
        diff[:, 1:] += diff[:, 0:1]


def diff_image(image: np.ndarray, diff_dtype=None):
    target_dtype = image.dtype if diff_dtype is None else diff_dtype
    diff = np.array(image, dtype=target_dtype, copy=True)
    diff_image_inplace(diff)
    return diff


def int_image(diff: np.ndarray, out_dtype=None):
    target_dtype = diff.dtype if out_dtype is None else out_dtype
    image = np.array(diff, dtype=target_dtype, copy=True)
    int_image_inplace(image)
    return image


def diff_crop(image:np.ndarray):
    diff = np.array(image, copy=True)
    diff_crop_inplace(diff)
    return diff


def diff_crop_inplace(image: np.ndarray):
    h, w = image.shape[:2]
    diff = image.copy()
    for x in range(w - 1, 0, -1):
        diff[:, x] -= diff[:, x - 1]
    for y in range(h - 1, 0, -1):
        diff[y, 1:] -= diff[y - 1, 1:]
    image[1:,1:] = diff[1:,1:]


def int_crop(diff: np.ndarray):
    h, w = diff.shape[:2]
    image = diff.copy()
    for x in range(w - 1, 0, -1):
        image[0, x] -= image[0, x - 1]
    for y in range(h - 1, 0, -1):
        image[y, 0] -= image[y - 1, 0]
    int_image_inplace(image)
    return image


def int_crop_inplace(image:np.ndarray):
    h, w = image.shape[:2]
    for x in range(w - 1, 0, -1):
        image[0, x] -= image[0, x - 1]
    for y in range(h - 1, 0, -1):
        image[y, 0] -= image[y - 1, 0]
    int_image_inplace(image)


def encode_latent_delta(latent_int8: np.ndarray) -> np.ndarray:
    """
    Delta-encodes a batch of quantized int8 latents (N_blocks, 3, 3, 8) into int8 (mod 256).
    Subtracts each previous block from the next one along the batch axis.
    """
    n_blocks = latent_int8.shape[0]
    flat = latent_int8.copy()
    flat[1:,...] -= latent_int8[:-1,...]    # Modular int8 delta across batch (wraps mod 256)
    return flat


def decode_latent_delta(delta_int8: np.ndarray) -> np.ndarray:
    """
    Losslessly reconstructs quantized int8 latents (N_blocks, *latent_shape)
    from signed int8 delta stream via modular cumulative sum.
    """
    return np.cumsum(delta_int8, axis=0, dtype=np.int8)


def med_crop(crop_u8: np.ndarray) -> np.ndarray:
    assert crop_u8.dtype == np.uint8, f"{crop_u8.dtype} expected np.uint8"
    p = np.asarray(crop_u8, dtype=np.int16)
    res = np.asarray(crop_u8, np.int8)
    a = p[1:, :-1]   # left
    b = p[:-1, 1:]   # top
    c = p[:-1, :-1]  # top-left

    mn = np.minimum(a, b)
    mx = np.maximum(a, b)
    pred_u8 = (np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c)) & 0xFF).astype(np.uint8)

    res[1:, 1:] = (crop_u8[1:, 1:] - pred_u8).view(np.int8)
    return res


def inv_med_crop_inplace(patch_u8: np.ndarray):
    h, w = patch_u8.shape[:2]
    p = np.asarray(patch_u8, dtype=np.int16)

    for d in range(2, h + w - 1):
        y_start = max(1, d - (w - 1))
        y_end = min(h - 1, d - 1)
        ys = np.arange(y_start, y_end + 1)
        xs = d - ys

        a = p[ys, xs - 1]
        b = p[ys - 1, xs]
        c = p[ys - 1, xs - 1]

        mn = np.minimum(a, b)
        mx = np.maximum(a, b)
        pred_u8 = (np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c)) & 0xFF).astype(np.uint8)
        patch_u8[ys, xs] += pred_u8
        p[ys, xs] = patch_u8[ys, xs]

if __name__ == "__main__":
    def test_latent_delta():
        # Synthetic test with full [-127, 127] range and abrupt transitions
        rng = np.random.default_rng(42)
        sample_latents = rng.integers(-127, 128, size=(120, 3, 3, 8), dtype=np.int8)

        encoded = encode_latent_delta(sample_latents)
        decoded = decode_latent_delta(encoded)

        assert encoded.dtype == np.int8
        assert decoded.dtype == np.int8
        assert decoded.shape == sample_latents.shape
        assert np.array_equal(sample_latents, decoded), "Mismatch after delta decoding!"
        print("latent delta verified.")


    def generate_image():
        data = [x for x in range(100)]
        image = np.array(data, float).reshape(10, 10)
        return image

    def test_diff():
        image = generate_image()
        image_uint8 = image.astype(np.uint8)
        diff = diff_image(image_uint8)
        restored = int_image(diff)
        assert (image_uint8 == restored).all()

        diff = diff_image(image)
        restored = int_image(diff)
        return (image == restored).all()


    def test_diff_inplace():
        image = generate_image()
        transformed = image.copy()
        diff_image_inplace(transformed)
        int_image_inplace(transformed)
        return (image == transformed).all()


    def test_crop():
        image = generate_image()
        transformed = diff_crop(image)
        res = int_crop(transformed)
        return (image == res).all()


    def test_crop_inplace():
        image = generate_image()
        image_uint8 = image.astype(np.uint8)
        diff = image_uint8.copy()
        diff_crop_inplace(diff)
        int_crop_inplace(diff)
        assert (image_uint8 == diff).all()
        transformed = image.copy()
        diff_crop_inplace(transformed)
        int_crop_inplace(transformed)
        return (image == transformed).all()


    def test_med_roundtrip():
        rng = np.random.default_rng(42)

        for shape in [(9, 9, 1), (9, 9), (17, 25, 1)]:
            # Include sharp edges (0 and 255) and random gradients to stress modular wrap-around
            orig = rng.integers(0, 256, size=shape, dtype=np.uint8)
            orig[:4, :4] = 0
            orig[4:, 4:] = 255

            res = med_crop(orig)

            # Simulate decoder buffer: row 0 and col 0 are known borders, [1:, 1:] holds encoded residuals
            rec = np.zeros_like(orig)
            rec[0, :] = orig[0, :]
            rec[:, 0] = orig[:, 0]
            rec[1:, 1:] = res[1:, 1:].view(np.uint8)

            inv_med_crop_inplace(rec)
            assert np.array_equal(orig, rec), f"MED round-trip failed for shape {shape}"

        print("MED round-trip test passed (exact bit-level lossless).")


    if test_diff():
        print("image integration test success")
    else:
        print("image integration test failed")
    if test_diff_inplace():
        print("image inplace integration test success")
    else:
        print("image inplace integration test failed")
    if test_crop():
        print("image crop integration test success")
    else:
        print("image crop integration test failed")
    if test_crop_inplace():
        print("image crop inplace integration test success")
    else:
        print("image crop inplace integration test failed")

    test_latent_delta()
    test_med_roundtrip()
