from functools import lru_cache
import numpy as np
"""Generalized Hilbert curve coordinate and 1D/2D stream mapping module."""


def gilbert2d_coords(width, height):
    return list(_gilbert2d_coords(int(width), int(height)))


@lru_cache(maxsize=32)
def _gilbert2d_coords(width: int, height: int):
    """Generalized Hilbert curve for arbitrary rectangle (width x height)."""
    coords = []

    def sgn(x):
        return -1 if x < 0 else (1 if x > 0 else 0)

    def generate(x, y, ax, ay, bx, by):
        w = abs(ax + ay)
        h = abs(bx + by)
        dax, day = sgn(ax), sgn(ay)
        dbx, dby = sgn(bx), sgn(by)

        if h == 1:
            for _ in range(w):
                coords.append((y, x))
                x += dax
                y += day
            return
        if w == 1:
            for _ in range(h):
                coords.append((y, x))
                x += dbx
                y += dby
            return

        ax2, ay2 = ax // 2, ay // 2
        bx2, by2 = bx // 2, by // 2
        w2 = abs(ax2 + ay2)
        h2 = abs(bx2 + by2)

        if 2 * w > 3 * h:
            if (w2 % 2) and (w > 2):
                ax2 += dax
                ay2 += day
            generate(x, y, ax2, ay2, bx, by)
            generate(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
        else:
            if (h2 % 2) and (h > 2):
                bx2 += dbx
                by2 += dby
            generate(x, y, bx2, by2, ax2, ay2)
            generate(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
            generate(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby),
                     -bx2, -by2, -(ax - ax2), -(ay - ay2))

    if width >= height:
        generate(0, 0, width, 0, 0, height)
    else:
        generate(0, 0, 0, height, width, 0)
    return coords


@lru_cache(maxsize=32)
def get_gilbert_flat_indices(height: int, width: int) -> np.ndarray:
    """Returns cached 1D flat indices for scanning a (height, width) grid."""
    coords = gilbert2d_coords(width, height)
    ys = np.fromiter((y for y, _ in coords), dtype=np.int32, count=len(coords))
    xs = np.fromiter((x for _, x in coords), dtype=np.int32, count=len(coords))
    return ys * width + xs


def to_gilbert_1d(arr: np.ndarray) -> np.ndarray:
    """Reorders leading (H, W) dimensions into a 1D Gilbert-curve sequence."""
    h, w = arr.shape[:2]
    idx = get_gilbert_flat_indices(h, w)
    return arr.reshape(h * w, *arr.shape[2:])[idx]


def from_gilbert_1d(seq: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Restores a Gilbert-ordered sequence back to its original (H, W, ...) grid."""
    h, w = target_shape[:2]
    idx = get_gilbert_flat_indices(h, w)
    out = np.empty((h * w, *target_shape[2:]), dtype=seq.dtype)
    out[idx] = seq
    return out.reshape(target_shape)


@lru_cache(maxsize=32)
def gilbert_indices(width: int, height: int) -> tuple:
    """Return index arrays (ys, xs) of length width * height in Hilbert order.

    Parameters
    ----------
    width : int
        Grid width in columns.
    height : int
        Grid height in rows.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Index arrays (ys, xs) with dtype np.int32.
    """
    coords = gilbert2d_coords(width, height)
    expected = width * height
    if len(coords) != expected:
        raise ValueError(
            f"({width}x{height}) Expected {expected} Hilbert coords, got {len(coords)}"
        )

    arr = np.asarray(coords, dtype=np.int32)
    # gilbert2d_coords yields (y, x) pairs
    ys = arr[:, 0]
    xs = arr[:, 1]

    bad_x = np.flatnonzero((xs < 0) | (xs >= width))
    bad_y = np.flatnonzero((ys < 0) | (ys >= height))
    if bad_x.size > 0 or bad_y.size > 0:
        bad_idx = np.unique(np.concatenate([bad_x, bad_y]))[:5]
        samples = [(int(ys[i]), int(xs[i])) for i in bad_idx]
        raise ValueError(
            f"({width}x{height}) Hilbert coordinates out of bounds: "
            f"x in [{xs.min()}, {xs.max()}] (expected [0, {width - 1}]), "
            f"y in [{ys.min()}, {ys.max()}] (expected [0, {height - 1}]), "
            f"sample_bad_yx={samples} at indices={bad_idx.tolist()}"
        )
    return ys, xs


def grid_to_hilbert_stream(grid: np.ndarray) -> np.ndarray:
    """Map a 2D or (H, W, 1) grid into a 1D stream along the Hilbert curve.

    Parameters
    ----------
    grid : np.ndarray
        Input array of shape (H, W) or (H, W, 1).

    Returns
    -------
    np.ndarray
        1D array of length H * W ordered along the Hilbert curve.
    """
    arr2d = np.asarray(grid)
    if arr2d.ndim == 3:
        arr2d = arr2d[..., 0]
    h, w = arr2d.shape[:2]
    ys, xs = gilbert_indices(w, h)
    return arr2d[ys, xs]


def hilbert_stream_to_grid(
    stream: np.ndarray,
    shape: tuple = None,
    dtype: np.dtype = np.int8
) -> np.ndarray:
    """Map a 1D Hilbert-ordered stream back into a 2D or 3D residual grid.

    Parameters
    ----------
    stream : np.ndarray
        1D array of length height * width.
    dtype : np.dtype, optional
        Output array dtype (default np.int8).
    shape : tuple[int, ...] | None, optional
        Target shape (height, width) or (height, width, channels).
        If None, defaults to (stream.size, 1).

    Returns
    -------
    np.ndarray
        Reconstructed residual array with requested dtype and shape.
    """
    vec = np.asarray(stream, dtype=dtype).ravel()

    if shape is None:
        return vec.reshape((vec.size, 1))

    if len(shape) == 2:
        height, width = shape
        channels = None
    elif len(shape) == 3:
        height, width, channels = shape
    else:
        raise ValueError(f"Unsupported target shape {shape}; expected 2D or 3D")

    expected = height * width
    if vec.size != expected:
        raise ValueError(f"Stream length {vec.size} != height*width ({expected})")

    ys, xs = gilbert_indices(width, height)
    grid_2d = np.empty((height, width), dtype=dtype)
    grid_2d[ys, xs] = vec
    return grid_2d.reshape(shape)


def unshuffle_gilbert_blocks(
    diff_gilbert: np.ndarray,
    mask_gilbert: np.ndarray,
    img_shape: tuple,
    block_size: tuple) -> tuple:
    """
    Reorders block-wise Gilbert-ordered residuals `diff_gilbert` and `mask_gilbert`
    back into the spatial 2D raster layout `(H, W)` and `(gh, gw)` for visualization.
    """
    h, w = img_shape[:2]
    gh, gw = h // block_size[0], w // block_size[1]
    n_blocks = gh * gw

    # Exact same block coordinates along the Gilbert curve used in compress_image
    coords = [(by * block_size[0], bx * block_size[1]) for by, bx in gilbert2d_coords(gw, gh)]

    mask_1d = mask_gilbert.ravel()
    diff_blocks = diff_gilbert.reshape(n_blocks, block_size[0], block_size[1], -1)

    mask_2d = np.zeros((gh, gw), dtype=mask_gilbert.dtype)
    diff_2d = np.zeros((h, w, diff_blocks.shape[-1]), dtype=diff_gilbert.dtype)

    for idx, (y, x) in enumerate(coords):
        mask_2d[y//block_size[0], x//block_size[1]] = mask_1d[idx]
        diff_2d[y:y + block_size[0], x:x + block_size[1]] = diff_blocks[idx]

    return diff_2d, mask_2d


def test_hilbert_transforms() -> None:
    """Verify Hilbert curve coverage, bijection, and 2D <-> 1D roundtrip mapping."""
    rng = np.random.default_rng(42)

    for width, height in [(1, 1), (1, 7), (7, 1), (4, 4), (6, 4), (5, 9), (16, 12)]:
        expected_len = width * height
        ys, xs = gilbert_indices(width, height)

        assert ys.shape == (expected_len,), (
            f"({width}x{height}) ys.shape={ys.shape}, expected={(expected_len,)}"
        )
        assert xs.shape == (expected_len,), (
            f"({width}x{height}) xs.shape={xs.shape}, expected={(expected_len,)}"
        )

        # Check index bounds explicitly
        assert np.all((xs >= 0) & (xs < width)), (
            f"({width}x{height}) xs out of [0, {width}): "
            f"min={xs.min()}, max={xs.max()}, sample_yx={list(zip(ys[:5], xs[:5]))}"
        )
        assert np.all((ys >= 0) & (ys < height)), (
            f"({width}x{height}) ys out of [0, {height}): "
            f"min={ys.min()}, max={ys.max()}, sample_yx={list(zip(ys[:5], xs[:5]))}"
        )

        # Check uniqueness (no duplicate (y, x) pairs) and full coverage
        pairs = np.column_stack((ys, xs))
        unique_count = np.unique(pairs, axis=0).shape[0]
        assert unique_count == expected_len, (
            f"({width}x{height}) duplicate coords: unique={unique_count}, expected={expected_len}"
        )

        visited = np.zeros((height, width), dtype=bool)
        visited[ys, xs] = True
        missing = np.argwhere(~visited)
        assert visited.all(), (
            f"({width}x{height}) unvisited cells count={len(missing)}, "
            f"first_missing={missing[:5].tolist()}"
        )

        # Verify 2D -> 1D -> 2D roundtrip for signed int8 residuals
        grid_3d = rng.integers(-128, 128, size=(height, width, 1), dtype=np.int8)
        stream = grid_to_hilbert_stream(grid_3d)
        assert stream.shape == (expected_len,), (
            f"({width}x{height}) stream.shape={stream.shape}, expected={(expected_len,)}"
        )
        restored_3d = hilbert_stream_to_grid(stream, (height, width, 1), dtype=np.int8)
        assert restored_3d.shape == (height, width, 1), (
            f"({width}x{height}) restored_3d.shape={restored_3d.shape}, "
            f"expected={(height, width, 1)}"
        )
        mismatches_3d = int(np.count_nonzero(restored_3d != grid_3d))
        assert mismatches_3d == 0, (
            f"({width}x{height}) int8 roundtrip mismatches={mismatches_3d}/{expected_len}"
        )

        # Verify 2D -> 1D -> 2D roundtrip for 2D input and uint8 dtype
        grid_2d = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
        stream_u8 = grid_to_hilbert_stream(grid_2d)
        restored_u8 = hilbert_stream_to_grid(stream_u8, (height, width), dtype=np.uint8)
        mismatches_u8 = int(np.count_nonzero(restored_u8 != grid_2d))
        assert mismatches_u8 == 0, (
            f"({width}x{height}) uint8 roundtrip mismatches={mismatches_u8}/{expected_len}"
        )


def test_gilbert_curve():
    rng = np.random.default_rng(42)

    for shape in [(15, 26, 72), (360, 624, 1), (17, 13)]:
        h, w = shape[:2]
        coords = gilbert2d_coords(w, h)

        # 1. Verify every cell is visited exactly once
        assert len(coords) == h * w and len(set(coords)) == h * w, f"Coverage error for {shape}"

        # 2. Verify all consecutive steps have Manhattan distance == 1
        pts = np.array(coords)
        steps = np.abs(np.diff(pts, axis=0)).sum(axis=1)
        assert np.all(steps == 1), f"Non-adjacent step found for {shape}: max={steps.max()}"

        # 3. Verify lossless round-trip reorder
        data = rng.integers(-128, 127, size=shape, dtype=np.int8)
        seq = to_gilbert_1d(data)
        restored = from_gilbert_1d(seq, shape)
        assert np.array_equal(data, restored), f"Round-trip mismatch for {shape}"


if __name__ == "__main__":

    test_gilbert_curve()
    test_hilbert_transforms()
    print("All Gilbert curve tests passed (coverage, 1-step continuity, round-trip).")
