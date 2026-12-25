from functools import lru_cache
import numpy as np
"""Generalized Hilbert curve coordinate and 1D/2D stream mapping module."""


def gilbert2d_coords(width, height):
    return list(_gilbert2d_coords(int(width), int(height)))


@lru_cache(maxsize=32)
def _gilbert2d_coords(width: int, height: int):
    """Generalized Hilbert curve for arbitrary rectangle (width x height).
       return:  coords list of (y, x)
    """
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


@lru_cache(maxsize=8)
def get_8_transformed_blocks(B: int) -> np.ndarray:
    """
    Takes the base Level-2 curve from gilbert2d_coords(B, B) in (y, x) format
    and generates all 8 dihedral (D4) transformations (rotations & reflections).
    Note: All 8 are required because the path is directed (start -> end).
    Returns an array of shape (8, B*B, 2).
    """
    pts = np.asarray(gilbert2d_coords(B, B), dtype=np.int32)
    y, x = pts[:, 0], pts[:, 1]
    M = B - 1

    return np.stack([
        np.column_stack((y, x)),           # 0: Identity
        np.column_stack((y, M - x)),       # 1: Horizontal flip
        np.column_stack((M - y, x)),       # 2: Vertical flip
        np.column_stack((M - y, M - x)),   # 3: Rotate 180 deg
        np.column_stack((x, y)),           # 4: Transpose (main diagonal flip)
        np.column_stack((M - x, y)),       # 5: Rotate 90 deg CCW
        np.column_stack((x, M - y)),       # 6: Rotate 90 deg CW
        np.column_stack((M - x, M - y)),   # 7: Anti-diagonal flip
    ], axis=0)


def assign_block_transforms(macro_coords_yx, B: int):
    """
    Analyzes block adjacency along the Level-1 trajectory (macro_coords_yx)
    and selects a seamless sequence of D4 transformations (0..7).
    Returns:
      - transform_ids: (N_blocks,) array of transformation indices (0..7)
      - transforms_lut: (8, B*B, 2) array of local (dy, dx) offsets
    """
    transforms_lut = get_8_transformed_blocks(B)
    macro_blocks = np.asarray(macro_coords_yx, dtype=np.int32)
    n_blocks = len(macro_blocks)
    M = B - 1

    if n_blocks <= 1:
        return np.zeros(n_blocks, dtype=np.int32), transforms_lut

    starts = [tuple(t[0]) for t in transforms_lut]   # (sy, sx)
    ends = [tuple(t[-1]) for t in transforms_lut]    # (ey, ex)

    def is_adjacent(end_yx, start_yx, dy, dx):
        ey, ex = end_yx
        sy, sx = start_yx
        if dx == 1:   return ex == M and sx == 0 and ey == sy  # Next block is right
        if dx == -1:  return ex == 0 and sx == M and ey == sy  # Next block is left
        if dy == 1:   return ey == M and sy == 0 and ex == sx  # Next block is down
        if dy == -1:  return ey == 0 and sy == M and ex == sx  # Next block is up
        return False

    # 1D dynamic programming along the macro-block sequence to ensure 1-pixel steps
    dp = np.zeros((n_blocks, 8), dtype=bool)
    parent = np.full((n_blocks, 8), -1, dtype=np.int32)
    dp[0, :] = True

    for i in range(n_blocks - 1):
        dy = macro_blocks[i + 1, 0] - macro_blocks[i, 0]
        dx = macro_blocks[i + 1, 1] - macro_blocks[i, 1]
        for t_curr in range(8):
            if not dp[i, t_curr]:
                continue
            for t_next in range(8):
                if is_adjacent(ends[t_curr], starts[t_next], dy, dx):
                    dp[i + 1, t_next] = True
                    parent[i + 1, t_next] = t_curr

    valid_last = np.where(dp[-1])[0]
    assert len(valid_last) > 0, "No seamless transition found between adjacent blocks!"

    # Backtrack to recover the valid sequence of transformation IDs
    transform_ids = np.zeros(n_blocks, dtype=np.int32)
    transform_ids[-1] = valid_last[0]
    for i in range(n_blocks - 1, 0, -1):
        transform_ids[i - 1] = parent[i, transform_ids[i]]

    return transform_ids, transforms_lut


@lru_cache(maxsize=32)
def _get_two_level_gilbert_flat_indices(h: int, w: int, block_size: int = 24) -> np.ndarray:
    """
    Computes and caches flat 1D indices for a seamless two-level Hilbert traversal
    (Level 1 macro-grid of blocks -> Level 2 D4-aligned intra-block curve).
    """
    B = int(block_size)
    if h % B != 0 or w % B != 0:
        raise ValueError(f"Image dimensions ({h}, {w}) must be divisible by block_size={B}")

    grid_h, grid_w = h // B, w // B
    macro_yx = gilbert2d_coords(grid_w, grid_h)
    transform_ids, transforms_lut = assign_block_transforms(macro_yx, B)

    macro_arr = np.asarray(macro_yx, dtype=np.int32)
    coords_yx = ((macro_arr * B)[:, None, :] + transforms_lut[transform_ids]).reshape(-1, 2)

    return (coords_yx[:, 0] * w + coords_yx[:, 1]).astype(np.intp)


def to_two_level_gilbert_1d(arr: np.ndarray, block_size: int = 24) -> np.ndarray:
    """Reorders leading (H, W) dimensions into a seamless 1D two-level Hilbert sequence."""
    h, w = arr.shape[:2]
    idx = _get_two_level_gilbert_flat_indices(h, w, block_size)
    return arr.reshape(h * w, *arr.shape[2:])[idx]


def from_two_level_gilbert_1d(seq: np.ndarray, target_shape: tuple, block_size: int = 24) -> np.ndarray:
    """Restores a two-level Hilbert-ordered sequence back to its original (H, W, ...) grid."""
    h, w = target_shape[:2]
    idx = _get_two_level_gilbert_flat_indices(h, w, block_size)
    out = np.empty((h * w, *target_shape[2:]), dtype=seq.dtype)
    out[idx] = seq
    return out.reshape(target_shape)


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

        # 4. Verify lossless round-trip block-based reorder
    for shape in [(72, 72, 72), (360, 624, 1), (24, 24)]:
        data = rng.integers(-128, 127, size=shape, dtype=np.int8)
        seq = to_two_level_gilbert_1d(data)
        restored = from_two_level_gilbert_1d(seq, shape)
        assert np.array_equal(data, restored), f"Two-level Round-trip mismatch for {shape}"

if __name__ == "__main__":

    test_gilbert_curve()
    print("All Gilbert curve tests passed (coverage, 1-step continuity, round-trip).")
