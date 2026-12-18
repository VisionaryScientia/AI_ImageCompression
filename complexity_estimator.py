import os                                    
import platform
import time
import tensorflow as tf
from settings import settings
from compress import load


def get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return name.strip()
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def measure_peak_fp32_gflops(size: int = 2048, iters: int = 10) -> float:
    a = tf.random.normal((2 * size, size), dtype=tf.float32)
    b = tf.random.normal((size, 2 * size), dtype=tf.float32)
    c = tf.matmul(a, b)
    _ = tf.reduce_sum(c)
    t0 = time.perf_counter()
    for _ in range(iters):
        c = tf.matmul(a, b)
    _ = tf.reduce_sum(c)
    dt = (time.perf_counter() - t0) / iters
    flops = 2.0 * a.shape[0] * a.shape[1] * b.shape[1]
    return (flops / dt) / FLOPS_PER_GFLOP


# Frame and block geometry derived from settings
BLOCK_SIZE = settings.input_size
DEFAULT_INPAINT_SIZE = settings.inpaint_size
FRAME_WIDTH = settings.max_dim
ASPECT_RATIO_NUMERATOR = 2
ASPECT_RATIO_DENOMINATOR = 3
FRAME_HEIGHT = (settings.max_dim * ASPECT_RATIO_NUMERATOR) // ASPECT_RATIO_DENOMINATOR

INPAINT_CONTEXT_TILES = 2  # 2 tiles along each causal axis for 16-px L-context
INPAINT_PRED_BLOCK_PX = 64  # 8x8 predicted pixels per inpaint block

# Model FLOPs per block (forward pass)
print ("="*80)
print ("Don't forget to adjust actual NN configuration paramenetrs for FLOPS_INPAINT and FLOPS_LATENT!")
print ("="*80)
FLOPS_INPAINT = 732_984
ENCODER_FLOPS_LATENT = 137_448
DECODER_FLOPS_LATENT = 595_392
FLOPS_LATENT = ENCODER_FLOPS_LATENT + DECODER_FLOPS_LATENT  # 732_840

# Profiling and reporting constants
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5
FLOPS_PER_GFLOP = 1.e9
MS_PER_SEC = 1000.0
US_PER_MS = 1000.0
PERCENT_SCALE = 100.0
REPORT_LINE_WIDTH = 72
FRAME_PIXELS = FRAME_WIDTH * FRAME_HEIGHT


def _count_frame_blocks(inpaint_size: int) -> int:
    if inpaint_size > 0:
        cols = max(0, (FRAME_WIDTH // inpaint_size) - INPAINT_CONTEXT_TILES)
        rows = max(0, (FRAME_HEIGHT // inpaint_size) - INPAINT_CONTEXT_TILES)
        return cols * rows
    if BLOCK_SIZE <= 0:
        return 0
    cols = FRAME_WIDTH // BLOCK_SIZE
    rows = FRAME_HEIGHT // BLOCK_SIZE
    return cols * rows


def _benchmark_callable(fn, x, warmup_runs: int = WARMUP_RUNS, runs: int = BENCHMARK_RUNS) -> float:
    for _ in range(warmup_runs):
        _ = fn(x)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = fn(x)
    return ((time.perf_counter() - t0) / runs) * MS_PER_SEC


def _calc_stage(ms: float, pixels: int, flops: float, peak_gflops: float):
    gflops = flops / FLOPS_PER_GFLOP
    theor_ms = (gflops / peak_gflops) * MS_PER_SEC if peak_gflops > 0 else 0.0
    eff_gflops = gflops / (ms / MS_PER_SEC) if ms > 0 else 0.0
    flops_per_px = flops / pixels if pixels > 0 else 0.0
    us_per_px = (ms * US_PER_MS) / pixels if pixels > 0 else 0.0
    return ms, theor_ms, eff_gflops, flops_per_px, us_per_px


def profile_frame() -> None:
    inpaint_size = settings.inpaint_size
    cpu_name = get_cpu_name()
    n_cores = os.cpu_count() or 1
    peak_gflops = measure_peak_fp32_gflops()

    n_blocks = _count_frame_blocks(inpaint_size)
    if n_blocks <= 0:
        print("No blocks to profile.")
        return

    model = load()
    dummy_blocks = tf.random.uniform(
        (n_blocks, BLOCK_SIZE, BLOCK_SIZE, settings.channels),
        dtype=tf.float32,
    )


    @tf.function
    def encode_fn(x):
        out = model.encoder(x, training=False)
        if isinstance(out, (list, tuple)):
            return tf.add_n([tf.reduce_sum(t) for t in out])
        return tf.reduce_sum(out)


    @tf.function
    def decode_fn(z):
        rec = model.decoder(z, training=False)
        if isinstance(rec, (list, tuple)):
            return tf.add_n([tf.reduce_sum(t) for t in rec])
        return tf.reduce_sum(rec)


    dummy_latent = model.encoder(dummy_blocks, training=False)

    cnn_ratio = 1.0 #if inpaint_size == 0 else 0.1

    if inpaint_size == 0:
        ae_enc_ms = _benchmark_callable(encode_fn, dummy_blocks)
        ae_dec_ms = _benchmark_callable(decode_fn, dummy_latent)
        # Coder computes prediction & residuals via encoder + decoder on all blocks
        coder_ms = ae_enc_ms + ae_dec_ms
        input_pixels = FRAME_PIXELS
        coder_flops = n_blocks * (ENCODER_FLOPS_LATENT + DECODER_FLOPS_LATENT)
        coder_ms, theor_coder_ms, eff_coder_gflops, coder_flops_in_px, coder_us_in_px = _calc_stage(
            coder_ms, input_pixels, coder_flops, peak_gflops
        )

        decoder_ms = ae_dec_ms
        output_pixels = cnn_ratio * FRAME_PIXELS
        dec_flops = cnn_ratio * n_blocks * DECODER_FLOPS_LATENT
        dec_ms, theor_dec_ms, eff_dec_gflops, dec_flops_out_px, dec_us_out_px = _calc_stage(
            decoder_ms, output_pixels, dec_flops, peak_gflops
        )

    else:
        ae_enc_ms = _benchmark_callable(encode_fn, dummy_blocks)
        ae_dec_ms = _benchmark_callable(decode_fn, dummy_latent)
        # Coder computes prediction & residuals via encoder + decoder on all blocks
        coder_ms = ae_enc_ms + ae_dec_ms
        input_pixels = FRAME_PIXELS
        coder_flops = n_blocks * FLOPS_INPAINT
        coder_ms, theor_coder_ms, eff_coder_gflops, coder_flops_in_px, coder_us_in_px = _calc_stage(
            coder_ms, input_pixels, coder_flops, peak_gflops
        )

        decoder_ms = cnn_ratio * coder_ms
        dec_flops = cnn_ratio * coder_flops
        output_pixels = int(cnn_ratio * FRAME_PIXELS)
        dec_ms, theor_dec_ms, eff_dec_gflops, dec_flops_out_px, dec_us_out_px = _calc_stage(
            decoder_ms, output_pixels, dec_flops, peak_gflops
        )

    print("=" * REPORT_LINE_WIDTH)
    print(f"CPU Model           : {cpu_name} ({n_cores} logical threads)")
    print(f"Measured FP32 Peak  : {peak_gflops:.2f} GFLOP/s")
    print(f"Mode (inpaint_size) : {inpaint_size} ({FRAME_WIDTH}x{FRAME_HEIGHT}px, {n_blocks} blocks/frame, {input_pixels} in_px | {output_pixels} out_px)")
    print(f"Coder (100.0%)      : {coder_ms:.2f} (theor {theor_coder_ms:.2f}) ms/frame | {coder_us_in_px:.3f} us/in_px | {eff_coder_gflops:.2f} GFLOP/s | {coder_flops_in_px:.1f} FLOPs/in_px")
    print(f"Decoder ({cnn_ratio * PERCENT_SCALE:.1f}%)    : {dec_ms:.2f} (theor {theor_dec_ms:.2f}) ms/frame | {dec_us_out_px:.3f} us/out_px | {eff_dec_gflops:.2f} GFLOP/s | {dec_flops_out_px:.1f} FLOPs/out_px")
    print("=" * REPORT_LINE_WIDTH)


if __name__ == "__main__":
    profile_frame()