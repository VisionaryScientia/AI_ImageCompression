import os
import urllib.request
import cv2 as cv
import numpy as np
import imagecodecs

from evaluate_image import *
from compress import load
from settings import settings
from image_cnn import PureDummyModel
import ssl

KODAK_URL = "http://r0k.us/graphics/kodak/kodak/"


def download_kodak24(target_dir: str = "./images/kodak24", count: int = 10) -> None:
    os.makedirs(target_dir, exist_ok=True)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    urllib.request.install_opener(opener)

    for idx in range(1, count + 1):
        url = f"{KODAK_URL}kodim{idx:02d}.png"
        dst = os.path.join(target_dir, f"kodim{idx:02d}.png")
        if not os.path.exists(dst):
            print(f"Downloading {url} -> {dst} ...")
            urllib.request.urlretrieve(url, dst)


DECSAI_BASE_URL = "https://ccia.ugr.es/cvg/CG/images/base/"


def download_decsai(target_dir: str = "./images/decsai", count: int = 10) -> None:
    os.makedirs(target_dir, exist_ok=True)
    ctx = ssl._create_unverified_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    urllib.request.install_opener(opener)

    for idx in range(1, count + 1):
        url = f"{DECSAI_BASE_URL}{idx}.gif"
        dst = os.path.join(target_dir, f"decsai{idx:02d}.gif")
        if not os.path.exists(dst):
            print(f"Downloading {url} -> {dst} ...")
            urllib.request.urlretrieve(url, dst)


def png_compressed_size(gray_img: np.ndarray) -> int:
    ok, buf = cv.imencode(".png", gray_img, [cv.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return int(len(buf))


def jpegls_compressed_size(gray_img: np.ndarray) -> int:
    # Exact ISO/IEC 14495-1 JPEG-LS lossless encoding (level=0 means near=0 lossless)
    buf = imagecodecs.jpegls_encode(gray_img, level=0)
    return int(len(buf))


def jpeg_matched_psnr(gray_img: np.ndarray, target_bytes: int) -> tuple:
    """
    Finds standard JPEG quality (1..100) whose compressed size is closest to target_bytes,
    and returns (jpeg_cr, jpeg_psnr, used_quality).
    """
    raw_bytes = gray_img.shape[0] * gray_img.shape[1]
    best_diff = float("inf")
    best_res = (1.0, 0.0, 50)

    for q in range(5, 96, 2):
        ok, buf = cv.imencode(".jpg", gray_img, [int(cv.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            continue
        sz = len(buf)
        diff = abs(sz - target_bytes)
        if diff < best_diff:
            best_diff = diff
            rec = cv.imdecode(buf, cv.IMREAD_GRAYSCALE)
            psnr = float(cv.PSNR(gray_img, rec))
            best_res = (raw_bytes / sz, psnr, q)

    return best_res  # (jpeg_cr, jpeg_psnr, q)


def collect_benchmark_data(
    autoencoder,
    image_dirs: list,
    verify_lossless: bool = True, max_files=3
) -> list:
    """
    Runs lossless compression benchmark across folders using prepare_image()
    and parameters directly from settings (supports both inpaint_size > 0 and == 0).
    """
    rows = []
    input_shape = autoencoder.shape
    bs = int(settings.inpaint_size)
    max_dim = getattr(settings, "max_dim", None)
    batch_size = int(getattr(settings, "batch_size", 64))
    med_dummy = PureDummyModel(input_shape=input_shape) if bs > 0 else None

    for folder in image_dirs:
        if not os.path.isdir(folder):
            continue
        files = sorted(
            f for f in os.listdir(folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif"))
        )
        if max_files > 0 and len(files) > max_files:
             files = files[:max_files]
        for fname in files:
            path = os.path.join(folder, fname)
            res = prepare_image(
                image_path=path,
                max_dim=max_dim,
                block_shape=np.array(input_shape),
                inpaint_block_size=bs,
            )
            if res is None:
                continue

            img_tf, shape_tf = res
            img_3d = img_tf.numpy()          # uint8 (H, W, 1)
            img_2d = img_3d[:, :, 0]         # uint8 (H, W)
            h, w = int(shape_tf[0]), int(shape_tf[1])
            raw_bytes = h * w

            # 1. Standard PNG baseline (max compression level 9)
            png_bytes = png_compressed_size(img_2d)
            png_cr = raw_bytes / png_bytes

            # 2. Standardized JPEG-LS baseline (ISO/IEC 14495-1, near=0 lossless)
            jpegls_bytes = jpegls_compressed_size(img_2d)
            jpg_cr = raw_bytes / jpegls_bytes

            if bs > 0:
                # 3a. Pure MED baseline (ablation without neural network)
                diff_med, mask_med, _ = compress_image(med_dummy, img_3d, input_shape, bs)
                med_bytes = len(encode_datadiff(diff_med, mask_med))
                med_cr = raw_bytes / med_bytes
                h_med, cr_h_med = residual_shannon_entropy(diff_med)
                print(f"Entropy   MED: H={h_med:.4f} bpp (CR_lim={cr_h_med:.4f})")

                # 4a. Proposed Hybrid Inpainting Codec (CNN + MED)
                diff, mask, _ = compress_image(autoencoder, img_3d, input_shape, bs)
                our_bytes = len(encode_datadiff(diff, mask))
                our_cr = raw_bytes / our_bytes
                ent_ip = residual_shannon_entropy(diff, mask=mask)
                print(f"Entropy IP-AE: H_all={ent_ip['all'][0]:.4f} bpp (CR_lim={ent_ip['all'][1]:.4f}) | H_cnn={ent_ip['cnn'][0]:.4f} bpp | H_med={ent_ip['med'][0]:.4f} bpp")

                n_blocks = int(mask.size)
                cnn_blocks = int(np.sum(mask > 0))
                cnn_ratio = 100.0 * cnn_blocks / max(1, n_blocks)

                if verify_lossless:
                    restored = restore_image(autoencoder, diff, mask, input_shape, bs)
                    if not np.array_equal(img_3d, restored):
                        raise AssertionError(f"Lossless check failed on {fname}!")
            else:
                # 3b/4b. Pure Latent-Space Lossy Mode (inpaint_size == 0, zeroed residuals)
                med_cr = 0.0
                latent, diff = latent_compress_image(autoencoder, img_3d, input_shape, batch_size)
                encoded_data = encode_latent(latent, diff)
                our_bytes = len(encoded_data)
                our_cr = raw_bytes / our_bytes

                zero_diff = np.zeros_like(diff)
                encoded_data = encode_latent(latent, zero_diff)
                our_bytes = len(encoded_data)
                latent_cr = raw_bytes / our_bytes
                bpp = 8.0 / our_cr

                # Decode latent representation to measure exact Lossy PSNR (dB)
                latent_, _ = decode_latent(encoded_data)
                if verify_lossless and not np.array_equal(latent, latent_):
                    raise AssertionError(f"Latent stream check failed on {fname}!")

                restored_2d = latent_restore_image(autoencoder, latent, zero_diff, input_shape, settings.batch_size)
                psnr_val = float(cv.PSNR(img_2d, restored_2d))
                cnn_ratio = psnr_val  # Store PSNR (dB) in auxiliary metric slot for S=0

                jpg_lossy_cr, jpg_lossy_psnr, jpg_q = jpeg_matched_psnr(img_2d, our_bytes)
                print(
                   f"{fname:16s} | {w}x{h} | bpp={bpp:.3f} | "
                   f"IP-AE: CR={latent_cr:.2f}x, PSNR={psnr_val:.2f} dB | "
                   f"JPEG(q={jpg_q}): CR={jpg_lossy_cr:.2f}x, PSNR={jpg_lossy_psnr:.2f} dB", flush=True)

                h_our, cr_h_our = residual_shannon_entropy(diff)
                print(f"Entropy AE: H={h_our:.4f} bpp (CR_lim={cr_h_our:.4f})")

            gain_vs_png = 100.0 * (our_cr - png_cr) / png_cr if png_cr > 0 else 0.0
            gain_vs_med = 100.0 * (our_cr - med_cr) / med_cr if med_cr > 0 else 0.0
            gain_vs_jpg = 100.0 * (our_cr - jpg_cr) / jpg_cr if jpg_cr > 0 else 0.0

            row = {
                "filename": fname,
                "height": h,
                "width": w,
                "cnn_ratio": cnn_ratio,
                "png_cr": png_cr,
                "jpg_cr": jpg_cr,
                "med_cr": med_cr,
                "our_cr": our_cr,
                "gain_vs_png": gain_vs_png,
                "gain_vs_med": gain_vs_med,
                "gain_vs_jpg": gain_vs_jpg,
            }
            rows.append(row)

            med_str = f"MED={med_cr:.4f} | " if bs > 0 else ""
            med_gain_str = f", {gain_vs_med:+.2f}% vs MED" if bs > 0 else ""
            print(
                f"{fname:16s} | {w}x{h} | "
                f"PNG={png_cr:.4f} | {med_str}JPG-LS={jpg_cr:.4f} | "
                f"IP-AE={our_cr:.4f} (CNN={cnn_ratio:5.1f}%, {gain_vs_png:+.2f}% vs PNG{med_gain_str}, {gain_vs_jpg:+.2f}% vs JPG-LS)",
                flush=True,
            )

    return rows


def save_benchmark_latex(
    rows: list,
    output_path: str = "benchmark_latex.txt",
    caption: str = "Lossless compression ratio (CR) comparison on natural photographic images (Kodak24).",
    label: str = "tab:kodak_cr",
    also_print: bool = True,
) -> None:
    """Formats collected benchmark rows into a summary and a ready-to-paste JTIT LaTeX table, saving to a text file."""
    if not rows:
        print("No benchmark data to format.")
        return

    avg_cnn = float(np.mean([r["cnn_ratio"] for r in rows]))
    avg_png = float(np.mean([r["png_cr"] for r in rows]))
    avg_med = float(np.mean([r["med_cr"] for r in rows]))
    avg_our = float(np.mean([r["our_cr"] for r in rows]))
    avg_jpg = float(np.mean([r["jpg_cr"] for r in rows]))
    avg_gain_jpg = 100.0 * (avg_our - avg_jpg) / avg_jpg if avg_jpg > 0 else 0.0
    avg_gain_png = 100.0 * (avg_our - avg_png) / avg_png if avg_png > 0 else 0.0
    avg_gain_med = 100.0 * (avg_our - avg_med) / avg_med if avg_med > 0 else 0.0
    wins = sum(1 for r in rows if r["our_cr"] > r["png_cr"])

    lines = [
        "=" * 84,
        (
            f"SUMMARY ({len(rows)} images): Wins vs PNG={wins}/{len(rows)} | "
            f"Avg CNN={avg_cnn:.1f}% | PNG={avg_png:.4f} | MED={avg_med:.4f} | JPG-LS={avg_jpg:.4f} | "
            f"IP-AE={avg_our:.4f} ({avg_gain_png:+.2f}% vs PNG, {avg_gain_med:+.2f}% vs MED, {avg_gain_jpg:+.2f}% vs JPG-LS)"
        ),
        "=" * 84,
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lccccc}",
        r"\hline",
        (
            r"\textbf{Image} & \textbf{CNN (\%)} & \textbf{PNG CR} & "
            r"\textbf{Pure MED CR} & \textbf{Proposed CR} & \textbf{Gain vs PNG} \\ "
        ),
        r"\hline",
    ]

    for r in rows:
        safe_name = r["filename"].replace("_", r"\_")
        best_cr = max(r["png_cr"], r["med_cr"], r["jpg_cr"], r["our_cr"])
        p_str = f"\\textbf{{{r['png_cr']:.4f}}}" if r["png_cr"] == best_cr else f"{r['png_cr']:.4f}"
        m_str = f"\\textbf{{{r['med_cr']:.4f}}}" if r["med_cr"] == best_cr else f"{r['med_cr']:.4f}"
        j_str = f"\\textbf{{{r['jpg_cr']:.4f}}}" if r["jpg_cr"] == best_cr else f"{r['jpg_cr']:.4f}"
        o_str = f"\\textbf{{{r['our_cr']:.4f}}}" if r["our_cr"] == best_cr else f"{r['our_cr']:.4f}"
        lines.append(
            f"{safe_name} & {r['cnn_ratio']:.1f}\\% & {p_str} & {m_str} & "
            f"{o_str} & {r['gain_vs_jpg']:+.2f}\\% \\\\"
        )

    lines.extend([
        r"\hline",
        (
            f"\\textbf{{Average}} & \\textbf{{{avg_cnn:.1f}\\%}} & {avg_png:.4f} & "
            f"{avg_med:.4f} & \\textbf{{{avg_our:.4f}}} & \\textbf{{{avg_gain_jpg:+.2f}\\%}} \\\\"
        ),
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])

    report_text = "\n".join(lines) + "\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    if also_print:
        print("\n" + report_text)

max_files=24
valid_ds="./images/validate"
test_ds = "./images/test"
kodak_ds = "./images/kodak24"
download_kodak24(kodak_ds, count=max_files)
decsai_ds = "./images/decsai"
download_decsai(decsai_ds, count=max_files)
verify_lossless=False
autoencoder = load()
rows = collect_benchmark_data(autoencoder, [kodak_ds, decsai_ds], verify_lossless=verify_lossless, max_files=max_files)
save_benchmark_latex(
    rows=rows, output_path="benchmark_latex.txt",
    caption="Lossless compression ratio (CR) comparison on natural photographic images (Kodak24).",
    label="tab:kodak_cr",
    also_print=False
)
