import sys
import os
import tensorflow as tf
import zlib

from image_cnn import make_model, settings
from evaluate_image import \
  restore_image, prepare_image, compress_image, residual_shannon_entropy, \
  restore_image_from_file, latent_compress_image, latent_restore_image, \
  compress_image_to_file, calculate_psnr, KLdiv
from differentiate import *
from image_zlib import encode_latent, encode_datadiff, decode_latent

import laplace

from gilbert_curve import unshuffle_gilbert_blocks

def amplify_residuals_nonlinear(
    residuals: np.ndarray,
    mode: str = "log",
    gamma: float = 0.5,
    percentile: float = 99.5,
) -> np.ndarray:
    """Nonlinear visualization of signed residuals centered at 127."""
    mag = np.abs(residuals)
    scale_ref = float(np.percentile(mag, percentile))
    if scale_ref < 1.e-12:
        scale_ref = float(np.max(mag))
    if scale_ref < 1.e-12:
        return np.full(residuals.shape, 127, dtype=np.uint8)

    norm_mag = np.clip(mag / scale_ref, 0.0, 1.0)
    if mode == "gamma":
        mapped = np.power(norm_mag, gamma)
    elif mode == "log":
        mapped = np.log1p(np.maximum(gamma * mag, 0)) / np.log1p(np.maximum(gamma * scale_ref, 0))
        mapped = np.clip(mapped, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    sign = np.sign(residuals)
    vis = 127.0 + 127.0 * sign * mapped
    return np.clip(np.rint(vis), 0, 255).astype(np.uint8)


def load():
    autoencoder = make_model(settings)
    autoencoder.load_weights(settings.input_size, settings.inpaint_size, inference_only=True)
    autoencoder.build((settings.batch_size,) + autoencoder.shape)
    return autoencoder

data_path = "./images"

if len( sys.argv ) < 4:
    if __name__ == "__main__":
       print( "Synopsis: (-c|-d|-t|-v) <input file|folder> <output folder>")
else:
    autoencoder = load()
    autoencoder.summary()
    input_shape = autoencoder.shape
    mode, data_path, out_path = sys.argv[1:4]
    if os.path.isdir(data_path):
        print ("Input folder found", data_path)
        single_file_mode = False
    elif not os.path.exists(data_path):
        print ("Input file or folder not found", data_path)
        exit(-1)
    else:
        single_file_mode = True

    if not os.path.exists(out_path):
        os.makedirs(out_path)
    if not os.path.isdir(out_path):
        print ("Cannot create output folder " + out_path)
        exit(-1)

    if settings.inpaint_size > 0:
        print("Inpaint mode", settings.inpaint_size)
    else:
        print("Latent mode")

    if mode in ("-c", "-C", "--compress"): # compress mode
        print("compress")
        if single_file_mode:
            files = tf.constant([data_path])
        else:
            files = tf.data.Dataset.list_files([os.path.join(data_path,"*.jpg"),
                                       os.path.join(data_path,"*.png"),
                                       os.path.join(data_path,"*.gif")], shuffle=False)
        for image_path in files:
            base = os.path.basename(image_path.numpy().decode())
            print(base)
            image, _ = prepare_image(image_path, settings.max_dim, input_shape, settings.inpaint_size)
            compress_image_to_file(autoencoder, image, os.path.join(out_path, base + ".bin"), input_shape,
                                    settings.inpaint_size, settings.batch_size, settings.zero_diff)
            data = tf.io.encode_png(image)
            im_size = image.shape[0] * image.shape[1]
            print("png CR", im_size / tf.strings.length(data).numpy())
            tf.io.write_file(os.path.join(out_path, base + ".png"),data)
            gzip_out = zlib.compress(image)
            assert im_size == len(zlib.decompress(gzip_out)), "Wrong gzip size"
            print("gzip CR", im_size / len(gzip_out))
    elif mode in ("-d", "-D", "--decompress"): # uncompress mode
        print("decompress")
        if single_file_mode:
            files = tf.constant([data_path])
        else:
            files = tf.data.Dataset.list_files(os.path.join(data_path,"*.bin"), shuffle=False)
        for compressed_path in files:
            base = os.path.basename(compressed_path.numpy().decode())
            print(base)
            image = restore_image_from_file(autoencoder, compressed_path.numpy(),
              input_shape, settings.inpaint_size, settings.batch_size)
            data = tf.io.encode_png(image)
            base = os.path.basename(compressed_path.numpy().decode())
            tf.io.write_file(os.path.join(out_path, base + "-decompressed.png"), data)
        print("Done")
    elif mode in ("-t", "-T", "-v", "-V"): # test mode
        print("test")
        import cv2 as cv
        import matplotlib.pyplot as plt
        from scipy import stats
        if single_file_mode:
            files = tf.constant([data_path])
        else:
            files = tf.data.Dataset.list_files([os.path.join(data_path,"*.jpg"),
                                        os.path.join(data_path,"*.png"),
                                        os.path.join(data_path,"*.gif")], shuffle=False)
        for image_path in files:
            image, _ = prepare_image(image_path, settings.max_dim, input_shape, settings.inpaint_size)
            if image is None:
                continue
            base = os.path.basename(image_path.numpy().decode())
            h, w = tf.shape(image)[:2]
            if settings.inpaint_size > 0:
                diff, mask, ae_output = compress_image(autoencoder, image, input_shape,
                    settings.inpaint_size, debug=True)
                encoded_data = encode_datadiff(diff, mask)
                cr = h*w/len(encoded_data)
                restored = restore_image(autoencoder, diff, mask, input_shape, settings.inpaint_size)
                diff, mask = unshuffle_gilbert_blocks(diff, mask, (h, w), (settings.inpaint_size, settings.inpaint_size))
                h = residual_shannon_entropy(diff, mask)
                print("Entropy: ", h)
                cv.imwrite(os.path.join(out_path, base + "-restored_latent.png"), ae_output)
            else:
                latent, diff = latent_compress_image(autoencoder, image, input_shape, settings.batch_size)
                mask = np.zeros((h//input_shape[0], w//input_shape[1]),np.uint8)
                encoded_data = encode_latent(latent, diff)
                latent_, diff_ = decode_latent(encoded_data)
                assert (latent == latent_).all()
                assert np.array_equal(diff_.reshape(diff.shape), diff)
                cr = h*w/len(encoded_data)
                bad_d_var_sum = 0.0
                good_d_var_sum = 0.0
                bad_i_var_sum = 0.0
                for y in range(0, h, input_shape[0]):
                   for x in range(0, w, input_shape[1]):
                       diff_block = diff[y:y + input_shape[0], x:x + input_shape[1]]
                       diff_var = tf.math.reduce_variance(tf.constant(diff_block, float))
                       image_block = image[y:y + input_shape[0], x:x + input_shape[1]]
                       image_var = tf.math.reduce_variance(tf.cast(image_block, float))
                       if image_var > diff_var:
                          good_d_var_sum += diff_var
                          mask[y // input_shape[0], x // input_shape[1]] = 1
                       else:
                          bad_d_var_sum += diff_var
                          bad_i_var_sum += image_var
                total_d_var_sum = good_d_var_sum + bad_d_var_sum
                bad_share = bad_d_var_sum / max(total_d_var_sum, 1.e-12)
                var_ratio = bad_d_var_sum / max(bad_i_var_sum, 1.e-12)

                h, cr = residual_shannon_entropy(diff)
                print(f"Entropy AE: H={h:.4f} bpp (CR_lim={cr:.4f})")
                print(
                   f"bad={bad_d_var_sum:.2f} ({bad_share:.1%}), "
                   f"good={good_d_var_sum:.2f} ({1.0 - bad_share:.1%}), "
                   f"bad blocks var(diff)/var(img)={var_ratio:.3f}")
                restored = latent_restore_image(autoencoder, latent, diff, input_shape, settings.batch_size)
                zero_diff = np.zeros_like(diff)
                ae_output = latent_restore_image(autoencoder, latent, zero_diff, input_shape, settings.batch_size)
                cv.imwrite(os.path.join(out_path, base + "-restored_latent.png"), ae_output)

            mask_image_upscaled = cv.resize(mask * 255, (0,0), fx=4, fy=4, interpolation=cv.INTER_NEAREST)
            psnr = calculate_psnr(image, restored)
            print(image_path.numpy().decode(), f"psnr={psnr:.3f}, CR={cr:1.4f}, bpp={8/cr:1.4f} ")
            cv.imwrite(os.path.join(out_path, base + "-compressed.png"), np.clip(diff + 128, 0, 255).astype(np.uint8))
            if mask_image_upscaled is not None:
                cv.imwrite(os.path.join(out_path, base + "-mask.png"), mask_image_upscaled)
                print("Predicted blocks", mask.sum(),
                    "of", mask.shape[0] * mask.shape[1],
                    "ratio", mask.sum() / (mask.shape[0] * mask.shape[1]))

            visualize = sys.argv[1] == "-v" or sys.argv[1] == "-V"
            if visualize:
                plt.close()
                crop_copy = diff[settings.input_size - settings.inpaint_size:,
                    settings.input_size - settings.inpaint_size:, ...]
                data = crop_copy.ravel()
                scale, kl_laplace = laplace.fit_wrapped_laplace_mle(data)
                print(f"Wrapped Laplace KL div: {kl_laplace}, scale {scale:.3f}")
                b1, b2, w, kl_laplace2 = laplace.fit_wrapped_laplace_mixture_em(data)
                print(f"Two-mode Wrapped Laplace mix KL div: {kl_laplace2}, scale ({b1:.3f}, {b2:.3f}, {w:.3f})")
                mu, sigma = stats.norm.fit(data)
                cdf_norm = lambda x: stats.norm.cdf(x, loc=mu, scale=sigma)
                kl_norm, _ = KLdiv(data, cdf_norm)
                print(f"Gaussian KL div: {kl_norm}, sigma {sigma:.3f}")

                x = np.linspace(-128, 128, 256)
                pdf_mix = (1.0 - w) * laplace.wrapped_laplace_pdf(x, scale=b1)\
                          + w * laplace.wrapped_laplace_pdf(x, scale=b2)
                plt.plot(x, pdf_mix, label=f"Wrapped Laplace mix (b1={b1:.2f}, b2={b2:.1f}, w={w:.2f})")
                plt.plot(x, laplace.wrapped_laplace_pdf(x, scale=scale), label="Wrapped Laplace pdf")
                plt.hist(data, bins=60, color='white', edgecolor='black', alpha=0.7, density=True)
                plt.yscale("log", basey=2)
                plt.xlabel('Values')
                plt.ylabel('Frequency')
                plt.title('Histogram of prediction diff')
                plt.savefig(os.path.join(out_path, base + "_fig_" + str(settings.inpaint_size) + ".png"))
                if not mask_image_upscaled is None:
                    cv.imshow("mask", mask_image_upscaled)
                cv.imshow("diff", amplify_residuals_nonlinear(diff))
                cv.imshow("original", np.clip(image, 0, 255).astype(np.uint8))
                cv.imshow("restored", np.clip(restored, 0, 255).astype(np.uint8))
                plt.show()
    else:
        print("Unknown mode switch " + mode)
