import numpy as np
from scipy.optimize import minimize_scalar

_min_scale = 0.5 # if b = 0.5 the nearest bin r = ± 1 gets prob \(e^{-1/0.5} \approx 0.135\)
def fit_laplace_loghist(data: np.ndarray, min_count: int = 15, min_abs_x: float = 2.0, max_abs_x: float = 35.0):
    """
    Fits a visually straight line on a log-scale histogram across the main slope
    (skipping the sharp quantization spike near 0 and sparse noisy tails).
    """
    x = np.asarray(data, dtype=np.float64).ravel()
    loc = float(np.median(x))

    lo = int(np.floor(x.min()))
    hi = int(np.ceil(x.max()))
    edges = np.arange(lo - 0.5, hi + 0.5, 1.0)
    counts, _ = np.histogram(x, bins=edges)
    centers = np.arange(lo, hi + 1, dtype=np.float64)

    abs_dist = np.abs(centers - loc)
    valid = (counts >= min_count) & (abs_dist >= min_abs_x) & (abs_dist <= max_abs_x)

    if np.count_nonzero(valid) < 2:
        mad = float(np.median(np.abs(x - loc)))
        return loc, max(mad / np.log(2.0), _min_scale)

    # Unweighted linear fit in log space matches visual line on log-Y plot
    slope, _ = np.polyfit(abs_dist[valid], np.log(counts[valid].astype(np.float64)), deg=1)

    if slope >= -1e-6:
        mad = float(np.median(np.abs(x - loc)))
        scale = mad / np.log(2.0)
    else:
        scale = -1.0 / slope

    return loc, max(float(scale), _min_scale)


def wrapped_laplace_pdf(
    x: np.ndarray, scale: float, period: float = 256.0, wrap_input: bool = True
) -> np.ndarray:
    """
    Continuous Wrapped Laplace PDF on [-period/2, period/2) (default period=256).
    Safe from overflow for any scale > 0.
    """
    x = np.asarray(x, dtype=np.float64)
    b = max(float(scale), _min_scale)
    inv_b = -1.0 / b
    # Wrap x into [-period/2, period/2)
    xw = (((x + 0.5 * period) % period) - 0.5 * period) if wrap_input else x
    # f_wrap(x) = (1 / (2*b)) * (exp(-|x|/b) + (exp(-(period + x)/b) + exp(-(period - x)/b)) / (1 - exp(-period/b)))
    exp_p = np.exp(period * inv_b)
    denom = max(1.0 - exp_p, 1.e-15)
    wrap_tails = (np.exp((period + xw) * inv_b) + np.exp((period - xw) * inv_b)) / denom
    return (np.exp(np.abs(xw) * inv_b) + wrap_tails) / (2.0 * b)


def wrapped_laplace_pmf(
    r: np.ndarray, scale: float, period: float = 256.0, wrap_input: bool = False
) -> np.ndarray:
    """Discrete Wrapped Laplace PMF on integer ring Z_period (e.g., r in [-128, 127])."""
    pmf = wrapped_laplace_pdf(r, scale=scale, period=period, wrap_input=wrap_input)
    return pmf / np.sum(pmf)


def fit_wrapped_laplace_mle(residuals_i8: np.ndarray) -> tuple:
    """
    Fits scale b of Wrapped Laplace on Z_256 via exact Maximum Likelihood (MLE)
    over the 256-bin residual histogram. Returns (best_scale_b, kl_divergence).
    """
    flat = np.asarray(residuals_i8, dtype=np.int16).ravel()
    period = int(256)
    counts = np.bincount(flat + period//2, minlength=period).astype(np.float64)
    p_emp = counts / np.sum(counts)
    nz = p_emp > 0
    r = np.arange(-period//2, period//2, dtype=np.float64)

    def neg_log_likelihood(log_b: float) -> float:
        pmf = wrapped_laplace_pmf(r, np.exp(log_b), period=period)
        return -float(np.sum(p_emp[nz] * np.log(np.maximum(pmf[nz], 1.e-15))))

    # Search b in [0.1, 200.0] in log-space for uniform relative precision
    res = minimize_scalar(neg_log_likelihood, bounds=(np.log(_min_scale), np.log(period/2)), method="bounded")
    best_b = float(np.exp(res.x))

    best_pmf = wrapped_laplace_pmf(r, best_b, period=period)
    kl_div = float(np.sum(p_emp[nz] * np.log(p_emp[nz] / np.maximum(best_pmf[nz], 1.e-15))))
    return best_b, kl_div


def fit_wrapped_laplace_mixture_em(residuals_i8: np.ndarray, n_iters: int = 40):
    """
    Fits a 2-component Wrapped Laplace mixture on Z_256 via histogram EM:
      p(r) = (1 - w) * WrappedLaplace(r; b1) + w * WrappedLaplace(r; b2)
    Returns (b1, b2, w, kl_div) where b1 <= b2.
    """
    flat = np.asarray(residuals_i8, dtype=np.int16).ravel()
    period = int(256)
    counts = np.bincount(flat + period//2, minlength=period).astype(np.float64)
    p_emp = counts / np.sum(counts)
    nz = p_emp > 0
    r = np.arange(-period//2, period//2, dtype=np.float64)
    abs_r = np.abs(r)

    # Initialize narrow core (b1) and wide edge-outlier component (b2)
    b1, b2, w = 3.0, 45.0, 0.05

    for _ in range(n_iters):
        p1 = wrapped_laplace_pmf(r, b1)
        p2 = wrapped_laplace_pmf(r, b2)
        mix = np.maximum((1.0 - w) * p1 + w * p2, 1e-15)

        # E-step: posterior responsibility of component 2 for each bin r in [-128, 127]
        gamma2 = (w * p2) / mix
        gamma1 = 1.0 - gamma2

        # M-step: update mixing weight w and scales b1, b2
        w1_sum = np.sum(p_emp * gamma1)
        w2_sum = np.sum(p_emp * gamma2)
        w = float(np.clip(w2_sum, 1e-4, 1.0 - 1e-4))

        b1 = max(float(np.sum(p_emp * gamma1 * abs_r) / max(w1_sum, 1e-12)), _min_scale)
        b2 = max(float(np.sum(p_emp * gamma2 * abs_r) / max(w2_sum, 1e-12)), _min_scale)

    if b1 > b2:
        b1, b2, w = b2, b1, 1.0 - w

    p_fit = (1.0 - w) * wrapped_laplace_pmf(r, b1) + w * wrapped_laplace_pmf(r, b2)
    nz = p_emp > 0
    kl_div = float(np.sum(p_emp[nz] * np.log(p_emp[nz] / np.maximum(p_fit[nz], 1e-15))))
    return b1, b2, w, kl_div
