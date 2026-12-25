import numpy as np
import math


class BitWriter:
    """Helper to write bits sequentially into a compact byte buffer."""

    def __init__(self):
        self.buffer = bytearray()
        self.current_byte = np.int64(0)
        self.bit_count = 0

    def write_bits(self, val: int, num_bits: int):
        #assert num_bits <= 32
        #assert val >= 0
        if num_bits <= 0:
            return

        self.current_byte = (val << self.bit_count) | self.current_byte
        #assert self.current_byte >= 0
        self.bit_count += num_bits

        while self.bit_count >= 8:
            self.buffer.append(self.current_byte & 0xFF)
            self.current_byte >>= 8
            self.bit_count -= 8

    def flush(self) -> tuple:
        total_bits = len(self.buffer) * 8 + self.bit_count
        if self.bit_count > 0:
            padding_bits = 8 - self.bit_count
            self.write_bits(0, padding_bits)

        return bytes(self.buffer), total_bits


class BitReader:
    """High-performance bit reader using a 32-bit integer buffer (Little-Endian / LSB first)."""

    def __init__(self, data: bytes):
        self.data = data
        self.byte_idx = 0
        self.bit_buffer = 0
        self.bits_left = 0
        self.length = len(data)

    def has_bits(self) -> bool:
        """Returns True if there are bits left in the buffer or unread bytes in data."""
        return self.bits_left > 0 or self.byte_idx < self.length

    def read_bits(self, num_bits: int) -> int:
        """Reads a fixed number of bits from the lower part of the buffer."""
        if num_bits == 0:
            return 0

        while self.bits_left < num_bits:
            if self.byte_idx >= self.length:
                raise IndexError("End of bit stream reached.")
            self.bit_buffer |= self.data[self.byte_idx] << self.bits_left
            self.bits_left += 8
            self.byte_idx += 1

        # Extract the lowest bits
        val = self.bit_buffer & ((1 << num_bits) - 1)
        self.bit_buffer >>= num_bits
        self.bits_left -= num_bits
        return val

    def count_zeros(self) -> int:
        """Reads unary code (q zeros followed by '1') instantly in Little-Endian."""
        q = 0
        while self.has_bits():
            if self.bits_left > 0:
                mask = (1 << self.bits_left) - 1
                valid_bits = self.bit_buffer & mask

                if valid_bits != 0:
                    lowest_bit = int(valid_bits & -valid_bits)
                    leading_zeros = lowest_bit.bit_length() - 1
                    q += leading_zeros

                    consumed = leading_zeros + 1
                    self.bit_buffer >>= consumed
                    self.bits_left -= consumed
                    return q

                q += self.bits_left
                self.bits_left = 0
                self.bit_buffer = 0

            bytes_to_read = min(4, self.length - self.byte_idx)
            self.bit_buffer = int.from_bytes(self.data[self.byte_idx: self.byte_idx + bytes_to_read], byteorder='little')
            self.bits_left = bytes_to_read * 8
            self.byte_idx += bytes_to_read

        return -1


class GolombRiceCodec:
    """
    Golomb-Rice entropy coder/decoder with built-in support for
    both one-sided (unsigned) and two-sided (signed +/-) data streams.
    """
    name = "GolombRiceCodec"

    def __init__(self, max_k: int = 15):
        self.max_k = max_k
        self.k_init = 0

    @staticmethod
    def estimate_golomb_k(unsigned_vals, max_k=8):
        """Estimates Exp-Golomb order k from unsigned values using ln(2) scaling."""
        if unsigned_vals.size == 0:
            return 0
        mean_val = float(np.mean(unsigned_vals))
        init_scale = mean_val * 0.693147
        if init_scale <= 1.0:
            return 0
        return min(int(math.log2(init_scale) + 0.5), max_k)

    @staticmethod
    def estimate_two_mode_golomb_k(z_stream: np.ndarray, max_k=8) -> tuple:
        """
        Finds optimal (k1, k2, x_star) on ZigZag-folded unsigned residuals z in [0, 255]
        by minimizing exact total bit length (1-bit branch flag + shifted Golomb-Rice code).
        """
        counts = np.bincount(z_stream, minlength=256).astype(np.float64)
        z_vals = np.arange(256, dtype=np.int32)

        best_bits = np.inf
        best_params = (1, 3, 2)

        # Search threshold x_star in [0..31] and orders 0 <= k1 < k2 <= 7
        for x_star in range(0, 32):
            mask_low = z_vals <= x_star
            cnt_low = counts[mask_low]
            z_low = z_vals[mask_low]

            cnt_high = counts[~mask_low]
            z_high_shifted = z_vals[~mask_low] - x_star - 1

            # Exact bit length for k1 on [0..x_star]: 1 (flag) + (z >> k1) + 1 (stop bit) + k1
            k1_costs = [
                np.sum(cnt_low * (2 + k1 + (z_low >> k1))) for k1 in range(0, 7)
            ]
            k1_best = int(np.argmin(k1_costs))
            bits_low = k1_costs[k1_best]

            if np.sum(cnt_high) == 0:
                total_bits = bits_low
                k2_best = k1_best + 1
            else:
                k2_costs = [
                    np.sum(cnt_high * (2 + k2 + (z_high_shifted >> k2)))
                    for k2 in range(k1_best + 1, 8)
                ]
                rel_idx = int(np.argmin(k2_costs))
                k2_best = k1_best + 1 + rel_idx
                bits_high = k2_costs[rel_idx]
                total_bits = bits_low + bits_high

            if total_bits < best_bits:
                best_bits = total_bits
                best_params = (k1_best, k2_best, x_star)

        return best_params  # (k1, k2, x_star)

    @staticmethod
    def signed_to_unsigned(arr: np.ndarray) -> np.ndarray:
        """
        Zigzag representation
        Interleaves signed integers into non-negative integers:
        0 -> 0
        -1 -> 1, 1 -> 2
        -2 -> 3, 2 -> 4, etc.
        """
        arr = np.asarray(arr, dtype=np.int32)
        return np.where(arr >= 0, 2 * arr, -2 * arr - 1)

    @staticmethod
    def unsigned_to_signed(arr: np.ndarray, dtype=np.int32) -> np.ndarray:
        """Reverses the interleaving back to signed integers."""
        arr = np.asarray(arr, dtype=np.int32)
        is_even = (arr % 2) == 0
        return np.where(is_even, arr // 2, -(arr + 1) // 2).astype(dtype)

    def encode_stream(self, values, k: int = -1, signed: bool = True) -> tuple:
        """
        Packs integers into a Golomb-Rice bit stream.

        Args:
            values: Input data (signed or unsigned).
            M: Rice parameter (chunk size 2^M).
            signed: If True, encodes +/- values by interleaving them into non-negative range.
        """
        if signed:
            unsigned_vals = self.signed_to_unsigned(values)
        else:
            unsigned_vals = values

        if k < 0:
            k = GolombRiceCodec.estimate_golomb_k(unsigned_vals)
        self.k_init = k
        divisor = 1 << k

        q_vals = unsigned_vals >> k  # Quotient
        r_vals = unsigned_vals & (divisor - 1)  # Remainder

        writer = BitWriter()
        # Unary encoding of quotient q: q zeros followed by '1'
        for q,r in zip(q_vals,r_vals):
            while q >= 23:
                # Write 31 zeros (we write 0 with length 31)
                writer.write_bits(0, 23)
                q -= 23
            writer.write_bits(1<<q, q+1)
            # Fixed-length binary encoding of remainder r
            writer.write_bits(r, k)

        return writer.flush()

    @classmethod
    def decode_stream(cls, encoded_bytes: bytes, k: int, res_dtype=np.int16) -> np.ndarray:
        """
        Unpacks and decodes a Golomb-Rice bit stream back into integers
        dynamically until the end of the buffer is reached.
        """
        assert k>=0
        reader = BitReader(encoded_bytes)
        unsigned_vals = []
        while True:
            q = reader.count_zeros()
            if q == -1:
                break
            r = reader.read_bits(k)
            # Reconstruct value: val = q * 2^M + r
            val = (q << k) + r
            unsigned_vals.append(val)

        if np.issubdtype(res_dtype, np.signedinteger):
            return cls.unsigned_to_signed(unsigned_vals, res_dtype)
        return np.array(unsigned_vals, dtype=res_dtype)


class ExpGolombCodec:
    """
    Order-k Exponential-Golomb entropy codec with optional EMA-based
    dynamic adaptation (`dynamic=True`) or static parameter `k` (`dynamic=False`).
    """
    name = "ExpGolombCodec"

    def __init__(self, dynamic: bool = False, alpha: float = 0.0625, max_k: int = 15):
        self.dynamic = bool(dynamic)
        self.alpha = float(alpha)
        self.s = np.rint(-np.log2(self.alpha)) #Rice scaling
        self.max_k = int(max_k)
        self.ema = 0.0
        self.k_init = 0

    @property
    def _next_k(self):
        if self.ema <= 1.0:
            return 0
        return min(int(math.log2(self.ema) + 0.5), self.max_k)

    @staticmethod
    def _write_exp_golomb(writer, v_int: int, k: int):
        q = v_int >> k
        r = v_int & ((1 << k) - 1) if k > 0 else 0

        code_num = int(q) + 1
        prefix_len = code_num.bit_length() - 1

        rem_prefix = prefix_len
        while rem_prefix >= 23:
            writer.write_bits(0, 23)
            rem_prefix -= 23
        if rem_prefix > 0:
            writer.write_bits(0, rem_prefix)

        writer.write_bits(1, 1)

        if prefix_len > 0:
            suffix = code_num - (1 << prefix_len)
            writer.write_bits(suffix, prefix_len)

        if k > 0:
            writer.write_bits(r, k)

    def encode_stream(self, values, k: int = -1, signed: bool = True):
        if signed:
            unsigned_vals = GolombRiceCodec.signed_to_unsigned(values)
        else:
            unsigned_vals = np.asarray(values)

        if k < 0:
            k = GolombRiceCodec.estimate_golomb_k(unsigned_vals, self.max_k)

        self.ema = float(1 << k) if k > 0 else 0.0
        assert k == self._next_k
        self.k_init=k
        writer = BitWriter()

        if self.dynamic:
            for v in unsigned_vals:
                k = self._next_k
                self._write_exp_golomb(writer, v, k)
                self.ema = (1.0 - self.alpha) * self.ema + self.alpha * v
        else:
            for v in unsigned_vals:
                self._write_exp_golomb(writer, v, k)

        return writer.flush()

    def decode_stream(self, encoded_bytes: bytes, k: int, res_dtype=np.int16) -> np.ndarray:

        if self.dynamic:
            self.ema = float(1 << k) if k > 0 else 0.0

        reader = BitReader(encoded_bytes)
        unsigned_vals = []
        cur_k = self._next_k

        while True:
            prefix_len = reader.count_zeros()
            if prefix_len == -1:
                break

            suffix = reader.read_bits(prefix_len) if prefix_len > 0 else 0
            code_num = (1 << prefix_len) + suffix
            q = code_num - 1

            r = reader.read_bits(cur_k) if cur_k > 0 else 0
            val = (q << cur_k) + r
            unsigned_vals.append(val)

            if self.dynamic:
                self.ema = (1.0 - self.alpha) * self.ema + self.alpha * val
                cur_k = self._next_k

        if np.issubdtype(res_dtype, np.signedinteger):
            return GolombRiceCodec.unsigned_to_signed(unsigned_vals, res_dtype)
        return np.array(unsigned_vals, dtype=res_dtype)


class _GolombRiceDynamicCodec:
    """
    Golomb-Rice entropy coder/decoder with EMA-based parameter adaptation
    for signed and unsigned integer streams.
    """
    name = "GolombRiceDynamicCodec_single_mode"

    def __init__(self, alpha=0.1, max_k=15):
        self.alpha = alpha
        self.max_k = max_k
        self.s = int(np.rint(-np.log2(alpha)))    # Rice scaling
        self.ema = 0
        self.k_init = 0

    @property
    def _next_k(self):
        if self.ema <= 1:
            return 0
        k = 0
        N = 1 << self.s
        while (N << k) < self.ema:
            k += 1
        return min(k, self.max_k)

    def _update_k(self, v):
        """ Rice's update os scaled average"""
        decay = (self.ema + (1 << (self.s - 1))) >> self.s if self.s > 0 else self.ema
        self.ema = max(0, self.ema - decay + v)

    def encode_stream(self, values, k=-1, signed=True):
        """
        Packs integers into a Golomb-Rice adaptive bit stream.
        If k < 0, estimates initial k from the mean of unsigned values.
        """
        if signed:
            unsigned_vals = GolombRiceCodec.signed_to_unsigned(values)
        else:
            unsigned_vals = values

        if k < 0:
            k = int(GolombRiceCodec.estimate_golomb_k(unsigned_vals, self.max_k))

        self.ema = ((1 << k) if k > 0 else 0) << self.s
        assert k == self._next_k
        self.k_init=k

        writer = BitWriter()
        for v in unsigned_vals:
            v_int = int(v)
            cur_k = self._next_k
            q = v_int >> cur_k
            r = v_int & ((1 << cur_k) - 1) if cur_k > 0 else 0

            while q >= 23:
                writer.write_bits(0, 23)
                q -= 23
            writer.write_bits(1 << q, q + 1)
            if cur_k > 0:
                writer.write_bits(r, cur_k)

            self._update_k(v_int)

        return writer.flush()

    def decode_stream(self, encoded_bytes, k, res_dtype=np.int16):
        """
        Unpacks and decodes a Golomb-Rice bit stream back into integers
        dynamically until the end of the buffer is reached.
        """
        self.ema = ((1 << k) if k > 0 else 0) << self.s

        reader = BitReader(encoded_bytes)
        unsigned_vals = []
        while True:
            q = reader.count_zeros()
            if q == -1:
                break
            cur_k = self._next_k
            r = reader.read_bits(cur_k) if cur_k > 0 else 0
            v = (q << cur_k) + r
            unsigned_vals.append(v)
            self._update_k(v)

        if np.issubdtype(res_dtype, np.signedinteger):
            return GolombRiceCodec.unsigned_to_signed(unsigned_vals, res_dtype)
        return np.array(unsigned_vals, dtype=res_dtype)


class SignBalancer:
    """
    Balances sign asymmetry using coin-flip deviation weighted by mean bit length.
    """

    def __init__(self, z_thresh: float = 2.0, min_nonzero: int = 32):
        self.z_sq = z_thresh * z_thresh          # squared deviation threshold from p = 0.5
        self.min_nonzero = min_nonzero           # minimum non-zero samples before testing
        self.flip_sign = False                   # whether sign inversion is currently active
        self.pos_num = 0                         # count of positive values (> 0)
        self.nonzero_num = 0                     # total non-zero signed values (!= 0)
        self.bits_sum = 0                        # cumulative encoded bit length over current window

    def init(self):
        self.flip_sign = False
        self.pos_num = 0
        self.nonzero_num = 0
        self.bits_sum = 0

    def to_unsigned(self, val: int) -> int:
        adj = -val if self.flip_sign else val
        return (2 * adj) if adj >= 0 else (-2 * adj - 1)

    def to_signed(self, u_val: int) -> int:
        adj = (u_val // 2) if (u_val % 2 == 0) else (-(u_val + 1) // 2)
        return -adj if self.flip_sign else adj

    def update_sign_stat(self, val: int, bits: int) -> None:
        if val == 0:
            return
        self.nonzero_num += 1
        if val > 0:
            self.pos_num += 1
        self.bits_sum += bits

        if self.nonzero_num >= self.min_nonzero:
            # Deviation from a fair coin (p = 0.5): |pos - neg| = |2 * pos - nonzero|
            coin_diff = int(2 * self.pos_num - self.nonzero_num)
            # Mean bit cost per non-zero symbol is bits_sum / nonzero_num.
            # Multiplying (coin_diff^2) by (bits_sum / nonzero_num) >= z_sq * nonzero_num
            # clears denominators and avoids square roots:
            # coin_diff^2 * bits_sum >= z_sq * nonzero_num^2
            lhs = (1. * coin_diff * coin_diff) * self.bits_sum
            rhs = self.z_sq * (self.nonzero_num * self.nonzero_num)

            if lhs >= rhs:
                self.flip_sign = not self.flip_sign
                self.pos_num = 0
                self.nonzero_num = 0
                self.bits_sum = 0


class SingleModeTracker:
    """Standard single-EMA Golomb-Rice parameter tracker."""
    def __init__(self, alpha=0.1, max_k=7):
        self.alpha = alpha
        self.max_k = max_k
        self.s = int(np.rint(-np.log2(alpha)))
        self.ema = 0
        self.k_init = 0

    def _k_from_ema(self, ema_val):
        if ema_val <= 1:
            return 0
        k = 0
        n_scale = 1 << self.s
        while (n_scale << k) < ema_val:
            k += 1
        return min(k, self.max_k)

    def _ema_step(self, ema_val, v):
        decay = (ema_val + (1 << (self.s - 1))) >> self.s if self.s > 0 else ema_val
        return max(0, ema_val - decay + v)

    def init_k(self, k, values=None):
        if k < 0:
            if values is None:
                raise ValueError("values must be provided when k < 0")
            k = int(GolombRiceCodec.estimate_golomb_k(np.abs(values), self.max_k))
        k = min(max(0, int(k)), self.max_k)
        self.ema = ((1 << k) if k > 0 else 0) << self.s
        self.k_init = k
        return self.k_init

    def next_k(self):
        return self._k_from_ema(self.ema)

    def update_k(self, v_int):
        self.ema = self._ema_step(self.ema, v_int)


class TwoModeTracker(SingleModeTracker):
    """
    Fast causal two-mode tracker for Wrapped Laplace mixtures.
    Caches (k1, k2, x_star) and next cur_k once per pixel.
    """
    def __init__(self, alpha=0.1, max_k=7):
        super().__init__(alpha=alpha, max_k=min(max_k, 15))
        self.ema1 = 0
        self.ema2 = 0
        self.local_ema = 0
        self.cur_k = 0
        self.k1 = 0
        self.k2 = 2
        self.x_star = 3
        self.k_init = 0x13

    def _k_from_ema(self, ema_val):
        if ema_val <= (1 << self.s):
            return 0
        k = int(ema_val - 1).bit_length() - self.s
        return k if k < self.max_k else self.max_k

    def _sync_params(self):
        k1 = self._k_from_ema(self.ema1)
        k2 = self._k_from_ema(self.ema2)
        if k2 <= k1:
            k2 = k1 + 1 if k1 < self.max_k else self.max_k
        x_star = ((k2 - k1 + 1) << k1) - 1
        self.k1 = k1
        self.k2 = k2
        self.x_star = x_star if x_star > 0 else 1
        self.cur_k = k2 if (self.local_ema >> self.s) > x_star else k1

    def init_k(self, k, values=None):
        k = int(k)
        if k < 0:
            abs_v = np.abs(values)
            k1 = int(GolombRiceCodec.estimate_golomb_k(abs_v, self.max_k))
            x0 = max(0, (3 << k1) - 1)
            tail_vals = abs_v[abs_v > x0]
            k2 = int(GolombRiceCodec.estimate_golomb_k(tail_vals, self.max_k)) if len(tail_vals) > 0 else k1 + 2
        else:
            k1, k2 = (k >> 4) & 0x0F, k & 0x0F

        k1 = min(max(0, k1), self.max_k)
        k2 = min(max(k1 + 1, k2), self.max_k)
        self.ema1 = ((1 << k1) if k1 > 0 else 0) << self.s
        self.ema2 = (1 << k2) << self.s
        self.local_ema = self.ema1
        self._sync_params()
        self.k_init = (k1 << 4) | (k2 & 0x0F)
        return self.k_init

    def next_k(self):
        return self.cur_k

    def update_k(self, v_int):
        s = self.s
        scale = 1 << s
        half_scale = scale >> 1
        decay_bias = 1 << (s - 1) if s > 0 else 0

        gamma2 = (v_int * half_scale) // self.x_star
        if gamma2 > scale:
            gamma2 = scale
        gamma1 = scale - gamma2

        e1 = self.ema1 - ((self.ema1 + decay_bias) >> s) + ((gamma1 * v_int) >> s)
        e2 = self.ema2 - ((self.ema2 + decay_bias) >> s) + ((gamma2 * v_int) >> s)
        el = self.local_ema - ((self.local_ema + decay_bias) >> s) + (v_int << s)

        self.ema1 = e1 if e1 > 0 else 0
        self.ema2 = e2 if e2 > 0 else 0
        self.local_ema = el if el > 0 else 0
        self._sync_params()


class ThreeModeLaplaceTracker(SingleModeTracker):
    """
    Hierarchical three-mode causal tracker for Wrapped Laplace mixtures (8-bit k_init: 1-3-4 layout):
      1) Split total probability into Body (1 - g2) and Heavy Tail (g2) at x_star2.
      2) Split Body probability into Zero-Peak (g0) and Main Slope (g1) at x_star1.
    """
    def __init__(self, alpha=0.1, max_k=7):
        super().__init__(alpha=alpha, max_k=min(max_k, 15))
        self.ema0 = 0
        self.ema1 = 0
        self.ema2 = 0
        self.local_ema = 0
        self.cur_k = 0
        self.k0 = 0
        self.k1 = 2
        self.k2 = 6
        self.x_star1 = 1
        self.x_star2 = 11
        self.k_init = (0 << 7) | (2 << 4) | 6  # 0x26

    def _k_from_ema(self, ema_val):
        if ema_val <= (1 << self.s):
            return 0
        k = int(ema_val - 1).bit_length() - self.s
        return k if k < self.max_k else self.max_k

    def _sync_params(self):
        k0 = min(1, self._k_from_ema(self.ema0))
        k1 = min(7, self._k_from_ema(self.ema1))
        k2 = self._k_from_ema(self.ema2)

        # Enforce strict ordering: k0 < k1 < k2
        if k1 <= k0:
            k1 = min(7, k0 + 1)
        if k2 <= k1:
            k2 = k1 + 1 if k1 < self.max_k else self.max_k

        x_star1 = ((k1 - k0 + 1) << k0) - 1
        x_star2 = ((k2 - k1 + 1) << k1) - 1

        self.k0, self.k1, self.k2 = k0, k1, k2
        self.x_star1 = x_star1 if x_star1 > 0 else 1
        self.x_star2 = x_star2 if x_star2 > 0 else 2

        loc = self.local_ema >> self.s
        if loc <= self.x_star1:
            self.cur_k = k0
        elif loc <= self.x_star2:
            self.cur_k = k1
        else:
            self.cur_k = k2

    def init_k(self, k, values=None):
        k = int(k)
        max_k1 = min(7, self.max_k)
        if k < 0:
            abs_v = np.abs(values)
            # Preliminary split into Body vs Tail
            k_base = int(GolombRiceCodec.estimate_golomb_k(abs_v, max_k1))
            x0 = max(1, (3 << k_base) - 1)
            body_vals = abs_v[abs_v <= x0]
            tail_vals = abs_v[abs_v > x0]

            k0 = 0
            k1 = int(GolombRiceCodec.estimate_golomb_k(body_vals, max_k1)) if len(body_vals) > 0 else 1
            k1 = min(max(1, k1), max_k1)
            k2 = int(GolombRiceCodec.estimate_golomb_k(tail_vals, self.max_k)) if len(tail_vals) > 0 else k1 + 2
        else:
            # Unpack 8-bit k_init using 1-3-4 bit layout
            k0 = (k >> 7) & 0x01
            k1 = (k >> 4) & 0x07
            k2 = k & 0x0F

        k0 = min(max(0, k0), 1)
        k1 = min(max(k0 + 1, k1), max_k1)
        k2 = min(max(k1 + 1, k2), self.max_k)

        self.ema0 = ((1 << k0) if k0 > 0 else 0) << self.s
        self.ema1 = (1 << k1) << self.s
        self.ema2 = (1 << k2) << self.s
        self.local_ema = self.ema1
        self._sync_params()
        self.k_init = (k0 << 7) | ((k1 & 0x07) << 4) | (k2 & 0x0F)
        return self.k_init

    def next_k(self):
        return self.cur_k

    def update_k(self, v_int):
        s = self.s
        scale = 1 << s
        half_scale = scale >> 1
        decay_bias = 1 << (s - 1) if s > 0 else 0

        # Step 1: Split total probability into Tail (g2) and Body (g_body) at x_star2
        g2 = (v_int * half_scale) // self.x_star2
        if g2 > scale:
            g2 = scale
        g_body = scale - g2

        # Step 2: Split Body probability into Mode 0 (g0) and Mode 1 (g1) at x_star1
        p1 = (v_int * half_scale) // self.x_star1
        if p1 > scale:
            p1 = scale
        g1 = (g_body * p1) >> s
        g0 = g_body - g1

        # Standard TwoModeTracker EMA updates (local_ema keeps standard shift s)
        e0 = self.ema0 - ((self.ema0 + decay_bias) >> s) + ((g0 * v_int) >> s)
        e1 = self.ema1 - ((self.ema1 + decay_bias) >> s) + ((g1 * v_int) >> s)
        e2 = self.ema2 - ((self.ema2 + decay_bias) >> s) + ((g2 * v_int) >> s)
        el = self.local_ema - ((self.local_ema + decay_bias) >> s) + (v_int << s)

        self.ema0 = e0 if e0 > 0 else 0
        self.ema1 = e1 if e1 > 0 else 0
        self.ema2 = e2 if e2 > 0 else 0
        self.local_ema = el if el > 0 else 0
        self._sync_params()


class GolombRiceDynamicCodec(SignBalancer):
    """
    Golomb-Rice entropy coder/decoder delegating parameter adaptation
    (init_k, next_k, update_k) to an interchangeable tracker strategy.
    """

    def __init__(self, alpha=0.1, max_k=7, tracker=None):
        super().__init__()
        self.tracker = tracker if tracker is not None else SingleModeTracker(alpha=alpha, max_k=max_k)
        self.name = "GolombRiceDynamicCodec" + "_" + self.tracker.__class__.__name__
    @property
    def k_init(self):
        return self.tracker.k_init

    def encode_stream(self, values, k=-1, signed=True):
        self.init()
        self.tracker.init_k(k, values=values)

        writer = BitWriter()
        for v in values:
            v_int = self.to_unsigned(v) if signed else int(v)
            cur_k = self.tracker.next_k()
            q = v_int >> cur_k
            r = v_int & ((1 << cur_k) - 1) if cur_k > 0 else 0
            self.update_sign_stat(v, q + cur_k)
            self.tracker.update_k(v_int)

            while q >= 23:
                writer.write_bits(0, 23)
                q -= 23
            writer.write_bits(1 << q, q + 1)
            if cur_k > 0:
                writer.write_bits(r, cur_k)

        return writer.flush()

    def decode_stream(self, encoded_bytes, k, res_dtype=np.int16):
        self.init()
        self.tracker.init_k(k)

        reader = BitReader(encoded_bytes)
        unsigned_vals = []
        signed = np.issubdtype(res_dtype, np.signedinteger)

        while True:
            q = reader.count_zeros()
            if q == -1:
                break
            cur_k = self.tracker.next_k()
            r = reader.read_bits(cur_k) if cur_k > 0 else 0
            v = (q << cur_k) + r
            self.tracker.update_k(v)

            if signed:
                v = self.to_signed(v)
                self.update_sign_stat(v, q + cur_k)
            unsigned_vals.append(v)

        return np.array(unsigned_vals, dtype=res_dtype)


class GolombRiceHierarchyCodec:
    """
    Golomb-Rice entropy coder/decoder with EMA-based parameter adaptation
    and hierarchical quotient split (short unary + two remainders).
    """
    name = "GolombRiceHierarchyCodec"

    def __init__(self, alpha=0.05, max_k=15):
        self.alpha = alpha
        self.max_k = max_k
        self.ema = 0.0
        self.ema_q = 0.0
        self.k_init = 0

    @property
    def _next_k(self):
        if self.ema <= 1.0:
            return 0
        return min(int(math.log2(self.ema) + 0.5), self.max_k)

    @property
    def _next_q(self):
        if self.q_ema <= 1.0:
            return 0
        return min(int(math.log2(self.q_ema) + 0.5), self.max_k)

    def encode_stream(self, values, k=-1, signed=True):
        """
        Packs integers into a Golomb-Rice adaptive bit stream using a short
        unary prefix and two remainders (quotient remainder + low bits remainder).
        """
        if signed:
            unsigned_vals = GolombRiceCodec.signed_to_unsigned(values)
        else:
            unsigned_vals = values

        if k < 0:
            mean_abs = np.mean(unsigned_vals)
            init_ema = mean_abs * 0.693147
            k = max(0, min(int(math.log2(init_ema) + 0.5), self.max_k)) if init_ema > 1.0 else 0

        self.ema = float(1 << k) if k > 0 else 0.0
        self.q_ema = 0
        assert k == self._next_k
        self.k_init = k

        writer = BitWriter()
        for v in unsigned_vals:
            v_int = int(v)
            cur_k = self._next_k
            cur_q = self._next_q

            q = v_int >> cur_k
            r = v_int & ((1 << cur_k) - 1) if cur_k > 0 else 0

            q_hi = q >> cur_q if cur_q > 0 else q
            q_lo = q & ((1 << cur_q) - 1) if cur_q > 0 else 0

            u = q_hi
            while u >= 23:
                writer.write_bits(0, 23)
                u -= 23
            writer.write_bits(1 << u, u + 1)

            if cur_q > 0:
                writer.write_bits(q_lo, cur_q)
            if cur_k > 0:
                writer.write_bits(r, cur_k)

            self.ema = (1.0 - self.alpha) * self.ema + self.alpha * v_int
            self.q_ema = (1.0 - self.alpha) * self.q_ema + self.alpha * q

        return writer.flush()

    def decode_stream(self, encoded_bytes, k, res_dtype=np.int16):
        """
        Unpacks and decodes a Golomb-Rice bit stream back into integers
        dynamically until the end of the buffer is reached.
        """
        self.ema = float(1 << k) if k > 0 else 0.0
        self.q_ema = 0

        reader = BitReader(encoded_bytes)
        unsigned_vals = []
        while True:
            q_hi = reader.count_zeros()
            if q_hi == -1:
                break
            cur_k = self._next_k
            cur_q = self._next_q

            q_lo = reader.read_bits(cur_q) if cur_q > 0 else 0
            r = reader.read_bits(cur_k) if cur_k > 0 else 0

            q = (q_hi << cur_q) + q_lo if cur_q > 0 else q_hi
            v = (q << cur_k) + r
            unsigned_vals.append(v)
            self.ema = (1.0 - self.alpha) * self.ema + self.alpha * v
            self.q_ema = (1.0 - self.alpha) * self.q_ema + self.alpha * q
        if np.issubdtype(res_dtype, np.signedinteger):
            return GolombRiceCodec.unsigned_to_signed(unsigned_vals, res_dtype)
        return np.array(unsigned_vals, dtype=res_dtype)


if __name__ == "__main__":
    from scipy.stats import laplace

    def make_heavy_tail_signed(n: int = 10003, seed: int = 2026) -> np.ndarray:
        """
        Generate heavy-tailed signed integers: mostly small residuals around 0
        mixed with ~8-10% large outliers.
        """
        rng = np.random.default_rng(seed)
        core = np.rint(rng.laplace(loc=0.0, scale=2.2, size=n))
        tail_mask = rng.random(n) < 0.08
        outliers = np.rint(rng.laplace(loc=0.0, scale=28.0, size=int(np.sum(tail_mask))))
        arr = core.copy()
        arr[tail_mask] += outliers
        return np.clip(arr, -32768, 32767).astype(np.int16)

    def test_codec(codec, thin_tails=True):
        print("=" * 60)
        print(f"RUNNING {codec.name} CODEC & ENTROPY TESTS")
        print("=" * 60)
        sample_size = 10003
        if thin_tails:
           np.random.seed(42)
           loc, scale = 0.0, 3.5
           raw_samples = laplace.rvs(loc=loc, scale=scale, size=sample_size)
        else:
           raw_samples = make_heavy_tail_signed(n=sample_size)
        signed_data = np.round(raw_samples).astype(np.int32)
        unsigned_data = np.abs(signed_data)

        print("\n--- TEST 1: Two-Sided Signed Mode (+ / -) ---")
        encoded_bytes_s, total_bits_s = codec.encode_stream(signed_data, k=-1, signed=True)
        decoded_data_s = codec.decode_stream(encoded_bytes_s, k=codec.k_init, res_dtype=signed_data.dtype)

        assert np.array_equal(signed_data, decoded_data_s), "[FAIL] Signed mode reconstruction mismatch!"
        print("[PASS] Signed mode bit-accurate reconstruction verified.")

        print("\n--- TEST 2: One-Sided Unsigned Mode ---")
        encoded_bytes_u, total_bits_u = codec.encode_stream(unsigned_data, k=-1, signed=False)
        decoded_data_u = codec.decode_stream(encoded_bytes_u, k=codec.k_init, res_dtype=np.uint16)

        assert np.array_equal(unsigned_data, decoded_data_u), "[FAIL] Unsigned mode reconstruction mismatch!"
        print("[PASS] Unsigned mode bit-accurate reconstruction verified.")

        print("\n--- TEST 3: Entropy & Compression Statistics ---")

        _, counts_s = np.unique(signed_data, return_counts=True)
        probs_s = counts_s / len(signed_data)
        shannon_entropy_s = -np.sum(probs_s * np.log2(probs_s))

        avg_bits_s = total_bits_s / sample_size
        print(f"Signed Data:")
        print(f"  - Shannon Entropy: {shannon_entropy_s:.3f} bits/symbol")
        print(f"  - Golomb-Rice Bits: {avg_bits_s:.3f} bits/symbol")
        print(f"  - Total Stream Size: {len(encoded_bytes_s)} bytes for {sample_size} symbols")

        _, counts_u = np.unique(unsigned_data, return_counts=True)
        probs_u = counts_u / len(unsigned_data)
        shannon_entropy_u = -np.sum(probs_u * np.log2(probs_u))

        avg_bits_u = total_bits_u / sample_size
        print(f"\nUnsigned Data (Absolute):")
        print(f"  - Shannon Entropy: {shannon_entropy_u:.3f} bits/symbol")
        print(f"  - Golomb-Rice Bits: {avg_bits_u:.3f} bits/symbol")
        print(f"  - Total Stream Size: {len(encoded_bytes_u)} bytes for {sample_size} symbols")

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 60)


    def test_bitstream():
        print("--- START BITSTREAM CODEC TEST ---")

        test_data = [
            (5, 3, 'fixed'),  # 0b101
            (1, 1, 'fixed'),  # 0b1
            (4, 4, 'unary'),  # 4 zeros + 1 one (write_bits(1, 5) -> 0b00001)
            (12, 4, 'fixed'),  # 0b1100
            (3, 3, 'unary'),  # 3 zeros + 1 one (write_bits(1, 4) -> 0b0001)
            (1023, 10, 'fixed'),  # Max for 10 bits
            (0, 1, 'fixed'),  # 0b0
        ]

        writer = BitWriter()

        # 1. Encoding phase
        for val, bits, t_type in test_data:
            if t_type == 'fixed':
                writer.write_bits(val, bits)
            elif t_type == 'unary':
                writer.write_bits(1<<bits, bits + 1)

        encoded_bytes, total_bits = writer.flush()
        print(f"Encoded bytes: {len(encoded_bytes)}, Total useful bits: {total_bits}")
        print(f"Hex dump: {encoded_bytes.hex()}")

        # 2. Decoding phase & validation
        reader = BitReader(encoded_bytes)

        for i, (orig_val, bits, t_type) in enumerate(test_data):
            if t_type == 'fixed':
                decoded_val = reader.read_bits(bits)
                assert decoded_val == orig_val, f"Error at step {i}: expected {orig_val}, got {decoded_val}"
                print(f"Step {i} (Fixed): Read {decoded_val} ({bits} bits)")

            elif t_type == 'unary':
                decoded_val = reader.count_zeros()
                assert decoded_val == orig_val, f"Error at step {i} (Unary): expected {orig_val}, got {decoded_val}"
                print(f"Step {i} (Unary): Found {decoded_val} zeros")

        assert reader.count_zeros() == -1
        print("\n[SUCCESS] All data recovered with 100% precision!")


    test_bitstream()
    thin_tails = False
    test_codec(GolombRiceCodec(), thin_tails)
    test_codec(_GolombRiceDynamicCodec(), thin_tails)
    test_codec(GolombRiceDynamicCodec(), thin_tails)
    test_codec(GolombRiceDynamicCodec(tracker=TwoModeTracker()), thin_tails)
    test_codec(GolombRiceDynamicCodec(tracker=ThreeModeLaplaceTracker()), thin_tails)
    test_codec(GolombRiceHierarchyCodec(), thin_tails)
    test_codec(ExpGolombCodec(dynamic=False), thin_tails)
    test_codec(ExpGolombCodec(dynamic=True), thin_tails)