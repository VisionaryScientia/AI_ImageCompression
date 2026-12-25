import numpy as np
import zlib
from GolombRice_codes import *
import io
import struct
import bitstring

INT16_SIZE = 2
CHUNKSIZE = 65536
#Codec = lambda: ExpGolombCodec(dynamic=False)
Codec = lambda: GolombRiceDynamicCodec(tracker=ThreeModeLaplaceTracker())
USE_BITSTRING = False


if USE_BITSTRING:
  def encode_residuals(compress, diff):
    diff_bytes = diff.tobytes()
    exp_diff_bytes = bitstring.Bits().join(f'se={i}' for i in diff.ravel()).tobytes()
    if len(diff_bytes) < len(exp_diff_bytes):
        # data too curly, no need exp encoding
        return b'\0' + diff_bytes
    else:
        return b'\1' + exp_diff_bytes


  def decode_residuals(compress, decompressed_data, shape, dtype=np.int16):
    use_exp_coding = decompressed_data[0]
    if use_exp_coding:
        a = bitstring.ConstBitStream(decompressed_data[1:])
        diff_data_list = []
        expected_len = int(shape[0]) * shape[1]
        while expected_len > 0:
           diff_data_list.append(a.read('se'))
           expected_len -= 1
        diff_data = np.array(diff_data_list, dtype)
    else:
        diff_data = np.frombuffer(decompressed_data[1:], dtype=dtype)
    return diff_data.reshape(shape)

else:

  NO_COMPRESSION_FLAG = 0xFF


  def encode_residuals(codec, diff):
    #diff = grid_to_hilbert_stream(diff)
    diff_bytes = diff.tobytes()
    signed = bool(np.issubdtype(diff.dtype, np.signedinteger))
    encoded_bytes, total_bits = codec.encode_stream(diff.ravel(), k=-1, signed=signed)
    if len(encoded_bytes) >= len(diff_bytes):
        return bytes([NO_COMPRESSION_FLAG]) + diff_bytes
    return bytes([codec.k_init]) + encoded_bytes


  def decode_residuals(codec, payload, shape, dtype=np.int16):
    expected_len = int(np.prod(shape))
    coder_type = payload[0]
    body = payload[1:]
    if coder_type == NO_COMPRESSION_FLAG:
        decoded = np.frombuffer(body, dtype=dtype)
    else:
        decoded = codec.decode_stream(body, k=coder_type, res_dtype=dtype)
    #return hilbert_stream_to_grid(decoded[:expected_len], shape=shape, dtype=dtype)
    return np.asarray(decoded[:expected_len], dtype=dtype).reshape(shape)


class ArraySerializer:
    _ITEM_HEADER = struct.Struct("!BB")    # dtype_code, ndim

    _DTYPE_TO_CODE = {
        np.dtype(np.int8): 1,
        np.dtype(np.uint8): 2,
        np.dtype(np.int16): 3,
        np.dtype(np.float16): 4,
        np.dtype(np.float32): 5,
    }
    _CODE_TO_DTYPE = {v: k for k, v in _DTYPE_TO_CODE.items()}

    @classmethod
    def dtype_to_code(cls, dtype) -> int:
        dt = np.dtype(dtype)
        if dt not in cls._DTYPE_TO_CODE:
            raise ValueError(f"Unsupported dtype: {dt}")
        return cls._DTYPE_TO_CODE[dt]

    @classmethod
    def code_to_dtype(cls, code: int) -> np.dtype:
        if code not in cls._CODE_TO_DTYPE:
            raise ValueError(f"Unknown dtype code: {code}")
        return cls._CODE_TO_DTYPE[code]

    @classmethod
    def encode(cls, arr) -> bytes:
         """Encode a single array as [dtype_code, ndim, shape..., raw_bytes]."""
         arr_c = np.ascontiguousarray(arr)
         dtype_code = cls.dtype_to_code(arr_c.dtype)
         ndim = arr_c.ndim
         shape_bytes = np.asarray(arr_c.shape, dtype=np.int16).tobytes()
         return cls._ITEM_HEADER.pack(dtype_code, ndim) + shape_bytes + arr_c.tobytes(order="C")

    @classmethod
    def decode(cls, buf: bytes, offset: int):
        """Decode one [dtype_code, ndim, shape..., raw_bytes] item from buf at offset."""
        if len(buf) < offset + cls._ITEM_HEADER.size:
            raise ValueError("Truncated item header")
        dtype_code, ndim = cls._ITEM_HEADER.unpack_from(buf, offset)
        offset += cls._ITEM_HEADER.size

        dtype = cls.code_to_dtype(dtype_code)
        shape_nbytes = INT16_SIZE * ndim
        if len(buf) < offset + shape_nbytes:
            raise ValueError("Truncated item shape")
        shape = tuple(int(x) for x in np.frombuffer(buf[offset : offset + shape_nbytes], dtype=np.int16))
        offset += shape_nbytes

        body_nbytes = int(np.prod(shape)) * dtype.itemsize
        if len(buf) < offset + body_nbytes:
            raise ValueError("Truncated item body")
        arr = np.frombuffer(buf[offset : offset + body_nbytes], dtype=dtype).reshape(shape).copy()
        offset += body_nbytes
        return arr, offset


_OUTER_HEADER = struct.Struct("!hhBH")  # diff_h, diff_w, diff_type, num_items


def encode_latent(latent_data, diff: np.ndarray) -> bytes:
    """Unify latent_data into a tuple and encode each item uniformly with diff."""
    items = latent_data if isinstance(latent_data, tuple) else (latent_data,)
    if len(items) == 0:
        raise ValueError("latent_data tuple must not be empty")
    if len(items) > 0xFFFF:
        raise ValueError("Too many items in latent_data tuple")
    if diff.ndim < 2:
        raise ValueError("diff must have at least 2 dimensions")
    dtype_code = ArraySerializer.dtype_to_code(diff.dtype)
    outer_header = _OUTER_HEADER.pack(int(diff.shape[0]), int(diff.shape[1]), dtype_code, len(items))

    compressor = zlib.compressobj(
        level=zlib.Z_BEST_COMPRESSION,
        method=zlib.DEFLATED,
        wbits=zlib.MAX_WBITS
    )
    chunks = [compressor.compress(ArraySerializer.encode(item)) for item in items]
    encoded_diff = encode_residuals(Codec(), diff)
    chunks.append(compressor.compress(encoded_diff))
    chunks.append(compressor.flush())

    return outer_header + b"".join(chunks)


def read_encoded_latent(input_stream, chunksize: int = CHUNKSIZE):
    """Stream-read outer header, decompress zlib chunks, decode items and residuals."""
    header_bytes = input_stream.read(_OUTER_HEADER.size)
    if len(header_bytes) < _OUTER_HEADER.size:
        raise ValueError("Stream ended before full outer header was read")

    diff_h, diff_w, dtype_code, num_items = _OUTER_HEADER.unpack(header_bytes)
    if num_items == 0:
        raise ValueError("Invalid item count: 0")

    decomp = zlib.decompressobj(wbits=zlib.MAX_WBITS)
    decompressed_chunks = []

    buf = input_stream.read(chunksize)
    while buf:
        decompressed_chunks.append(decomp.decompress(buf))
        buf = input_stream.read(chunksize)

    decompressed_chunks.append(decomp.flush())
    decompressed_data = b"".join(decompressed_chunks)

    offset = 0
    decoded_items = []
    for _ in range(num_items):
        item, offset = ArraySerializer.decode(decompressed_data, offset)
        decoded_items.append(item)

    dtype = ArraySerializer.code_to_dtype(dtype_code)
    diff = decode_residuals(Codec(), decompressed_data[offset:], (diff_h, diff_w), dtype)
    latent_out = decoded_items[0] if len(decoded_items) == 1 else tuple(decoded_items)
    return latent_out, diff


def decode_latent(buf: bytes, chunksize: int = CHUNKSIZE):
    """Buffer wrapper around read_encoded_latent."""
    return read_encoded_latent(io.BytesIO(buf), chunksize=chunksize)


def encode_datadiff(diff: np.ndarray, mask: np.ndarray):
    h, w = diff.shape[:2]
    gh, gw = mask.shape[:2]
    bh, bw = h // gh, w // gw
    assert h % gh == 0 and w % gw == 0, f"diff shape {(h, w)} is not divisible by mask shape {(gh, gw)}"

    n_blocks = gh * gw

    mask_1d = mask.ravel().astype(np.uint8)
    diff_blocks = diff.reshape(n_blocks, bh, bw, -1)

    nn_blocks = diff_blocks[mask_1d == 1]
    med_blocks = diff_blocks[mask_1d == 0]

    nn_bytes = encode_residuals(Codec(), nn_blocks) if nn_blocks.size > 0 else b""
    med_bytes = encode_residuals(Codec(), med_blocks) if med_blocks.size > 0 else b""

    # Header: (h, w, gh, gw, nn_byte_len)
    header = np.array([h, w, gh, gw, len(nn_bytes)], dtype=np.int32).tobytes()

    compress = zlib.compressobj(level=zlib.Z_BEST_COMPRESSION, method=zlib.DEFLATED, wbits=zlib.MAX_WBITS)
    mask_bits = bitstring.Bits(mask_1d.astype(bool))
    compressed_data = header
    compressed_data += compress.compress(mask_bits.tobytes())
    compressed_data += compress.compress(nn_bytes)
    compressed_data += compress.compress(med_bytes)
    compressed_data += compress.flush()
    return compressed_data


def read_encoded_datadiff(input_stream, chunksize=CHUNKSIZE):
    header = np.frombuffer(input_stream.read(4 * 5), dtype=np.int32)
    h, w, gh, gw, nn_len = map(int, header)
    bh, bw = h // gh, w // gw
    n_blocks = gh * gw

    decomp = zlib.decompressobj(wbits=zlib.MAX_WBITS)
    decompressed_data = b""
    buf = input_stream.read(chunksize)
    while buf:
        decompressed_data += decomp.decompress(buf)
        buf = input_stream.read(chunksize)
    decompressed_data += decomp.flush()

    mask_size_in_bytes = (n_blocks + 7) // 8
    bit_array = bitstring.ConstBitStream(decompressed_data[:mask_size_in_bytes])
    mask_1d = np.array([bit for bit in bit_array][:n_blocks], dtype=np.uint8)

    payload = decompressed_data[mask_size_in_bytes:]
    nn_bytes = payload[:nn_len]
    med_bytes = payload[nn_len:]

    n_nn = int(np.sum(mask_1d == 1))
    n_med = n_blocks - n_nn

    diff_blocks = np.empty((n_blocks, bh, bw, 1), dtype=np.int8)
    if n_nn > 0:
        diff_blocks[mask_1d == 1] = decode_residuals(Codec(), nn_bytes, (n_nn, bh, bw, 1))
    if n_med > 0:
        diff_blocks[mask_1d == 0] = decode_residuals(Codec(), med_bytes, (n_med, bh, bw, 1))

    return diff_blocks.reshape(h, w, 1), mask_1d.reshape(gh, gw)


def decode_datadiff(buf, chunksize=CHUNKSIZE):
    return read_encoded_datadiff(io.BytesIO(buf), chunksize=chunksize)


if __name__ == "__main__":

    def test_residuals():
        h, w = 50, 51
        test_data = np.array(np.random.randint(-128, 128, h * w), np.int16).reshape((h, w))
        comp = zlib.compressobj(level=zlib.Z_BEST_COMPRESSION, method=zlib.DEFLATED, wbits=zlib.MAX_WBITS)
        payload = encode_residuals(Codec(), test_data)
        compressed_data = comp.compress(payload)
        compressed_data += comp.flush()
        decomp = zlib.decompressobj(wbits=zlib.MAX_WBITS)
        decompressed_data = decomp.decompress(compressed_data)
        decompressed_data += decomp.flush()
        res_data = decode_residuals(Codec(), decompressed_data, (h, w))
        return (test_data == res_data).all()

    print("residuals encode test",  "success" if test_residuals() else "failed")

    def test_inpaint():
        test_data = np.array(np.random.randint(-128, 128, 50 * 54), np.int16).reshape((50, 54))
        test_data_mask = np.array([np.mod(i, 2) for i in range(10 * 9)]).reshape(10, 9)
        buf = encode_datadiff(test_data, test_data_mask)
        res_data, res_data_mask = decode_datadiff(buf)
        return np.array_equal(test_data.ravel(), res_data.ravel()) and np.array_equal(test_data_mask, res_data_mask)

    print("inpaint encode test",  "success" if test_inpaint() else "failed")

    def test_latent():
        test_latent = np.array(np.random.randint(-128, 127, 4 * 8 * 16), np.int8).reshape(4, 8, 16, 1)
        test_data = np.array(np.random.randint(-200, 200, 50 * 51), np.int16).reshape(50, 51)
        buf = encode_latent(test_latent, test_data)
        res_latent, res_data = decode_latent(buf)
        assert (test_latent == res_latent).all()
        assert (test_data == res_data).all()
        return True

    print("latent encode test",  "success" if test_latent() else "failed")
