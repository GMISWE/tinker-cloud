"""`Content-Encoding: zstd` on a request body. ASGI servers do not decode request bodies."""
from ..proto.request_conv import MAX_DECOMPRESSED_BODY_BYTES, WireError

try:
    import zstandard
except ImportError:  # optional: the server then advertises proto_compress_fwdbwd=False  # noqa: TREE002  (#192)
    zstandard = None

# How much of the body is decompressed at a time. A 4-byte zstd block can state 128 KiB, so the output held
# when the bound is checked is at most about 128 MiB past it.
_COMPRESSED_PIECE_BYTES = 4 << 10


def zstd_available() -> bool:
    return zstandard is not None


def decompress_zstd(body: bytes) -> bytes:
    """`Content-Encoding: zstd` body, one or more whole frames -> raw bytes. A frame that states no
    content size never reserves the whole bound.

    Raises:
        WireError: the body is not zstd, ends inside a frame, or decompresses past the bound.
    """
    if zstandard is None:
        raise WireError("zstd request bodies are not supported on this server (zstandard not installed)")
    decompressor = zstandard.ZstdDecompressor()
    parts, size = [], 0
    frame = None  # the frame that has begun and not ended
    try:
        for start in range(0, len(body), _COMPRESSED_PIECE_BYTES):
            piece = body[start:start + _COMPRESSED_PIECE_BYTES]
            while piece:
                if frame is None:
                    frame = decompressor.decompressobj()
                parts.append(frame.decompress(piece))
                size += len(parts[-1])
                if size > MAX_DECOMPRESSED_BODY_BYTES:
                    raise WireError(f"zstd body decompresses past {MAX_DECOMPRESSED_BODY_BYTES} bytes")
                piece = frame.unused_data  # what follows the frame's end; empty while the frame is open
                if frame.eof:
                    frame = None
    except zstandard.ZstdError as e:
        raise WireError(f"zstd decompression failed: {e}") from None
    if frame is not None:
        raise WireError(f"zstd body is incomplete: its {len(body)} bytes end inside a frame")
    return b"".join(parts)
