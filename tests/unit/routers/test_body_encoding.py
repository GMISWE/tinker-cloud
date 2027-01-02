"""`Content-Encoding: zstd` request bodies (training/routers/body_encoding.py)."""
import tracemalloc

import pytest

from tinkercloud.training.proto.request_conv import WireError
from tinkercloud.training.routers import body_encoding
from tinkercloud.training.routers.body_encoding import decompress_zstd


def test_a_zstd_body_past_the_bound_is_refused_and_an_unsized_frame_still_reads(monkeypatch):
    zstandard = pytest.importorskip("zstandard")
    monkeypatch.setattr(body_encoding, "MAX_DECOMPRESSED_BODY_BYTES", 1 << 20)
    small = b"x" * 1000
    assert decompress_zstd(zstandard.ZstdCompressor(write_content_size=False).compress(small)) == small
    for compressor in (zstandard.ZstdCompressor(), zstandard.ZstdCompressor(write_content_size=False)):
        with pytest.raises(WireError, match="decompresses past"):
            decompress_zstd(compressor.compress(b"\0" * ((1 << 20) + 1)))


def test_zstd_round_trip_and_garbage():
    zstandard = pytest.importorskip("zstandard")
    raw = b"a request body " * 64
    assert decompress_zstd(zstandard.ZstdCompressor().compress(raw)) == raw
    with pytest.raises(WireError, match="zstd"):
        decompress_zstd(b"not zstd")


@pytest.mark.parametrize("cut", ["last byte of the only frame", "checksum", "second frame"])
def test_a_body_that_ends_inside_a_frame_is_refused(cut):
    """A weaker check takes each: without its last byte the only frame decompresses to nothing (a check only when
    there is output), a cut checksum follows all the content the frame states (a check of the stated size), and a
    second frame follows one that ended (a check that some frame ended)."""
    zstandard = pytest.importorskip("zstandard")
    raw = b"a request body " * 64
    frame = zstandard.ZstdCompressor().compress(raw)
    body = {"last byte of the only frame": frame[:-1],
            "checksum": zstandard.ZstdCompressor(write_checksum=True).compress(raw)[:-1],
            "second frame": frame + frame[:1]}[cut]
    with pytest.raises(WireError, match=f"zstd body is incomplete: its {len(body)} bytes end inside a frame"):
        decompress_zstd(body)


def test_every_whole_frame_of_a_body_is_read():
    """Catches a decoder that stops at the first frame's end, and one that refuses an empty or skippable frame or
    an empty body as incomplete."""
    zstandard = pytest.importorskip("zstandard")
    compress = zstandard.ZstdCompressor().compress
    skippable = b"\x50\x2a\x4d\x18" + (4).to_bytes(4, "little") + b"skip"
    assert decompress_zstd(compress(b"one") + compress(b"") + skippable + compress(b"two")) == b"onetwo"
    assert decompress_zstd(b"") == b""


def test_bytes_after_the_last_frame_are_refused():
    """Catches a decoder that drops what follows a frame's end."""
    zstandard = pytest.importorskip("zstandard")
    with pytest.raises(WireError, match="zstd decompression failed"):
        decompress_zstd(zstandard.ZstdCompressor().compress(b"one") + b"junk")


def test_the_bound_counts_every_frame(monkeypatch):
    """Catches a size that starts again at each frame."""
    zstandard = pytest.importorskip("zstandard")
    monkeypatch.setattr(body_encoding, "MAX_DECOMPRESSED_BODY_BYTES", 1000)
    with pytest.raises(WireError, match="decompresses past"):
        decompress_zstd(zstandard.ZstdCompressor().compress(b"x" * 600) * 2)


def test_a_refused_body_is_not_decompressed_whole(monkeypatch):
    """Catches a body handed to the decompressor in one piece: 8 KB would fill 256 MiB before the bound is checked."""
    zstandard = pytest.importorskip("zstandard")
    monkeypatch.setattr(body_encoding, "MAX_DECOMPRESSED_BODY_BYTES", 1 << 20)
    compressor = zstandard.ZstdCompressor().compressobj()
    body = b"".join(compressor.compress(bytes(1 << 20)) for _ in range(256)) + compressor.flush()
    tracemalloc.start()
    try:
        with pytest.raises(WireError, match="decompresses past"):
            decompress_zstd(body)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 160 << 20
