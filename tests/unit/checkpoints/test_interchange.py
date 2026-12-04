"""Unit tests for the cross-backend HF PEFT adapter interchange.

Filesystem-level contract only (no engine): publish/stage round-trip,
atomicity of publish, PEFT key normalization, and the "native artifact wins"
rule. Where a root lives is the store's (test_checkpoint_store.py).
Design: specs/007-q5-migration/HANDOFF.md §2.1.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tinkercloud.training.checkpoints import interchange as ci

BARE_KEY = "model.layers.0.self_attn.q_proj.lora_A.weight"


def _write_adapter(d, r=32, alpha=32, key=BARE_KEY, value=1.0):
    """A minimal but REAL adapter: the publish path parses safetensors."""
    os.makedirs(d, exist_ok=True)
    save_file(
        {key: torch.full((2, 2), value)},
        os.path.join(d, ci.ADAPTER_WEIGHTS_FILE),
        metadata={"format": "pt"},
    )
    with open(os.path.join(d, ci.ADAPTER_CONFIG_FILE), "w") as f:
        json.dump({"peft_type": "LORA", "r": r, "lora_alpha": alpha}, f)
    return d


class TestSingleTenantNativePublish:
    """save_checkpoint must publish the interchange adapter in single-tenant
    mode too — the hook rode the pool-only adapter_save_dir since the
    multi-LoRA merge, silently breaking the miles->X interchange edge."""

    def test_newest_iter_adapter_is_published(self, tmp_path):
        from tinkercloud.training.backends.miles.backend import _publish_native_adapter

        save_root = tmp_path / "save"
        for i, val in ((1, 1.0), (2, 2.0)):
            d = save_root / f"iter_{i:07d}" / "adapter"
            os.makedirs(d)
            torch.save(
                {"model.layers.0.self_attn.q_proj.lora_A.weight": torch.full((2, 2), val)},
                os.path.join(d, ci.ADAPTER_WEIGHTS_TORCH_FILE),
            )
            os.utime(d, (i * 1000, i * 1000))

        class Args:
            save = str(save_root)

        root = str(tmp_path / "ckpt")
        _publish_native_adapter(Args(), root)
        out = load_file(os.path.join(root, ci.HF_ADAPTER_DIRNAME, ci.ADAPTER_WEIGHTS_FILE))
        assert float(next(iter(out.values()))[0, 0]) == 2.0

    def test_missing_save_root_is_a_warning_not_a_crash(self, tmp_path):
        from tinkercloud.training.backends.miles.backend import _publish_native_adapter

        class Args:
            save = str(tmp_path / "nonexistent")

        _publish_native_adapter(Args(), str(tmp_path / "ckpt"))
        assert not os.path.exists(os.path.join(tmp_path / "ckpt", ci.HF_ADAPTER_DIRNAME))


class TestPeftKeyNormalization:
    def test_bare_megatron_keys_gain_the_peft_prefix(self, tmp_path):
        """Miles/Bridge exports bare module paths; PeftModel.from_pretrained
        silently loads NOTHING from those (measured: corr 0.806 vs 0.99964)."""
        root = str(tmp_path / "ckpt")
        os.makedirs(root)
        ci.export_hf_adapter(_write_adapter(str(tmp_path / "src")), root)
        keys = list(load_file(os.path.join(root, ci.HF_ADAPTER_DIRNAME, ci.ADAPTER_WEIGHTS_FILE)))
        assert keys == [ci.PEFT_PREFIX + BARE_KEY]

    def test_already_peft_keyed_weights_are_left_alone(self, tmp_path):
        root = str(tmp_path / "ckpt")
        os.makedirs(root)
        src = _write_adapter(str(tmp_path / "src"), key=ci.PEFT_PREFIX + BARE_KEY)
        ci.export_hf_adapter(src, root)
        keys = list(load_file(os.path.join(root, ci.HF_ADAPTER_DIRNAME, ci.ADAPTER_WEIGHTS_FILE)))
        assert keys == [ci.PEFT_PREFIX + BARE_KEY]   # not double-prefixed


    def test_missing_safetensors_fails_instead_of_publishing_unnormalized_weights(self, tmp_path, monkeypatch):
        src = _write_adapter(str(tmp_path / "src"))
        root = str(tmp_path / "ckpt")
        monkeypatch.setitem(sys.modules, "safetensors.torch", None)

        with pytest.raises(ImportError, match="safetensors"):
            ci.export_hf_adapter(src, root)
        assert ci.find_hf_adapter(root) is None
        assert not os.path.exists(ci.hf_adapter_dir(root))


    def test_missing_safetensors_preserves_the_previously_published_adapter(self, tmp_path, monkeypatch):
        src = _write_adapter(str(tmp_path / "src"))
        root = str(tmp_path / "ckpt")
        ci.export_hf_adapter(src, root)
        weights = os.path.join(ci.hf_adapter_dir(root), ci.ADAPTER_WEIGHTS_FILE)
        with open(weights, "rb") as f:
            published = f.read()
        _write_adapter(src, value=2.0)
        monkeypatch.setitem(sys.modules, "safetensors.torch", None)

        with pytest.raises(ImportError, match="safetensors"):
            ci.export_hf_adapter(src, root)
        with open(weights, "rb") as f:
            assert f.read() == published


class TestReadAdapterConfig:
    """None means the checkpoint publishes no config; a config that is present but damaged raises, so the
    load path can refuse it by name instead of reading it as absent."""

    def _config_path(self, tmp_path):
        root = str(tmp_path / "ckpt")
        _write_adapter(ci.hf_adapter_dir(root))
        return root, os.path.join(ci.hf_adapter_dir(root), ci.ADAPTER_CONFIG_FILE)

    def test_a_published_config_is_read(self, tmp_path):
        """A read that answers None or raises for a present config refuses every valid checkpoint."""
        root, _ = self._config_path(tmp_path)
        assert ci.read_adapter_config(root) == {"peft_type": "LORA", "r": 32, "lora_alpha": 32}

    def test_an_adapter_without_a_config_reads_as_none(self, tmp_path):
        """A raise on an absent config would refuse it as damaged, not as missing."""
        root, path = self._config_path(tmp_path)
        os.remove(path)
        assert ci.read_adapter_config(root) is None

    def test_a_config_that_cannot_be_parsed_raises(self, tmp_path):
        """An `except ValueError` that answers None reads a truncated config as no config."""
        root, path = self._config_path(tmp_path)
        with open(path, "w") as f:
            f.write('{"r": 32,')
        with pytest.raises(json.JSONDecodeError):
            ci.read_adapter_config(root)

    @pytest.mark.parametrize("text", ["null", "[1, 2]"])
    def test_a_config_that_is_not_an_object_raises(self, tmp_path, text):
        """Returned as parsed, `null` reads as no config and a list reaches a caller that indexes a dict."""
        root, path = self._config_path(tmp_path)
        with open(path, "w") as f:
            f.write(text)
        with pytest.raises(ValueError, match="is not a JSON object"):
            ci.read_adapter_config(root)

    def test_a_config_that_cannot_be_opened_raises(self, tmp_path, monkeypatch):
        """An `except OSError` that answers None reads a config the server may not open as no config."""
        root, _ = self._config_path(tmp_path)

        def refused(*args, **kwargs):
            raise PermissionError("permission denied")

        monkeypatch.setattr(ci, "open", refused, raising=False)
        with pytest.raises(PermissionError):
            ci.read_adapter_config(root)

    def test_a_utf8_config_is_read_under_an_ascii_locale(self, tmp_path):
        """open() without an encoding decodes with the locale's: under an ASCII locale a valid UTF-8
        config with a non-ASCII byte fails to decode."""
        root, path = self._config_path(tmp_path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"r": 32, "base_model_name_or_path": "模型"}, f, ensure_ascii=False)
        repo = Path(__file__).resolve().parents[3]
        script = ("import codecs, locale, sys; from training.checkpoints import interchange as ci; "
                  "assert codecs.lookup(locale.getpreferredencoding(False)).name == 'ascii', 'not an ASCII locale'; "
                  "assert ci.read_adapter_config(sys.argv[1])['r'] == 32")
        env = {**os.environ, "PYTHONPATH": str(repo), "LC_ALL": "C", "PYTHONCOERCECLOCALE": "0"}
        r = subprocess.run([sys.executable, "-X", "utf8=0", "-c", script, root], cwd=str(repo), env=env,
                           capture_output=True, text=True, timeout=100)
        assert r.returncode == 0, r.stderr[-2000:]

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
