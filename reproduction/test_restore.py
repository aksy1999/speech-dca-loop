"""Offline checks: python3 -m unittest reproduction.test_restore (stdlib only)."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

if __package__:
    from . import restore as r
else:
    import restore as r


class RestoreTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        self.root = Path(enter(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))
        self.out = self.root / "out"
        self.hub, self.torch = MagicMock(), MagicMock()
        enter(patch.dict(sys.modules, huggingface_hub=self.hub, torch=self.torch))
        enter(patch.dict(os.environ, HF_HOME=str(self.root / "cache"), HF_HUB_OFFLINE="1"))
        enter(patch.object(r.shutil, "which", return_value="zstd"))
        self.zstd = enter(patch.object(r.subprocess, "run"))
        self.stdout = enter(redirect_stdout(io.StringIO()))

    def test_manifest_covers_only_matched_inputs(self):
        r.main(["--models", "all", "--controls", "--dev", "--noise", "--train", "--dry-run"])
        inputs = [line.split()[-1] for line in self.stdout.getvalue().splitlines()
                  if not line.startswith("Stock:")]
        self.assertCountEqual(inputs, [*r.HUB, *r.SUPPLEMENT])
        self.assertEqual(sum(n.startswith("checkpoints_delta/") for n in inputs), 17)
        self.assertEqual(sum(n.startswith("audio_pool_flac/") for n in inputs), 21)
        self.assertEqual(len(r.checkpoints("whisper", False)), 1)
        self.assertEqual(len(r.checkpoints("whisper", True)), 3)
        self.assertIn(f"checkpoints_delta/{r.STAGE1}.delta.zst", r.checkpoints("cohere", False))
        self.assertCountEqual(r.BASES, [m[1] for m in r.MODELS.values()])
        for rev in [*r.BASES.values(), *(repo["revision"] for repo in r.PINS["archives"])]:
            self.assertRegex(rev, r"^[0-9a-f]{40}$")
        for name in inputs:
            digest = r.SUPPLEMENT[name] if name in r.SUPPLEMENT else r.HUB[name]["sha256"][name]
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertFalse(self.hub.mock_calls)

    def test_model_notices_cover_the_exact_base_revisions(self):
        notice = (Path(r.__file__).resolve().parents[1] / "NOTICE.md").read_text(encoding="utf-8")
        for model_id, revision in r.BASES.items():
            with self.subTest(model=model_id):
                self.assertIn(f"https://huggingface.co/{model_id}/blob/{revision}/README.md", notice)

    def test_opt_in_and_all_local_supplements_required_before_download(self):
        args = ["--models", "whisper", "--train", "--out", str(self.out)]
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            r.main(args)
        self.assertIn("--trust-archives", stderr.getvalue())
        with self.assertRaises(FileNotFoundError) as error:
            r.main(args + ["--trust-archives", "--supplement", str(self.root)])
        self.assertEqual(len(r.SUPPLEMENT), 7)
        for name in r.SUPPLEMENT:
            self.assertIn(name, str(error.exception))
        self.assertFalse(self.out.exists())
        self.assertFalse(self.hub.mock_calls)
        self.torch.load.assert_not_called()

    def test_corruption_blocks_decompression_and_unpickling(self):
        bad = self.root / "bad"
        bad.write_bytes(b"corrupt")
        self.hub.hf_hub_download.return_value = bad
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            r.main(["--dev", "--trust-archives", "--out", str(self.out)])
        call = self.hub.hf_hub_download.call_args.kwargs
        self.assertEqual(call["repo_type"], "dataset")
        self.assertEqual(call["revision"], r.HUB[call["filename"]]["revision"])
        name = next(iter(r.SUPPLEMENT))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            r.load(name, SimpleNamespace(out=self.out, paths={name: bad}))
        self.zstd.assert_not_called()
        self.torch.load.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_musan_only_keeps_original_bytes_and_never_overwrites(self):
        name = "noise_and_eval/musan_1000_cache.pt.zst"
        path = self.root / name
        path.parent.mkdir()
        path.write_bytes(b"compressed")
        self.zstd.side_effect = lambda *a, **kw: kw["stdout"].write(b"original")
        args = ["--musan", "--local", str(self.root), "--out", str(self.out), "--trust-archives"]
        with patch.dict(r.HUB[name]["sha256"], {name: hashlib.sha256(b"compressed").hexdigest()}):
            r.main(args)
            with self.assertRaises(FileExistsError):
                r.main(args)
            r.main(args + ["--resume"])
        self.assertEqual((self.out / "musan_1000_cache.pt").read_bytes(), b"original")
        self.zstd.assert_called_once()
        self.torch.load.assert_not_called()
        self.assertFalse(self.hub.mock_calls)

    def test_dev_flac_replaces_only_audio(self):
        name = "noise_and_eval/dev.pt.flac.zst"
        sample = {"splits_flac": {"dev": [{"id": 1, "pcm16_flac": b"audio"}]}}
        audio = MagicMock()
        audio.read.return_value = ([42], 16000)
        with patch.dict(sys.modules, soundfile=audio), patch.object(r, "load", return_value=sample):
            r.restore_bank(name, SimpleNamespace(out=self.root, resume=False))
        self.assertEqual(self.torch.save.call_args.args[0], {"splits": {"dev": [{"id": 1, "pcm16": [42]}]}})
        self.assertTrue((self.root / "dev.pt").exists())

    def test_local_raw_checkpoint_and_stock_pin(self):
        name, = r.checkpoints("whisper", False)
        path = self.root / name
        path.parent.mkdir()
        path.write_bytes(b"fixture")
        (self.root / "config.json").touch()
        (self.root / "model.safetensors").touch()
        self.hub.snapshot_download.return_value = self.root
        self.torch.load.return_value = {"format": "raw_ckpt", "payload": 42}
        self.torch.save.side_effect = lambda obj, tmp: tmp.write(str(obj).encode())
        args = ["--models", "whisper", "--local", str(self.root), "--out", str(self.out), "--trust-archives"]
        with patch.dict(r.HUB[name]["sha256"], {name: hashlib.sha256(b"fixture").hexdigest()}):
            r.main(args)
        self.hub.hf_hub_download.assert_not_called()
        self.assertTrue(self.hub.snapshot_download.call_args.kwargs["local_files_only"])
        revision = r.BASES[r.MODELS["whisper"][1]]
        self.assertEqual(self.hub.snapshot_download.call_args.kwargs["revision"], revision)
        ref, = self.root.glob("cache/models--*/refs/main")
        self.assertEqual(ref.read_text(), revision)
        self.assertEqual(self.zstd.call_args.kwargs["input"], b"fixture")
        self.assertEqual((self.out / path.name.removesuffix(".delta.zst")).read_bytes(), b"42")
        ref.write_text("other")
        with self.assertRaisesRegex(ValueError, "fresh HF_HOME"):
            r.main(args)
        self.assertEqual(ref.read_text(), "other")

    def test_delta_uses_pinned_base_and_rebuilds_wrapper(self):
        transformers = MagicMock()
        with patch.dict(sys.modules, transformers=transformers):
            r.base_weights("oruk", self.root)
        options = transformers.Qwen3ASRForConditionalGeneration.from_pretrained.call_args.kwargs
        self.assertEqual(options["revision"], r.BASES[r.MODELS["oruk"][1]])
        self.assertTrue(options["local_files_only"] and options["use_safetensors"])
        pack = dict(format="lossless_xor_delta_v1", prefix="base.", kept={"adapter": 3},
                    unchanged=[("base.a", "bf16")], xor_deltas={"base.b": (4, "fp32")},
                    has_wrapper=True, meta={"epoch": 2})
        weight = MagicMock()
        result = r.decode_checkpoint(pack, {"a": 1, "b": weight})
        weight.float.assert_called_once()
        self.torch.bitwise_xor.assert_called_once_with(
            4, weight.float().reshape(-1).view(self.torch.uint8))
        self.assertEqual(result["epoch"], 2)
        self.assertEqual(result["state_dict"]["base.a"], 1)
        self.assertEqual(result["state_dict"]["adapter"], 3)

    def test_rank_layout_preserves_order_and_audio_types(self):
        pool = {1: ("pcm16_flac", b"A"), 2: ("flac_bytes", b"BC")}
        shard = [{"_audio_sha1": 2, "_audio_fmt": "flac_bytes"},
                 {"_audio_sha1": 1, "_audio_fmt": "pcm16"}]
        layout = {"corpus": "example", "shards": {"rank.pt": shard}}
        names = ["audio_pool_flac/part", "layouts/example_manifest.pt.zst"]
        args = SimpleNamespace(out=self.root, resume=False)
        self.torch.save.side_effect = lambda rows, tmp: tmp.write(repr(rows).encode())
        with patch.object(r, "POOL_SIZE", 2), patch.object(r, "load", side_effect=[pool, layout]), \
                patch.object(r, "pcm16", side_effect=lambda raw: list(raw)):
            r.restore_training(names, args)
        self.assertEqual((self.root / "example/rank.pt").read_text(), "[{'flac_bytes': b'BC'}, {'pcm16': [65]}]")


if __name__ == "__main__":
    unittest.main()
