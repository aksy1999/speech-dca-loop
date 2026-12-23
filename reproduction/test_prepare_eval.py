"""Offline fixtures: real release loader and English normalizer, no ML dependencies."""

from contextlib import ExitStack
import hashlib
import importlib
import json
import math
from pathlib import Path
import pickle
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from reproduction import prepare_eval as prep


class Wave(list):
    dtype = "float32"
    ndim = 1


def table(**columns):
    t = MagicMock(column_names=list(columns), num_rows=len(columns["audio"]))
    t.__getitem__.side_effect = lambda k: SimpleNamespace(to_pylist=lambda: columns[k])
    return t


def fixture(lengths, contents):
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    order_hash = hashlib.sha256(json.dumps([order]).encode()).hexdigest()
    hashes = "".join(hashlib.sha256(data).hexdigest() for data in contents)
    return prep.Split(len(lengths), sum(lengths), order_hash, len(contents), hashlib.sha256(hashes.encode()).hexdigest())


class PrepareEvalTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=prep.ROOT)))
        self.cache = self.root / "cache"
        self.args = ["--cache", str(self.cache), "--data-root", str(self.root)]
        self.download = Mock(side_effect=AssertionError("Hub access"))
        self.torch = Mock()
        self.torch.no_grad.return_value = lambda f: f
        self.torch.save.side_effect = lambda rows, path, **kw: path.write_bytes(pickle.dumps(rows))
        self.torch.load.side_effect = lambda path, **kw: pickle.loads(path.read_bytes())
        np = SimpleNamespace(ndarray=Wave, float32=Wave.dtype,
                             isfinite=lambda w: SimpleNamespace(all=lambda: all(map(math.isfinite, w))))
        audio, arrow = Mock(), Mock()
        stack.enter_context(patch.dict(sys.modules, {
            "torch": self.torch, "torch.distributed": self.torch.distributed,
            "torchaudio": audio, "torchaudio.functional": audio.functional, "soundfile": Mock(),
            "numpy": np, "pyarrow": arrow, "pyarrow.parquet": arrow.parquet,
            "huggingface_hub": SimpleNamespace(snapshot_download=self.download),
            "regex": re,  # Only non-English normalizers use the extended regex API.
        }))
        self.hub = importlib.import_module("paper_release.utils.hub_datasets")
        stack.enter_context(patch.object(self.hub, "get_hf_token", side_effect=AssertionError("credentials")))
        self.read = stack.enter_context(patch.object(self.hub, "pq")).read_table
        self.decode = stack.enter_context(patch.object(self.hub, "_decode_audio_16k", side_effect=lambda wav: wav))
        stack.enter_context(patch.dict(prep.SPLITS))
        stack.enter_context(patch.dict(prep.JSONL_BLOBS))

    def test_default_targets_match_release(self):
        with patch.object(prep, "prepare") as run:
            prep.main(self.args)
        keys = {key for key, _, _ in self.hub.ALL_10_TEST_SPECS}
        self.assertEqual(len(run.call_args_list), 10)
        self.assertEqual({call.args[:2] for call in run.call_args_list},
                         {(k, self.cache / f"ws1_r0_{k}.pt") for k in keys})
        self.assertEqual(sum(prep.SPLITS[k].clips for k in keys), 76443)
        self.assertEqual(sum(prep.SPLITS[k].samples for k in keys), 9632968714)

    def test_partial_download_release_order_filtering_and_resume(self):
        key = "ami_cleaned"
        args = self.args + ["--split", key]
        folder = self.root / "hf-audio__open-asr-leaderboard" / key
        folder.mkdir(parents=True)
        first = folder / "test-00000-of-00002.parquet"
        second = folder / "test-00001-of-00002.parquet"
        second.write_bytes(b"b")
        prep.SPLITS[key] = fixture([2, 1], [b"a", b"b"])
        with self.assertRaises(FileNotFoundError):
            prep.main(args + ["--offline"])
        self.download.assert_not_called()
        self.download.side_effect = lambda **kw: first.write_bytes(b"a")
        self.read.side_effect = {
            str(first): table(audio=[None, Wave([1, 2])], text=["[Music]", "It's OK!"], id=["skip", "orig"]),
            str(second): table(audio=[None, Wave([3])], sentence=["IGNORE TIME SEGMENT IN SCORING", "Hello."]),
        }.__getitem__
        prep.main(args)
        self.download.assert_called_once_with(repo_id="hf-audio/open-asr-leaderboard", repo_type="dataset",
                                              revision="de79e57adf9983993bcc72586d7313460825f5eb",
                                              local_dir=str(folder.parent), allow_patterns=[f"{key}/{first.name}"],
                                              token=False)
        target = self.cache / "ws1_r0_ami_cleaned.pt"
        rows = pickle.loads(target.read_bytes())
        self.assertEqual(rows, [
            dict(idx=0, text="It's OK!", wav=[1, 2], audio_filepath="orig"),
            dict(idx=1, text="Hello.", wav=[3], audio_filepath="ami_cleaned_3"),
        ])
        self.assertEqual(self.decode.call_count, 2)
        first.unlink()
        prep.main(args + ["--offline"])
        self.torch.save.assert_called_once()
        self.torch.load.assert_called_once_with(target, map_location="cpu", weights_only=False)
        for changes, reason in (({"idx": 3}, "metadata"), ({"wav": Wave([math.nan])}, "audio"),
                                ({"wav": Wave([1])}, "samples"), ({"parent_id": 1}, "metadata")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                prep.validate(key, [dict(rows[0], **changes), rows[1]])
        rows[0]["wav"], rows[1]["wav"] = rows[1]["wav"], rows[0]["wav"]
        target.write_bytes(pickle.dumps(rows))
        with self.assertRaisesRegex(ValueError, "batch order"):
            prep.main(args)
        with self.assertRaisesRegex(ValueError, "clips"):
            prep.validate(key, rows[:1])

    def test_earnings_parent_text_chunk_metadata_and_input_integrity(self):
        parents = [dict(id=str(i), transcript=f"Session {i}!") for i in range(6)]
        chunks = [dict(parent_id=str(i % 6), chunk_index=i // 6, file_name=f"{i}.wav") for i in reversed(range(7))]
        for repo, name, records in (
            (prep.PARENT_REPO, "earnings22_cleaned_aa_v1.jsonl", parents),
            (prep.CHUNK_REPO, "earnings22_cleaned_aa_chunked_v1.jsonl", chunks),
        ):
            folder = self.root / repo.replace("/", "__")
            folder.mkdir()
            data = "\n".join(map(json.dumps, records)).encode()
            (folder / name).write_bytes(data)
            prep.JSONL_BLOBS[repo] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        audio = self.root / prep.CHUNK_REPO.replace("/", "__") / "audio"
        audio.mkdir()
        for chunk in chunks:
            (audio / chunk["file_name"]).write_bytes(b"wav")
        self.decode.side_effect = lambda path: Wave([1])
        prep.SPLITS[prep.EARNINGS] = fixture([1] * 7, [b"wav"] * 7)
        rows = prep.build(prep.EARNINGS, self.root, True, None)
        prep.validate(prep.EARNINGS, rows)
        self.assertEqual(rows[0], dict(idx=0, text="Session 0!", parent_id="0", chunk_index=1,
                                      audio_filepath="6.wav", wav=[1]))
        rows[0]["chunk_index"] = 0
        with self.assertRaisesRegex(ValueError, "contiguous"):
            prep.validate(prep.EARNINGS, rows)
        (audio / "1.wav").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "pinned revision"):
            prep.earnings_inputs(self.root, True)
        prep.JSONL_BLOBS[prep.PARENT_REPO] = "wrong"
        with self.assertRaisesRegex(ValueError, "JSONL"):
            prep.earnings_inputs(self.root, True)

    def test_release_never_falls_back_to_credentials_for_local_only(self):
        for key, kind in ((prep.EARNINGS, "chunked"), ("ami_cleaned", "parquet")):
            with self.assertRaises(FileNotFoundError):
                self.hub.load_full_test_split(key, kind, str(self.root / "missing"), local_files_only=True)

    def test_treble_local_shards_exact_bank_and_digest(self):
        folder = self.root / prep.TREBLE_REPO.replace("/", "__") / "data"
        folder.mkdir(parents=True)
        shard = folder / "speech_mono-00000-of-00001.parquet"
        shard.write_bytes(b"mono")
        bank = self.root / "musan.pt"
        bank.write_bytes(pickle.dumps(["noise"]))
        target = self.root / "treble.pt"
        args = self.args + ["--split", prep.TREBLE, "--treble", str(target), "--musan", str(bank), "--offline"]
        prep.SPLITS[prep.TREBLE] = fixture([1], [b"mono"])
        with self.assertRaisesRegex(ValueError, "musan"):
            prep.main(args)
        self.torch.load.assert_not_called()
        rows = [dict(idx=0, text="room", audio_filepath="t5_0", wav=Wave([1]))]

        def mix(noise, *, folder):
            self.assertEqual(noise, ["noise"])
            self.assertEqual(folder / "data" / shard.name, shard)
            return {prep.TREBLE: rows}

        paired = SimpleNamespace(treble_suites=mix, digest=Mock(return_value=prep.TREBLE_SHA256))
        package = SimpleNamespace(treble_paired=paired)
        with patch.dict(sys.modules, {"paper_release.eval": package, "paper_release.eval.treble_paired": paired}), \
                patch.object(prep, "MUSAN_SHA256", prep.sha256(bank)):
            prep.main(args)
            self.assertEqual(pickle.loads(target.read_bytes()), rows)
            self.download.assert_not_called()
            paired.digest.return_value = "wrong"
            with self.assertRaisesRegex(ValueError, "audio/text"):
                prep.main(args)

    def test_failed_rebuild_preserves_previous_output(self):
        target = self.root / "original.pt"
        target.write_bytes(b"original")
        prep.SPLITS["ami_cleaned"] = fixture([1], [])
        self.torch.save.side_effect = OSError("full")
        args = SimpleNamespace(force=True, data_root=self.root, offline=True, musan=None)
        rows = [dict(idx=0, text="hello", audio_filepath="a", wav=Wave([1]))]
        with patch.object(prep, "build", return_value=rows), self.assertRaises(OSError):
            prep.prepare("ami_cleaned", target, args)
        self.assertEqual(list(self.root.iterdir()), [target])
        self.assertEqual(target.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
