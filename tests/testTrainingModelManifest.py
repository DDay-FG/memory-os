from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from memoryOs.trainingModelManifest import (
    TrainingModelManifestError,
    verifyTrainingModelManifest,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _writeModel(root: Path) -> tuple[Path, Path, str]:
    model = root / "model"
    model.mkdir(mode=0o700)
    (model / "config.json").write_text('{"model_type":"test"}', encoding="utf-8")
    (model / "weights.safetensors").write_bytes(b"checked weights")
    (model / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
    manifest = {
        "format": "memoryOs.trainingModelManifest",
        "version": 1,
        "repositoryIdentifier": "test/model",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "licenseIdentifier": "Apache-2.0",
        "architecture": "TestForCausalLM",
        "tokenizerHashes": {
            "tokenizer.json": _sha256(model / "tokenizer.json"),
        },
        "modelFileHashes": {
            "config.json": _sha256(model / "config.json"),
            "weights.safetensors": _sha256(model / "weights.safetensors"),
        },
        "expectedParameterCount": 7_000_000_000,
        "maximumContext": 4096,
        "approvedTrainingCommand": [
            "/opt/memoryOs/.venvCuda/bin/python",
            "-m",
            "memoryOs.cudaPolicyTrainer",
        ],
    }
    manifestPath = root / "modelManifest.json"
    manifestPath.write_text(
        json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return model, manifestPath, _sha256(manifestPath)


class TrainingModelManifestTests(unittest.TestCase):
    def test_verifies_checked_manifest_and_complete_model_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model, manifestPath, manifestHash = _writeModel(Path(directory))

            verified = verifyTrainingModelManifest(
                manifestPath,
                manifestHash,
                model,
            )

            self.assertEqual(verified.manifestSha256, manifestHash)
            self.assertEqual(verified.repositoryIdentifier, "test/model")
            self.assertEqual(
                verified.revision, "0123456789abcdef0123456789abcdef01234567"
            )
            self.assertEqual(
                verified.approvedTrainingCommand,
                (
                    "/opt/memoryOs/.venvCuda/bin/python",
                    "-m",
                    "memoryOs.cudaPolicyTrainer",
                ),
            )
            self.assertEqual(
                set(verified.fileHashes),
                {"config.json", "tokenizer.json", "weights.safetensors"},
            )

    def test_refuses_wrong_manifest_or_model_file_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, manifestPath, manifestHash = _writeModel(root)

            with self.assertRaises(TrainingModelManifestError):
                verifyTrainingModelManifest(manifestPath, "0" * 64, model)

            (model / "weights.safetensors").write_bytes(b"changed weights")
            with self.assertRaises(TrainingModelManifestError):
                verifyTrainingModelManifest(manifestPath, manifestHash, model)

    def test_refuses_unlisted_files_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, manifestPath, manifestHash = _writeModel(root)
            (model / "unlisted.bin").write_bytes(b"not checked")

            with self.assertRaises(TrainingModelManifestError):
                verifyTrainingModelManifest(manifestPath, manifestHash, model)

            (model / "unlisted.bin").unlink()
            (model / "linked.bin").symlink_to(model / "weights.safetensors")
            with self.assertRaises(TrainingModelManifestError):
                verifyTrainingModelManifest(manifestPath, manifestHash, model)

    def test_refuses_incomplete_metadata_and_unsafe_file_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, manifestPath, _ = _writeModel(root)
            manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
            manifest["repositoryIdentifier"] = ""
            manifest["modelFileHashes"] = {"../outside": "0" * 64}
            manifestPath.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(TrainingModelManifestError):
                verifyTrainingModelManifest(manifestPath, _sha256(manifestPath), model)


if __name__ == "__main__":
    unittest.main()
