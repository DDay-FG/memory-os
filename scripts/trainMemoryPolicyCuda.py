#!/usr/bin/env python3
"""Run checked CUDA policy training from encrypted split journals."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from memoryOs.cudaTrainingRunner import (
    DEFAULT_BWRAP_EXECUTABLE,
    DEFAULT_CUDA_TMPFS_ROOT,
    DEFAULT_TRUSTED_EXECUTABLE_ROOTS,
    ProcessRunner,
    TrainingAuthenticationError,
    TrainingInputError,
    TrainingOptions,
    TrainingProcessError,
    TrainingRunnerError,
    TrainingStorageError,
    runMemoryPolicyTraining,
)
from memoryOs.encryptedJournal import (
    ADAPTER_KEY_ID,
    TRAINING_DATA_KEY_ID,
    KeyProvider,
    KeyUnavailableError,
    defaultKeyProvider,
)
from memoryOs.trainingJobCapability import TrainingJobCapabilityError


class _CliInputError(ValueError):
    pass


class _ContentFreeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        del message
        raise _CliInputError("command arguments are invalid")


def _parser() -> argparse.ArgumentParser:
    parser = _ContentFreeArgumentParser(prog="trainMemoryPolicyCuda")
    parser.add_argument("trainJournal", help="encrypted train split journal")
    parser.add_argument("validJournal", help="encrypted validation split journal")
    parser.add_argument("testJournal", help="encrypted test split journal")
    parser.add_argument("destination", help="approved encrypted output directory")
    parser.add_argument("--model", required=True, help="absolute local model directory")
    parser.add_argument(
        "--model-manifest",
        required=True,
        help="absolute checked model manifest path",
    )
    parser.add_argument(
        "--model-manifest-sha256",
        required=True,
        help="approved SHA-256 of the model manifest",
    )
    parser.add_argument(
        "--bwrap",
        default=str(DEFAULT_BWRAP_EXECUTABLE),
        help="trusted absolute bubblewrap executable path",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--steps-per-report", type=int, default=1)
    parser.add_argument("--steps-per-eval", type=int, default=5)
    parser.add_argument("--validation-batches", type=int, default=2)
    parser.add_argument("--test-batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=int, default=6 * 60 * 60)
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_false",
        dest="gradient_checkpointing",
        help="disable gradient checkpointing in the reviewed trainer",
    )
    parser.add_argument("--capability", required=True)
    parser.add_argument("--capability-ledger", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--cost-ceiling-cents", required=True, type=int)
    parser.add_argument("--attempt", required=True, type=int)
    for split in ("train", "valid", "test"):
        parser.add_argument(f"--{split}-source-object", required=True)
        parser.add_argument(f"--{split}-source-version", required=True)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    keyProvider: KeyProvider | None = None,
    adapterKeyProvider: KeyProvider | None = None,
    processRunner: ProcessRunner | None = None,
    storageMountPath: Path | str | None = None,
    mountValidator: Callable[[Path], bool] | None = None,
    trustedExecutableRoots: Sequence[Path | str] | None = None,
    tempRoot: Path | str | None = None,
    tmpfsValidator: Callable[[Path], bool] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    result = None
    try:
        args = _parser().parse_args(argv)
        provider = (
            keyProvider
            if keyProvider is not None
            else defaultKeyProvider(TRAINING_DATA_KEY_ID)
        )
        adapterProvider = (
            adapterKeyProvider
            if adapterKeyProvider is not None
            else defaultKeyProvider(ADAPTER_KEY_ID)
        )
        options = TrainingOptions(
            iterations=args.iterations,
            batchSize=args.batch_size,
            numLayers=args.num_layers,
            learningRate=args.learning_rate,
            maxSequenceLength=args.max_sequence_length,
            saveEvery=args.save_every,
            stepsPerReport=args.steps_per_report,
            stepsPerEval=args.steps_per_eval,
            validationBatches=args.validation_batches,
            testBatches=args.test_batches,
            seed=args.seed,
            timeoutSeconds=args.timeout_seconds,
            gradientCheckpointing=args.gradient_checkpointing,
        )
        runOptions: dict[str, object] = {}
        if processRunner is not None:
            runOptions["processRunner"] = processRunner
        if storageMountPath is not None:
            runOptions["storageMountPath"] = storageMountPath
        if mountValidator is not None:
            runOptions["mountValidator"] = mountValidator
        runOptions["trustedExecutableRoots"] = (
            DEFAULT_TRUSTED_EXECUTABLE_ROOTS
            if trustedExecutableRoots is None
            else trustedExecutableRoots
        )
        runOptions["tempRoot"] = (
            DEFAULT_CUDA_TMPFS_ROOT if tempRoot is None else tempRoot
        )
        if tmpfsValidator is not None:
            runOptions["tmpfsValidator"] = tmpfsValidator
        result = runMemoryPolicyTraining(
            {
                "train": args.trainJournal,
                "valid": args.validJournal,
                "test": args.testJournal,
            },
            args.destination,
            provider,
            adapterKeyProvider=adapterProvider,
            modelPath=args.model,
            modelManifestPath=args.model_manifest,
            modelManifestSha256=args.model_manifest_sha256,
            bwrapPath=args.bwrap,
            options=options,
            capabilityPath=args.capability,
            capabilityLedgerPath=args.capability_ledger,
            jobId=args.job_id,
            sourceObjectVersions={
                "train": {
                    "objectKey": args.train_source_object,
                    "versionId": args.train_source_version,
                },
                "valid": {
                    "objectKey": args.valid_source_object,
                    "versionId": args.valid_source_version,
                },
                "test": {
                    "objectKey": args.test_source_object,
                    "versionId": args.test_source_version,
                },
            },
            costCeilingCents=args.cost_ceiling_cents,
            attempt=args.attempt,
            **runOptions,
        )
    except TrainingJobCapabilityError:
        errorCode = "authorization_error"
    except TrainingProcessError:
        errorCode = "training_failed"
    except (TrainingAuthenticationError, KeyUnavailableError):
        errorCode = "encryption_error"
    except (TrainingStorageError, FileExistsError, OSError):
        errorCode = "storage_error"
    except (
        TrainingInputError,
        TrainingRunnerError,
        _CliInputError,
        TypeError,
        ValueError,
    ):
        errorCode = "input_error"
    except Exception:  # noqa: BLE001 - do not expose memory, paths, keys, or child output
        errorCode = "internal_error"

    if "errorCode" in locals():
        json.dump(
            {"error": errorCode, "status": "error"},
            stderr,
            separators=(",", ":"),
            sort_keys=True,
        )
        stderr.write("\n")
        return 1
    assert result is not None
    publicReceipt = result.toDict()
    del publicReceipt["artifactPath"]
    json.dump(publicReceipt, stdout, separators=(",", ":"), sort_keys=True)
    stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
