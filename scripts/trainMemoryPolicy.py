#!/usr/bin/env python3
"""Run bounded local MLX LoRA training from encrypted split journals."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from memoryOs.encryptedJournal import (
    ADAPTER_KEY_ID,
    DEFAULT_KEYCHAIN_ACCOUNT,
    TRAINING_DATA_KEY_ID,
    KeychainKeyProvider,
    KeyProvider,
    KeyUnavailableError,
    defaultKeyProvider,
    keychainServiceForKeyId,
)
from memoryOs.trainingRunner import (
    DEFAULT_MLX_EXECUTABLE,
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trainMemoryPolicy")
    parser.add_argument("trainJournal", help="encrypted train split journal")
    parser.add_argument("validJournal", help="encrypted validation split journal")
    parser.add_argument("testJournal", help="encrypted test split journal")
    parser.add_argument("destination", help="mounted external storage output directory")
    parser.add_argument("--model", required=True, help="absolute local MLX model path")
    parser.add_argument(
        "--executable",
        default=str(DEFAULT_MLX_EXECUTABLE),
        help="trusted absolute mlx_lm.lora executable path",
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
        "--keychain-service",
        default=keychainServiceForKeyId(TRAINING_DATA_KEY_ID),
        help="macOS Keychain service for the training-split key",
    )
    parser.add_argument(
        "--adapter-keychain-service",
        default=keychainServiceForKeyId(ADAPTER_KEY_ID),
        help="macOS Keychain service for the adapter encryption key",
    )
    parser.add_argument(
        "--keychain-account",
        default=DEFAULT_KEYCHAIN_ACCOUNT,
        help="optional macOS Keychain account for the encryption keys",
    )
    return parser


def _keyProviderFor(keyId: str, service: str, account: str | None) -> KeyProvider:
    """Build the key source for keyId.

    Untouched Keychain options select the source this host provides, so the
    command also runs where there is no Keychain. A named service or account
    still builds the Keychain provider it names.
    """
    if (
        service == keychainServiceForKeyId(keyId)
        and account == DEFAULT_KEYCHAIN_ACCOUNT
    ):
        return defaultKeyProvider(keyId)
    return KeychainKeyProvider(service=service, account=account)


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
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    try:
        provider = (
            keyProvider
            if keyProvider is not None
            else _keyProviderFor(
                TRAINING_DATA_KEY_ID,
                args.keychain_service,
                args.keychain_account,
            )
        )
        adapterProvider = (
            adapterKeyProvider
            if adapterKeyProvider is not None
            else _keyProviderFor(
                ADAPTER_KEY_ID,
                args.adapter_keychain_service,
                args.keychain_account,
            )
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
        )
        runOptions: dict[str, object] = {}
        if processRunner is not None:
            runOptions["processRunner"] = processRunner
        if storageMountPath is not None:
            runOptions["storageMountPath"] = storageMountPath
        if mountValidator is not None:
            runOptions["mountValidator"] = mountValidator
        if trustedExecutableRoots is not None:
            runOptions["trustedExecutableRoots"] = trustedExecutableRoots
        else:
            runOptions["trustedExecutableRoots"] = DEFAULT_TRUSTED_EXECUTABLE_ROOTS
        if tempRoot is not None:
            runOptions["tempRoot"] = tempRoot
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
            executablePath=args.executable,
            options=options,
            **runOptions,
        )
    except TrainingProcessError:
        errorCode = "training_failed"
    except (TrainingAuthenticationError, KeyUnavailableError):
        errorCode = "encryption_error"
    except (TrainingStorageError, FileExistsError, OSError):
        errorCode = "storage_error"
    except (TrainingInputError, TrainingRunnerError, TypeError, ValueError):
        errorCode = "input_error"
    except Exception:  # noqa: BLE001 - never expose samples, keys, or subprocess data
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
    json.dump(result.toDict(), stdout, separators=(",", ":"), sort_keys=True)
    stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
