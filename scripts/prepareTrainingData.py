#!/usr/bin/env python3
"""Create content-free manifests or encrypted local training-data journals."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from memoryOs.encryptedJournal import (
    DEFAULT_KEYCHAIN_ACCOUNT,
    TRAINING_DATA_KEY_ID,
    KeychainKeyProvider,
    KeyProvider,
    KeyUnavailableError,
    StorageUnavailableError,
    defaultKeyProvider,
    keychainServiceForKeyId,
)
from memoryOs.trainingData import (
    TrainingDataError,
    TrainingDataResumeError,
    TrainingDataStorageError,
    inspectTrainingData,
    prepareTrainingData,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prepareTrainingData")
    parser.add_argument("databasePath", help="immutable corpus SQLite path")
    parser.add_argument(
        "destination",
        nargs="?",
        help="mounted output directory for encrypted split journals",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="inspect source metadata and count candidates without selecting text",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume matching deterministic encrypted batches",
    )
    parser.add_argument(
        "--keychain-service",
        default=keychainServiceForKeyId(TRAINING_DATA_KEY_ID),
        help="macOS Keychain service for the training-data encryption key",
    )
    parser.add_argument(
        "--keychain-account",
        default=DEFAULT_KEYCHAIN_ACCOUNT,
        help="optional macOS Keychain account for the encryption key",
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
    storageMountPath: Path | str | None = None,
    mountValidator: Callable[[Path], bool] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.manifest_only:
            if args.destination is not None or args.resume:
                raise ValueError("manifest-only does not accept output options")
            result = inspectTrainingData(args.databasePath)
        else:
            if args.destination is None:
                raise ValueError("destination is required for an encrypted build")
            provider = (
                keyProvider
                if keyProvider is not None
                else _keyProviderFor(
                    TRAINING_DATA_KEY_ID,
                    args.keychain_service,
                    args.keychain_account,
                )
            )
            buildOptions: dict[str, object] = {}
            if storageMountPath is not None:
                buildOptions["storageMountPath"] = storageMountPath
            if mountValidator is not None:
                buildOptions["mountValidator"] = mountValidator
            result = prepareTrainingData(
                args.databasePath,
                args.destination,
                provider,
                resume=args.resume,
                **buildOptions,
            )
    except (TrainingDataResumeError, FileExistsError):
        errorCode = "resume_error"
    except (
        TrainingDataStorageError,
        StorageUnavailableError,
        KeyUnavailableError,
        OSError,
    ):
        errorCode = "storage_error"
    except (TrainingDataError, TypeError, ValueError):
        errorCode = "input_error"
    except Exception:  # noqa: BLE001 - never expose source content or key details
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
