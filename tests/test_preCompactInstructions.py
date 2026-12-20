"""Tests for the PreCompact hook command (memoryOs/preCompactInstructions.py).

The command tests run the command in the form of the settings entry
(``ENTRY_COMMAND``): with ``/bin/sh -c``, as Claude Code starts a hook, from a
working folder outside the checkout, and with the time limit of the entry.
They read its exit status, stdout, and stderr. The hook input copies the
PreCompact fields of Claude Code 2.1.337 (``hook_event_name``, ``trigger``,
``custom_instructions``, and the fields that every hook gets). Every id and
path below is a labelled placeholder. No test opens a network connection.
"""

from __future__ import annotations

import ast
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from memoryOs import preCompactInstructions
from memoryOs.preCompactInstructions import ENTRY_COMMAND, INSTRUCTIONS

_REPOSITORY = Path(__file__).resolve().parents[1]
_SCRIPT = Path(preCompactInstructions.__file__).resolve()
_EXPECTED_OUTPUT = INSTRUCTIONS + "\n"
_GUARD = " || true"
# The ``timeout`` of the settings entry, in seconds. A command that is still
# running after this time fails its test.
_ENTRY_TIMEOUT_SECONDS = 5


def _entry(python: str = sys.executable, script: Path | str = _SCRIPT) -> str:
    """The command of the settings entry for one interpreter and one file."""
    return ENTRY_COMMAND.format(
        python=shlex.quote(python), script=shlex.quote(str(script))
    )


def _hookInput(trigger: str = "auto") -> str:
    return json.dumps(
        {
            "session_id": "00000000-0000-4000-8000-00000000000a",
            "transcript_path": "/placeholder/home/.claude/projects/-placeholder/"
            "00000000-0000-4000-8000-00000000000a.jsonl",
            "cwd": "/placeholder/home/placeholderProject",
            "hook_event_name": "PreCompact",
            "trigger": trigger,
            "custom_instructions": None,
        }
    )


class _EntryTestCase(unittest.TestCase):
    """Runs commands in a new folder that is outside the checkout."""

    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.assertFalse(self.folder.is_relative_to(_REPOSITORY))

    def runCommand(
        self,
        command: str | None = None,
        stdinText: str | None = None,
        *,
        environment: dict[str, str] | None = None,
        redirect: str = "",
    ) -> subprocess.CompletedProcess[str]:
        """Run one command with ``/bin/sh -c`` and the time limit of the entry.

        The default command is the entry's command for this interpreter and
        the file of the module. ``redirect`` applies to the whole command:
        ``<&-`` closes stdin and ``>&-`` closes stdout before it starts.
        """
        command = _entry() if command is None else command
        if redirect:
            command = f"{{ {command}; }} {redirect}"
        return subprocess.run(
            command,
            shell=True,
            input=stdinText,
            stdin=subprocess.DEVNULL if stdinText is None else None,
            capture_output=True,
            text=True,
            cwd=self.folder,
            env=os.environ.copy() if environment is None else environment,
            timeout=_ENTRY_TIMEOUT_SECONDS,
            check=False,
        )

    def assertPrintedTheInstructions(
        self, completed: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertEqual(
            (completed.returncode, completed.stdout, completed.stderr),
            (0, _EXPECTED_OUTPUT, ""),
        )


class InstructionTextTests(unittest.TestCase):
    def test_isShortPlainAsciiText(self) -> None:
        self.assertLess(len(INSTRUCTIONS), 600)
        self.assertTrue(INSTRUCTIONS.isascii())
        self.assertNotIn("\n", INSTRUCTIONS)
        # Claude Code reads hook output that starts with "{" as JSON.
        self.assertFalse(INSTRUCTIONS.startswith("{"))
        # A pipe takes a write of at most 512 bytes whole or not at all.
        self.assertLessEqual(len(_EXPECTED_OUTPUT.encode("ascii")), 512)

    def test_namesWhatToKeepForEverySession(self) -> None:
        self.assertTrue(INSTRUCTIONS.startswith("For this summary, keep: "))
        for kept in (
            "the user's goal in the user's own words",
            "the decisions that were made",
            "exact file paths and commands",
            "results that appeared only in tool output, such as numbers, ids, and errors",
            "what is still open",
        ):
            with self.subTest(kept=kept):
                # The list comes before the sentence about several topics.
                self.assertIn(kept, INSTRUCTIONS.split(" If the conversation ")[0])

    def test_separatesTheTopicsOnlyWhenThereIsMoreThanOne(self) -> None:
        sentences = INSTRUCTIONS.split(". ")
        self.assertIn(
            "If the conversation covers more than one separate topic or "
            "project, name each one, and write about each one separately, "
            "under its name, in every section that has something to report "
            "about it",
            sentences,
        )
        # No other sentence asks for a name or for separate parts.
        for sentence in sentences:
            if not sentence.startswith("If the conversation covers more than one"):
                with self.subTest(sentence=sentence[:30]):
                    self.assertNotIn("name each", sentence)
                    self.assertNotIn("separately", sentence)
                    self.assertNotIn("every section", sentence)

    def test_keepsATopicThatCameEarly(self) -> None:
        self.assertTrue(
            INSTRUCTIONS.endswith(
                " Do not drop a topic or shorten what you write about it "
                "because it came early."
            )
        )

    def test_saysNothingAboutAssistants(self) -> None:
        self.assertNotIn("assistant", INSTRUCTIONS.lower())


class CommandTests(_EntryTestCase):
    def test_printsTheInstructionsForBothTriggers(self) -> None:
        for trigger in ("auto", "manual"):
            with self.subTest(trigger=trigger):
                self.assertPrintedTheInstructions(
                    self.runCommand(stdinText=_hookInput(trigger))
                )

    def test_stdinClosed(self) -> None:
        self.assertPrintedTheInstructions(self.runCommand(redirect="<&-"))

    def test_stdinEmptyOrMalformed(self) -> None:
        inputs = {
            "empty": "",
            "notJson": "[PLACEHOLDER NOT JSON",
            "array": "[]",
            "otherEvent": json.dumps({"hook_event_name": "SessionStart"}),
            "instructionShaped": json.dumps(
                {
                    "hook_event_name": "PreCompact",
                    "custom_instructions": "[PLACEHOLDER INSTRUCTION-SHAPED TEXT]",
                }
            ),
        }
        for name, text in inputs.items():
            with self.subTest(stdin=name):
                self.assertPrintedTheInstructions(self.runCommand(stdinText=text))

    def test_emptyEnvironment(self) -> None:
        self.assertPrintedTheInstructions(
            self.runCommand(stdinText=_hookInput(), environment={})
        )

    def test_stdinThatStaysOpenDoesNotMakeTheCommandWait(self) -> None:
        """OpenSSL reads the file that ``OPENSSL_CONF`` names when it starts.

        With ``/dev/stdin`` there, a command that loads OpenSSL waits until
        stdin ends. This command loads no such module and reads no input.
        """
        process = subprocess.Popen(
            _entry(),
            shell=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.folder,
            env={**os.environ, "OPENSSL_CONF": "/dev/stdin"},
        )
        try:
            # stdin stays open, with nothing written, until the command ends.
            status = process.wait(timeout=_ENTRY_TIMEOUT_SECONDS)
            assert process.stdout is not None and process.stderr is not None
            printed = (status, process.stdout.read(), process.stderr.read())
        finally:
            process.kill()
            process.communicate()
        self.assertEqual(printed, (0, _EXPECTED_OUTPUT, ""))

    def test_stdoutClosedStillGivesStatusZero(self) -> None:
        completed = self.runCommand(stdinText=_hookInput(), redirect=">&-")
        self.assertEqual(
            (completed.returncode, completed.stdout, completed.stderr), (0, "", "")
        )

    def test_readerThatWentAwayStillGivesStatusZero(self) -> None:
        readEnd, writeEnd = os.pipe()
        # The read end is closed before the command starts: its write fails.
        os.close(readEnd)
        try:
            completed = subprocess.run(
                _entry(),
                shell=True,
                stdin=subprocess.DEVNULL,
                stdout=writeEnd,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self.folder,
                timeout=_ENTRY_TIMEOUT_SECONDS,
                check=False,
            )
        finally:
            os.close(writeEnd)
        self.assertEqual((completed.returncode, completed.stderr), (0, ""))

    def test_fullPipeGivesStatusZeroAndTheCommandDoesNotWait(self) -> None:
        """The pipe of stdout is full, and its reader stays open and reads nothing.

        The pipe gets no room during the run, so a command that waits for room
        does not end. This command ends, writes nothing, and leaves the pipe
        in blocking mode.
        """
        readEnd, writeEnd = os.pipe()
        try:
            os.set_blocking(writeEnd, False)
            filled = 0
            # The large writes fill most of the pipe. The writes of one byte
            # then fill it to the last byte.
            for size in (4096, 1):
                try:
                    while True:
                        filled += os.write(writeEnd, b"\0" * size)
                except BlockingIOError:
                    pass
            os.set_blocking(writeEnd, True)
            completed = subprocess.run(
                _entry(),
                shell=True,
                stdin=subprocess.DEVNULL,
                stdout=writeEnd,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self.folder,
                timeout=_ENTRY_TIMEOUT_SECONDS,
                check=False,
            )
            self.assertEqual((completed.returncode, completed.stderr), (0, ""))
            self.assertTrue(os.get_blocking(writeEnd))
            os.set_blocking(readEnd, False)
            held = b""
            try:
                while chunk := os.read(readEnd, 65536):
                    held += chunk
            except BlockingIOError:
                pass
            self.assertEqual(held, b"\0" * filled)
        finally:
            os.close(readEnd)
            os.close(writeEnd)


class FailureTests(_EntryTestCase):
    """No failure of the command gives exit status 2, which refuses a compaction."""

    def _script(self, name: str, source: str) -> Path:
        path = self.folder / name
        path.write_text(source, encoding="utf-8")
        return path

    def test_everyFailureGivesStatusZero(self) -> None:
        danglingLink = self.folder / "danglingLink"
        danglingLink.symlink_to("/placeholder/missing/bin/python")
        notExecutable = self._script("notExecutable", "[PLACEHOLDER NOT A PROGRAM]\n")
        notExecutable.chmod(0o644)
        commands = {
            "missingInterpreter": _entry(python="/placeholder/missing/bin/python"),
            "interpreterIsADanglingLink": _entry(python=str(danglingLink)),
            "interpreterIsNotExecutable": _entry(python=str(notExecutable)),
            "missingFile": _entry(script=self.folder / "placeholderMissing.py"),
            "exitStatusTwo": _entry(
                script=self._script("exitStatusTwo.py", "raise SystemExit(2)\n")
            ),
            "importError": _entry(
                script=self._script(
                    "importError.py", "import placeholderMissingModule\n"
                )
            ),
            "endedByASignal": _entry(
                script=self._script(
                    "endedByASignal.py",
                    "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n",
                )
            ),
        }
        for name, command in commands.items():
            with self.subTest(failure=name):
                completed = self.runCommand(command)
                self.assertEqual((completed.returncode, completed.stdout), (0, ""))

    def test_withoutTheGuardAMissingFileGivesStatusTwo(self) -> None:
        """The cases above reach status 0 through ``|| true`` and no other way."""
        self.assertTrue(ENTRY_COMMAND.endswith(_GUARD))
        commands = {
            "missingFile": _entry(script=self.folder / "placeholderMissing.py"),
            "exitStatusTwo": _entry(
                script=self._script("exitStatusTwo.py", "raise SystemExit(2)\n")
            ),
        }
        for name, command in commands.items():
            with self.subTest(failure=name):
                self.assertEqual(
                    self.runCommand(command.removesuffix(_GUARD)).returncode, 2
                )

    def test_startCodeOfThePackageDoesNotRun(self) -> None:
        """The file sits in a package whose start code exits with status 2."""
        package = self.folder / "memoryOs"
        package.mkdir()
        (package / "__init__.py").write_text("raise SystemExit(2)\n", encoding="utf-8")
        copied = Path(shutil.copy(_SCRIPT, package / _SCRIPT.name))
        self.assertPrintedTheInstructions(self.runCommand(_entry(script=copied)))

    def test_commandImportsOnlyModulesOfTheStandardLibrary(self) -> None:
        """``-X importtime`` lists on stderr each module that Python imports."""
        command = ENTRY_COMMAND.format(
            python=f"{shlex.quote(sys.executable)} -X importtime",
            script=shlex.quote(str(_SCRIPT)),
        )
        completed = self.runCommand(command)
        self.assertEqual(
            (completed.returncode, completed.stdout), (0, _EXPECTED_OUTPUT)
        )
        imported = {
            line.rsplit("|", 1)[1].strip()
            for line in completed.stderr.splitlines()
            if line.startswith("import time:") and "[us]" not in line
        }
        self.assertIn("os", imported)
        # ``-S``: the ``site`` module, which runs the ``.pth`` files, is absent.
        self.assertNotIn("site", imported)
        self.assertLessEqual(
            {name.split(".")[0] for name in imported}, sys.stdlib_module_names
        )


class ModuleTests(unittest.TestCase):
    def test_mainReturnsZero(self) -> None:
        readEnd, writeEnd = os.pipe()
        saved = os.dup(1)
        try:
            os.dup2(writeEnd, 1)
            status = preCompactInstructions.main()
        finally:
            os.dup2(saved, 1)
            os.close(saved)
            os.close(writeEnd)
        with os.fdopen(readEnd, "rb") as handle:
            written = handle.read()
        self.assertEqual((status, written), (0, _EXPECTED_OUTPUT.encode("ascii")))

    def test_moduleImportsOnlyOs(self) -> None:
        """The command opens no connection: it imports no module that can."""
        source = _SCRIPT.read_text(encoding="utf-8")
        imported: set[str] = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "relative import")
                imported.add(node.module or "")
        self.assertEqual(imported, {"os"})


if __name__ == "__main__":
    unittest.main()
