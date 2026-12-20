"""PreCompact hook command: add instructions to the summary of a compaction.

Claude Code starts this command before it compacts a session. The entry in the
``hooks.PreCompact`` list of ``~/.claude/settings.json`` runs this file by its
path, in the form of ``ENTRY_COMMAND``::

    <python> -I -S <path of this file> || true

A compaction replaces the earlier conversation with one summary. In a session
that covers several projects, that summary loses the topics that came early.
Claude Code adds the stdout of a PreCompact hook to the instructions for the
summary. Read in the hook description and the hook code of Claude Code 2.1.335
to 2.1.337, and seen in runs of those versions:

- Claude Code starts the command of an entry with ``/bin/sh -c``.
- Exit status 0: stdout is added to the instructions, at most 10,000
  characters.
- Exit status 2: Claude Code blocks the compaction.
- Any other exit status: the user sees stderr and the compaction runs.
- A hook with no ``timeout`` in its entry can run for 600 seconds, and the
  compaction waits for it.

The command prints ``INSTRUCTIONS`` and one line end, and exits with status 0.
It reads no input, no file, and no setting, and it opens no connection: the
text and the status are the same for every hook input and every environment.

The command must not refuse a compaction and must not make one wait:

- ``|| true`` gives status 0 when the interpreter or this file is missing,
  when Python stops with an error, and when a signal ends Python. Python exits
  with status 2 when it cannot open a script file. Without ``|| true``, Claude
  Code reads that status as a refusal of the compaction.
- The entry runs the file by its path and not with ``-m``. With ``-m``, Python
  runs ``memoryOs/__init__.py`` first, and that file imports the encrypted
  journal and OpenSSL. This file imports only ``os``.
- ``-I`` keeps the environment variables of Python and the folder of this file
  away from the import path. ``-S`` skips the ``site`` module, so no ``.pth``
  file of the virtual environment runs.
- The write does not wait. When stdout is closed, when its reader went away,
  or when its pipe is full, the command prints nothing and still exits with
  status 0.
- The entry sets ``timeout`` to 5 seconds. In a run of Claude Code 2.1.337, a
  command that was still running after 5 seconds was stopped, and the
  compaction ran without the text.
"""

import os

# The command of the settings entry. ``python`` and ``script`` are absolute
# paths. The tests run the command in this form.
ENTRY_COMMAND = "{python} -I -S {script} || true"

# The list of things to keep applies to every session. The request to name and
# separate the topics applies only when there is more than one topic. In checks
# on 2026-12-05 with the smallest model, 6 of 6 summaries of a session with two
# topics named topics and wrote about them separately (5 named the two topics,
# and 1 divided one of them in two). 3 of 3 summaries of a session with one
# topic had no division, no repeated part, and no second topic.
INSTRUCTIONS = (
    "For this summary, keep: the user's goal in the user's own words; the "
    "decisions that were made; exact file paths and commands; results that "
    "appeared only in tool output, such as numbers, ids, and errors; and what "
    "is still open. If the conversation covers more than one separate topic "
    "or project, name each one, and write about each one separately, under "
    "its name, in every section that has something to report about it. Do "
    "not drop a topic or shorten what you write about it because it came "
    "early."
)
_OUTPUT = (INSTRUCTIONS + "\n").encode("ascii")


def main() -> int:
    """Print the instructions. The exit status is 0 in every case."""
    try:
        blocking = os.get_blocking(1)
        # A write to a full pipe waits for room. In non-blocking mode it fails
        # at once, and the output is small enough (at most 512 bytes) for a
        # pipe to take all of it or none of it.
        os.set_blocking(1, False)
        try:
            # One call sends the bytes and leaves nothing in a buffer. Python
            # flushes a buffered stdout when it exits, and a flush that fails
            # there gives exit status 120.
            os.write(1, _OUTPUT)
        finally:
            # The shell that started this command has the same stdout.
            os.set_blocking(1, blocking)
    except OSError:
        # stdout is closed, its reader went away, or its pipe is full: there
        # is no place for the text, and the compaction runs without it.
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
