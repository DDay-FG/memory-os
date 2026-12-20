"""Keep the live memory bank and its credential outside Python test calls."""
import os
import pwd
import sys
from pathlib import Path

_REAL_KEY = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".config/memoryCapture/hindsightApiKey"
_LIVE_HOST = os.environ.get("MEMORY_OS_LIVE_HOST", "").strip()


def _guardMemoryServer(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        if name.endswith("hindsightApiKey") and Path(name).resolve() == _REAL_KEY.resolve():
            raise AssertionError("test attempted to open the live memory key")
    if event == "socket.connect" and _LIVE_HOST:
        address = args[1]
        if isinstance(address, tuple) and address[0] == _LIVE_HOST:
            raise AssertionError("test attempted to reach the live memory server")


sys.addaudithook(_guardMemoryServer)
