"""The agent's lock as the VM scripts read it: its key in the kernel's lock table, and a process holding it."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path


def lock_key(path: Path) -> str:
    """`MAJ:MIN:INODE` as /proc/locks prints a file's lock (major and minor in hex, inode in decimal)."""
    st = os.stat(path)
    return "%02x:%02x:%d" % (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)


def hold_flock(test: unittest.TestCase, path: Path) -> subprocess.Popen:
    """A child process holding an exclusive flock on `path` (as the agent holds agent.lock) until the test
    ends; returned once it holds it."""
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import fcntl, sys, time\n"
         "f = open(sys.argv[1], 'a+')\n"
         "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
         "print('locked', flush=True)\n"
         "time.sleep(120)\n",
         str(path)],
        stdout=subprocess.PIPE, text=True,
    )
    test.addCleanup(holder.wait)
    test.addCleanup(holder.kill)
    test.assertEqual(holder.stdout.readline().strip(), "locked")
    return holder
