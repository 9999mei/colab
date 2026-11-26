"""How an ended process is described: its exit code, or the signal that ended it (stdlib only).

One wording for the agent's engine processes and for the manager's own launch process.
"""

from __future__ import annotations

import signal


def describe_exit(returncode: int) -> str:
    """Popen.returncode as text; a negative value is the signal that ended the process.

    SIGKILL is named as the usual sign of the system ending a process for lack of memory, which an exit
    code never is: a kill cannot be caught, so the process leaves no message of its own.
    """
    if returncode >= 0:
        return f"退出码 {returncode}"
    num = -returncode
    try:
        name = signal.Signals(num).name
    except ValueError:
        return f"被信号 {num} 终止"
    hint = "（常见原因：内存不足被系统终止，或被外部强制结束）" if num == signal.SIGKILL else ""
    return f"被信号 {name}（{num}）终止{hint}"
