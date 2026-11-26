"""Unit tests for manager/netinfo.py: the loopback probe a fixed-port listener runs before binding."""

from __future__ import annotations

import errno
import socket
import unittest

from manager.netinfo import loopback_answers


class _FakeSocket:
    """Stands in for the probe's socket where a real one cannot be made to time out or fail on demand."""

    def __init__(self, error: OSError) -> None:
        self.error = error
        self.timeout: float | None = None
        self.closed = False

    def settimeout(self, value: float) -> None:
        self.timeout = value

    def connect(self, _address: tuple[str, int]) -> None:
        raise self.error

    def close(self) -> None:
        self.closed = True


class TestLoopbackProbe(unittest.TestCase):
    def test_a_listener_answers_and_receives_no_byte(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            self.assertTrue(loopback_answers(listener.getsockname()[1]))
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                self.assertEqual(conn.recv(1), b"")

    def test_a_port_no_socket_holds_is_refused(self) -> None:
        # A port the OS just handed out and that is free again. (A port held by a socket that is bound but
        # not listening is no test of "free": macOS drops a SYN to it instead of refusing, so the probe
        # waits out its timeout and calls the port held; Linux refuses.)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_target:
            probe_target.bind(("127.0.0.1", 0))
            port = probe_target.getsockname()[1]
        self.assertFalse(loopback_answers(port))

    def test_an_unanswered_connect_counts_as_held(self) -> None:
        fake = _FakeSocket(TimeoutError("timed out"))
        self.assertTrue(loopback_answers(1, timeout_s=0.5, socket_factory=lambda: fake))
        self.assertEqual(fake.timeout, 0.5)
        self.assertTrue(fake.closed)

    def test_any_other_error_is_raised(self) -> None:
        fake = _FakeSocket(OSError(errno.EADDRNOTAVAIL, "Can't assign requested address"))
        with self.assertRaises(OSError) as ctx:
            loopback_answers(1, socket_factory=lambda: fake)
        self.assertEqual(ctx.exception.errno, errno.EADDRNOTAVAIL)
        self.assertTrue(fake.closed)


if __name__ == "__main__":
    unittest.main()
