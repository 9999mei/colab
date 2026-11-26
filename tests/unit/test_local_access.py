"""Unit tests for manager/local_access.py: the admission rule and the request rule, as pure functions."""

from __future__ import annotations

import unittest

from manager.local_access import NOT_SERVED, ORIGIN_MISSING, is_lan, is_loopback, refusal, serves

P = 8123
LAN = "10.0.0.5"


class TestAdmission(unittest.TestCase):
    def test_loopback_is_always_served(self) -> None:
        for arrival in ("127.0.0.1", "127.255.255.254"):
            for lan_enabled in (False, True):
                self.assertTrue(serves(arrival, lan_enabled), (arrival, lan_enabled))
            self.assertTrue(is_loopback(arrival))

    def test_the_three_private_ranges_are_served_only_while_on(self) -> None:
        for arrival in (
            "10.0.0.0", "10.255.255.255", "172.16.0.0", "172.31.255.255", "192.168.0.1", "192.168.255.255",
        ):
            self.assertTrue(is_lan(arrival), arrival)
            self.assertTrue(serves(arrival, True), arrival)
            self.assertFalse(serves(arrival, False), arrival)

    def test_everything_else_is_never_served(self) -> None:
        for arrival in (
            "172.15.255.255",  # just below 172.16/12
            "172.32.0.0",  # just above it
            "169.254.1.1",  # link-local
            "100.64.0.1",  # shared address space (carrier NAT, many VPNs)
            "8.8.8.8",  # public
            "192.0.2.20",  # documentation range: ipaddress calls it private, the rule does not
            "0.0.0.0",
            "::1",
            "fe80::1",
            "::ffff:10.0.0.1",
            "",
        ):
            self.assertFalse(is_lan(arrival), arrival)
            for lan_enabled in (False, True):
                self.assertFalse(serves(arrival, lan_enabled), (arrival, lan_enabled))


def _refusal(arrival: str, headers: dict[str, str], *, lan_enabled: bool = True, origin_required: bool = False) -> str | None:
    return refusal(
        arrival, P, headers.get("Host"), headers.get("Origin"), lan_enabled, origin_required=origin_required
    )


class TestRequestRule(unittest.TestCase):
    def test_loopback_rows_of_the_former_instance_guard(self) -> None:
        ok = [
            ({"Host": f"127.0.0.1:{P}"}, False),
            ({"Host": f"localhost:{P}"}, False),
            ({"Host": f"127.0.0.1:{P}", "Origin": f"http://127.0.0.1:{P}"}, False),
            ({"Host": f"LOCALHOST:{P}", "Origin": f"http://localhost:{P}"}, False),
            ({"Host": f"localhost:{P}", "Origin": f"http://localhost:{P}"}, True),  # a WebSocket upgrade
        ]
        refused = [
            ({"Host": f"evil.example:{P}"}, False),
            ({"Host": f"127.0.0.1:{P + 1}"}, False),
            ({"Host": f"192.168.1.5:{P}"}, False),
            ({"Host": f"127.0.0.1:{P}", "Origin": f"http://localhost:{P}"}, False),  # cross-site for ComfyUI too
            ({"Host": f"127.0.0.1:{P}", "Origin": "http://127.0.0.1:8766"}, False),  # the manager page
            ({"Host": f"127.0.0.1:{P}", "Origin": "null"}, False),
            ({"Host": f"127.0.0.1:{P}"}, True),  # an upgrade without Origin
            ({}, False),
        ]
        for lan_enabled in (False, True):
            for headers, required in ok:
                self.assertIsNone(
                    _refusal("127.0.0.1", headers, lan_enabled=lan_enabled, origin_required=required), headers
                )
            for headers, required in refused:
                self.assertIsNotNone(
                    _refusal("127.0.0.1", headers, lan_enabled=lan_enabled, origin_required=required), headers
                )

    def test_loopback_pair_the_former_page_rule_accepted_is_refused(self) -> None:
        # The page used to accept either loopback Origin with either loopback Host; the one rule does not.
        self.assertIsNotNone(_refusal("127.0.0.1", {"Host": f"127.0.0.1:{P}", "Origin": f"http://localhost:{P}"}))
        self.assertIsNotNone(_refusal("127.0.0.1", {"Host": f"localhost:{P}", "Origin": f"http://127.0.0.1:{P}"}))

    def test_lan_rows(self) -> None:
        ok = [
            ({"Host": f"{LAN}:{P}"}, False),
            ({"Host": f"{LAN}:{P}", "Origin": f"http://{LAN}:{P}"}, False),
            ({"Host": f"{LAN}:{P}", "Origin": f"http://{LAN}:{P}"}, True),
        ]
        refused = [
            ({"Host": f"localhost:{P}"}, False),
            ({"Host": f"127.0.0.1:{P}"}, False),
            ({"Host": f"10.0.0.6:{P}"}, False),  # another private address of the network
            ({"Host": f"{LAN}:{P + 1}"}, False),
            ({"Host": f"evil.example:{P}"}, False),  # a rebinding website
            ({"Host": f"{LAN}:{P}", "Origin": "http://evil.example"}, False),
            ({"Host": f"{LAN}:{P}", "Origin": "null"}, False),
            ({"Host": f"{LAN}:{P}"}, True),
        ]
        for headers, required in ok:
            self.assertIsNone(_refusal(LAN, headers, origin_required=required), headers)
        for headers, required in refused:
            self.assertIsNotNone(_refusal(LAN, headers, origin_required=required), headers)

    def test_the_setting_is_an_input_of_every_request(self) -> None:
        headers = {"Host": f"{LAN}:{P}", "Origin": f"http://{LAN}:{P}"}
        self.assertIsNone(_refusal(LAN, headers, lan_enabled=True))
        self.assertEqual(_refusal(LAN, headers, lan_enabled=False), NOT_SERVED)
        self.assertEqual(_refusal("100.64.0.1", {"Host": f"100.64.0.1:{P}"}), NOT_SERVED)

    def test_reason_texts(self) -> None:
        self.assertEqual(
            _refusal("127.0.0.1", {"Host": "evil.example:1"}),
            f"Host 'evil.example:1' 不是 127.0.0.1:{P} 或 localhost:{P}",
        )
        self.assertEqual(_refusal(LAN, {"Host": f"localhost:{P}"}), f"Host 'localhost:{P}' 不是到达地址 {LAN}:{P}")
        self.assertEqual(_refusal(LAN, {"Host": f"{LAN}:{P}"}, origin_required=True), ORIGIN_MISSING)
        self.assertEqual(
            _refusal(LAN, {"Host": f"{LAN}:{P}", "Origin": "http://evil.example"}),
            f"Origin 'http://evil.example' 不是 http://{LAN}:{P}",
        )


if __name__ == "__main__":
    unittest.main()
