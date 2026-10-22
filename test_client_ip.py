"""The rate limiter must key on the real client, not Cloud Run's proxy and not
an address the caller made up (2026-10-22: every public caller shared the
proxy's address, 169.254.169.126)."""
import asyncio
import pathlib
import re
import unittest

from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

# The real setting, from the CMD line (comments may quote other values).
_CMD = next(l for l in pathlib.Path(__file__).with_name("Dockerfile").read_text().splitlines() if l.startswith("CMD "))
TRUSTED = re.search(r"--forwarded-allow-ips=(\S+)", _CMD).group(1)


def client_seen(peer: str, xff: str | None) -> str:
    seen = {}

    async def app(scope, receive, send):
        seen["client"] = scope["client"][0]

    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    scope = {"type": "http", "client": (peer, 1234), "headers": headers, "scheme": "http"}
    asyncio.run(ProxyHeadersMiddleware(app, trusted_hosts=TRUSTED)(scope, None, None))
    return seen["client"]


class ClientAddress(unittest.TestCase):
    def test_never_trusts_everyone(self):
        self.assertNotEqual(TRUSTED.strip("'\""), "*")

    def test_real_client_behind_cloud_run(self):
        # Google's front end appends the real client after anything the caller sent.
        self.assertEqual(client_seen("169.254.169.126", "198.51.100.9"), "198.51.100.9")

    def test_a_spoofed_leftmost_address_is_ignored(self):
        self.assertEqual(client_seen("169.254.169.126", "203.0.113.77, 198.51.100.9"), "198.51.100.9")

    def test_a_direct_caller_cannot_set_its_address(self):
        self.assertEqual(client_seen("198.51.100.9", "203.0.113.77"), "198.51.100.9")


if __name__ == "__main__":
    unittest.main()
