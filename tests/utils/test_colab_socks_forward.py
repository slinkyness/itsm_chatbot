"""Tests for utils/colab_socks_forward.py (Colab TCP -> SOCKS5 bridge).

Runs an in-process fake SOCKS5 server so no tailscaled is needed: the fake
performs the RFC 1928 no-auth CONNECT handshake, records the requested
destination, then echoes all payload bytes back.
"""

import socket
import struct
import threading

import pytest

from utils.colab_socks_forward import serve, socks5_connect
from tests.conftest import checked

TAILNET_HOST = "100.64.0.7"  # CGNAT-range placeholder for a tailnet node


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise OSError("peer closed early")
        buf += chunk
    return buf


class FakeSocks5Server:
    """Minimal SOCKS5 server: no-auth handshake, then echoes payload bytes.

    reply_code != 0 makes the CONNECT reply a failure (e.g. 0x05 = refused).
    """

    def __init__(self, reply_code: int = 0):
        self.reply_code = reply_code
        self.requests: list[tuple[str, int]] = []
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(8)
        self.port = self._srv.getsockname()[1]
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self):
        while True:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket):
        try:
            greeting = _recv_exact(conn, 2)
            assert greeting[0] == 0x05, "SOCKS5 greeting must use protocol version 5"
            _recv_exact(conn, greeting[1])  # offered auth methods
            conn.sendall(b"\x05\x00")

            ver, cmd, _rsv, atyp = _recv_exact(conn, 4)
            assert ver == 0x05 and cmd == 0x01, "the client's request must be SOCKS5 CONNECT (cmd=0x01)"
            if atyp == 0x01:
                host = socket.inet_ntoa(_recv_exact(conn, 4))
            elif atyp == 0x03:
                ln = _recv_exact(conn, 1)[0]
                host = _recv_exact(conn, ln).decode()
            else:
                raise AssertionError(f"unexpected ATYP {atyp}")
            port = struct.unpack(">H", _recv_exact(conn, 2))[0]
            self.requests.append((host, port))

            conn.sendall(bytes([0x05, self.reply_code, 0x00, 0x01]) + b"\x00" * 6)
            if self.reply_code != 0:
                conn.close()
                return
            while True:  # echo mode
                data = conn.recv(65536)
                if not data:
                    break
                conn.sendall(data)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self._srv.close()


def _start_forwarder(socks_port: int, dest: tuple[str, int]) -> int:
    """Run serve() on an ephemeral port in a daemon thread; return the bound port."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    listen_port = probe.getsockname()[1]
    probe.close()

    ready = threading.Event()
    threading.Thread(
        target=serve,
        args=("127.0.0.1", listen_port, "127.0.0.1", socks_port, dest[0], dest[1]),
        kwargs={"ready": ready},
        daemon=True,
    ).start()
    assert ready.wait(5), "forwarder did not start listening"
    return listen_port


def test_round_trip_through_forwarder():
    violations: list[str] = []
    fake = FakeSocks5Server()
    try:
        port = _start_forwarder(fake.port, (TAILNET_HOST, 5432))
        with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
            c.sendall(b"SELECT 1;")
            with checked(violations, "bytes_sent_by_client_echo_back"):
                if not (_recv_exact(c, 9) == b"SELECT 1;"):
                    violations.append("bytes_sent_by_client_echo_back: bytes sent by the client must echo back unmodified")
            c.sendall(b"more bytes")
            with checked(violations, "second_write_on_same_connection_also"):
                if not (_recv_exact(c, 10) == b"more bytes"):
                    violations.append("second_write_on_same_connection_also: a second write on the same connection must also round-trip")
        with checked(violations, "forwarder_connect_configured_destination"):
            if not (fake.requests == [(TAILNET_HOST, 5432)]):
                violations.append("forwarder_connect_configured_destination: the forwarder must CONNECT to the configured destination host/port, not the SOCKS proxy's own address")
    finally:
        fake.close()

    if violations:
        raise AssertionError(
            f"Validation def round_trip_through_forwarder failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_connect_failure_closes_client_cleanly():
    fake = FakeSocks5Server(reply_code=0x05)  # connection refused
    try:
        port = _start_forwarder(fake.port, (TAILNET_HOST, 5432))
        with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
            c.settimeout(5)
            assert c.recv(1) == b"", (
                "a SOCKS5 CONNECT refusal must close the client connection cleanly, not send any payload bytes"
            )
    finally:
        fake.close()


def test_socks5_connect_encodes_destination_address_ipv4_and_domain():
    violations: list[str] = []
    fake = FakeSocks5Server()
    try:
        s = socks5_connect("127.0.0.1", fake.port, TAILNET_HOST, 15432)
        s.close()
        with checked(violations, "ipv4_destination_encoded_via_atyp_0x01"):
            if not (fake.requests == [(TAILNET_HOST, 15432)]):
                violations.append("ipv4_destination_encoded_via_atyp_0x01: an IPv4 destination must be encoded via the ATYP=0x01 branch and decoded back to the same address")
    finally:
        fake.close()

    fake = FakeSocks5Server()
    try:
        s = socks5_connect("127.0.0.1", fake.port, "desktop-example.tailnet.ts.net", 5432)
        s.close()
        with checked(violations, "hostname_destination_encoded_via_atyp"):
            if not (fake.requests == [("desktop-example.tailnet.ts.net", 5432)]):
                violations.append("hostname_destination_encoded_via_atyp: a hostname destination must be encoded via the ATYP=0x03 domain-name branch and decoded back unchanged")
    finally:
        fake.close()

    if violations:
        raise AssertionError(
            f"Validation def socks5_connect_encodes_destination_address_ipv4_and_domain failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_socks5_connect_raises_on_refusal():
    fake = FakeSocks5Server(reply_code=0x02)  # not allowed by ruleset
    try:
        with pytest.raises(OSError, match="reply code 2"):
            socks5_connect("127.0.0.1", fake.port, TAILNET_HOST, 5432)
    finally:
        fake.close()
