"""TCP -> SOCKS5 forwarder for Colab sessions running tailscaled in userspace mode.

Colab containers have no /dev/net/tun, so tailscaled runs with
``--tun=userspace-networking --socks5-server=localhost:1055``. In that mode there is
no network interface: programs cannot dial tailnet ``100.x`` addresses directly and
must go through the SOCKS5 proxy, which psycopg2/SQLAlchemy cannot do. This script
bridges the gap: it listens on a plain local TCP port and relays every connection
through the SOCKS5 proxy to a fixed tailnet destination, so the home Postgres
appears as ``localhost:5432`` and the standard ``.env`` works unchanged.

Usage (on Colab, after ``tailscale up``):

    python utils/colab_socks_forward.py --listen 5432 --dest <tailnet-ip>:5432 --socks 1055

Stdlib-only by design: no PySocks/proxy dependency to install on the VM.
"""

from __future__ import annotations

import argparse
import ipaddress
import socket
import struct
import sys
import threading
import time


def _log(msg: str) -> None:
    print(f"[socks-forward] {msg}", file=sys.stderr, flush=True)


def socks5_connect(
    socks_host: str, socks_port: int, dest_host: str, dest_port: int
) -> socket.socket:
    """Open a socket through a SOCKS5 proxy (no-auth) to dest_host:dest_port.

    Implements just the RFC 1928 no-auth CONNECT handshake. Raises OSError on any
    handshake failure so callers can close the client side cleanly.
    """
    sock = socket.create_connection((socks_host, socks_port), timeout=10)
    try:
        # Greeting: version 5, one auth method offered: 0x00 (no auth)
        sock.sendall(b"\x05\x01\x00")
        resp = _recv_exact(sock, 2)
        if resp != b"\x05\x00":
            raise OSError(f"SOCKS5 greeting rejected: {resp!r}")

        # CONNECT request: prefer literal IPv4 (ATYP=1), else domain name (ATYP=3)
        try:
            addr_bytes = b"\x01" + ipaddress.IPv4Address(dest_host).packed
        except ValueError:
            host_b = dest_host.encode("idna")
            addr_bytes = b"\x03" + bytes([len(host_b)]) + host_b
        sock.sendall(b"\x05\x01\x00" + addr_bytes + struct.pack(">H", dest_port))

        # Reply: VER REP RSV ATYP BND.ADDR BND.PORT
        head = _recv_exact(sock, 4)
        if head[1] != 0x00:
            raise OSError(f"SOCKS5 CONNECT failed, reply code {head[1]}")
        atyp = head[3]
        if atyp == 0x01:
            _recv_exact(sock, 4 + 2)
        elif atyp == 0x03:
            ln = _recv_exact(sock, 1)[0]
            _recv_exact(sock, ln + 2)
        elif atyp == 0x04:
            _recv_exact(sock, 16 + 2)
        else:
            raise OSError(f"SOCKS5 reply with unknown ATYP {atyp}")
        sock.settimeout(None)
        return sock
    except BaseException:
        sock.close()
        raise


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise OSError("SOCKS5 proxy closed connection mid-handshake")
        buf += chunk
    return buf


def _pump(src: socket.socket, dst: socket.socket) -> None:
    """Copy bytes src -> dst until EOF, then half-close dst's write side."""
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _handle_client(
    client: socket.socket,
    peer: tuple,
    socks_host: str,
    socks_port: int,
    dest_host: str,
    dest_port: int,
) -> None:
    try:
        upstream = socks5_connect(socks_host, socks_port, dest_host, dest_port)
    except OSError as e:
        _log(f"{peer[0]}:{peer[1]} -> {dest_host}:{dest_port} FAILED: {e}")
        client.close()
        return
    _log(f"{peer[0]}:{peer[1]} -> {dest_host}:{dest_port} connected")
    t = threading.Thread(target=_pump, args=(upstream, client), daemon=True)
    t.start()
    _pump(client, upstream)
    t.join()
    client.close()
    upstream.close()
    _log(f"{peer[0]}:{peer[1]} closed")


def serve(
    listen_host: str,
    listen_port: int,
    socks_host: str,
    socks_port: int,
    dest_host: str,
    dest_port: int,
    ready: threading.Event | None = None,
) -> None:
    """Accept-loop; blocks forever. ``ready`` is set once the listener is bound (tests)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((listen_host, listen_port))
    srv.listen(64)
    _log(
        f"listening on {listen_host}:{listen_port}, forwarding to {dest_host}:{dest_port} "
        f"via socks5://{socks_host}:{socks_port}"
    )
    if ready is not None:
        ready.set()
    while True:
        client, peer = srv.accept()
        threading.Thread(
            target=_handle_client,
            args=(client, peer, socks_host, socks_port, dest_host, dest_port),
            daemon=True,
        ).start()


def main() -> None:
    """Parse CLI args and run the forwarder loop until interrupted, reconnecting
    on failure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listen", type=int, default=5432, help="local port to listen on")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument(
        "--dest", required=True, help="tailnet destination host:port, e.g. <tailnet-ip>:5432"
    )
    parser.add_argument("--socks", type=int, default=1055, help="tailscaled SOCKS5 port")
    parser.add_argument("--socks-host", default="127.0.0.1")
    args = parser.parse_args()

    dest_host, _, dest_port_s = args.dest.rpartition(":")
    if not dest_host or not dest_port_s.isdigit():
        parser.error(f"--dest must be host:port, got {args.dest!r}")

    while True:
        try:
            serve(
                args.listen_host,
                args.listen,
                args.socks_host,
                args.socks,
                dest_host,
                int(dest_port_s),
            )
        except OSError as e:
            _log(f"listener died ({e}); retrying in 2s")
            time.sleep(2)


if __name__ == "__main__":
    main()
