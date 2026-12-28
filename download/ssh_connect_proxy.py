#!/usr/bin/env python3
"""Minimal local HTTP proxy that tunnels every connection through ssh.

Lets a machine outside CERN reach CDS (or any CERN-internal host) via a
machine that IS on CERN's network: the proxy listens on 127.0.0.1 and
spawns, for each connection,

    ssh -q -W <host>:<port> <spec>

so the destination server sees the traffic coming from the CERN machine
(exactly what you want for CDS' Anubis anti-bot layer, which keys on the
source IP).  The tunnel carries raw TCP, so TLS stays end-to-end between
your local script and CDS and certificates verify normally.  Stdlib only.

Usage:
    python3 ssh_connect_proxy.py --spec "login@cbox"      # listens on :8888
    python3 export_cds_pdfs.py "CERN Published Articles" \
        --outputDir cds_pdfs --proxy http://127.0.0.1:8888

--spec may contain extra ssh arguments, e.g.
    --spec "login@cbox -o ServerAliveInterval=30"
    --spec "-J login@bastion login@cbox"

Alternative (classic dynamic/SOCKS5 tunnel; needs `pip install pysocks`):
    ssh -N -D 1080 login@cbox
    python3 export_cds_pdfs.py ... --proxy socks5h://127.0.0.1:1080
"""

from __future__ import annotations

import argparse
import os
import shlex
import socket
import socketserver
import subprocess
import sys
import threading
import urllib.parse


class _ProcPipe:
    """socket-like interface over the stdin/stdout of a tunnel process.

    Reading goes through os.read on the raw fd: BufferedReader.read(n) would
    block until exactly n bytes or EOF, stalling small keep-alive responses
    until the remote closes the connection.
    """

    def __init__(self, proc):
        self.proc = proc
        self.rfd = proc.stdout.fileno()
        self.wfile = proc.stdin

    def recv(self, size):
        try:
            return os.read(self.rfd, size)
        except OSError:
            return b""

    def sendall(self, data):
        self.wfile.write(data)
        self.wfile.flush()

    def close_write(self):
        try:
            self.wfile.close()
        except OSError:
            pass

    def close(self):
        for stream in (self.wfile, self.proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        for method in ("terminate", "kill"):
            try:
                getattr(self.proc, method)()
                break
            except (OSError, AttributeError):
                continue
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def ssh_connect(spec):
    """Return a connect(host, port) that opens an `ssh -W` tunnel."""

    def connect(host, port):
        cmd = ["ssh", "-q", "-W", f"{host}:{port}", *shlex.split(spec)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return _ProcPipe(proc)

    return connect


def _split_target(target, default_port=80):
    host, sep, port = target.rpartition(":")
    if not sep:
        return target, default_port
    return host, int(port)


def _split_uri(uri):
    parsed = urllib.parse.urlsplit(uri)
    path = parsed.path or "/"
    if parsed.query:
        path += f"?{parsed.query}"
    return parsed.hostname, parsed.port or 80, path


def _read_request_head(client, limit=65536):
    buf = b""
    while b"\r\n\r\n" not in buf and len(buf) < limit:
        chunk = client.recv(65536)
        if not chunk:
            return None
        buf += chunk
    return buf


def _pump(a, b):
    """Copy bytes between two socket-like objects until both directions EOF."""

    def copy(src, dst):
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
                dst.close_write()
            except (OSError, AttributeError):
                pass

    threads = [
        threading.Thread(target=copy, args=(a, b), daemon=True),
        threading.Thread(target=copy, args=(b, a), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        client = self.request
        pipe = None
        try:
            client.settimeout(60)
            head = _read_request_head(client)
            if not head:
                return
            first_line, _, rest = head.partition(b"\r\n")
            parts = first_line.decode("latin-1").split()
            if len(parts) < 2:
                return
            method, target = parts[0], parts[1]
            if method == "CONNECT":
                host, port = _split_target(target)
            elif target.lower().startswith(("http://", "https://")):
                # absolute-form request (http:// targets): connect on the
                # server side and rewrite to origin form.
                host, port, path = _split_uri(target)
            else:
                client.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                return
            pipe = self.server.connect(host, port)
            if method == "CONNECT":
                client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            else:
                pipe.sendall(f"{method} {path} HTTP/1.1\r\n{rest.decode('latin-1')}".encode("latin-1"))
            client.settimeout(None)
            _pump(client, pipe)
        except (OSError, ValueError):
            pass
        finally:
            if pipe is not None:
                pipe.close()


class ConnectProxyServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, connect):
        self.connect = connect
        super().__init__(address, _Handler)


def start(connect, bind="127.0.0.1", port=0):
    """Start the proxy in a daemon thread; return (server, proxy_url)."""
    server = ConnectProxyServer((bind, port), connect)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{bind}:{server.server_address[1]}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--spec",
        required=True,
        help='ssh arguments after "-W <host>:<port>", e.g. "login@cbox"',
    )
    parser.add_argument("--bind", default="127.0.0.1", help="local bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8888, help="local port (default 8888)")
    args = parser.parse_args(argv)
    try:
        server = ConnectProxyServer((args.bind, args.port), ssh_connect(args.spec))
    except OSError as error:
        print(f"error: cannot bind {args.bind}:{args.port}: {error}", file=sys.stderr)
        return 1
    print(
        f"CONNECT proxy: http://{args.bind}:{args.port}  ->  "
        f"ssh -q -W <host>:<port> {args.spec}",
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
