"""极简 HTTP CONNECT 代理：把 github.com:443 固定转发到一个可达的 GitHub IP。

背景：本机 DNS 解析出的 github.com 地址偶尔不可达（但 api.github.com 正常），
而 git 没有 curl 的 --resolve 选项，无法指定 IP。
于是起一个本地 CONNECT 代理，把整个连接转发到另一台可达的 GitHub 前端 IP，
TLS 仍然是端到端的（SNI = github.com），证书校验不受影响。

用法（一般由 tools/gh_push.ps1 自动调用）：
    python tools/gh_proxy.py [目标IP] [端口]
默认：140.82.113.3:443，本地监听 127.0.0.1:18080。
"""
from __future__ import annotations

import socket
import sys
import threading

TARGET = sys.argv[1] if len(sys.argv) > 1 else "140.82.113.3"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 443
LISTEN = ("127.0.0.1", 18080)


def pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass


def read_head(sock: socket.socket) -> bytes:
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    return buf


def handle(client: socket.socket) -> None:
    head = read_head(client)
    first = head.split(b"\r\n", 1)[0].decode("latin-1")
    if not first.upper().startswith("CONNECT"):
        client.close()
        return
    upstream = socket.create_connection((TARGET, PORT), timeout=30)
    client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
    threading.Thread(target=pipe, args=(client, upstream), daemon=True).start()
    pipe(upstream, client)


def main() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(LISTEN)
    srv.listen(16)
    print("proxy %s:%d -> %s:%d" % (*LISTEN, TARGET, PORT), flush=True)
    while True:
        client, _ = srv.accept()
        threading.Thread(target=handle, args=(client,), daemon=True).start()


if __name__ == "__main__":
    main()
