#!/usr/bin/env python3
"""Provenance: written in this repository for PR-MEM-2D's corpus c3, 2026-12-21.

A work session runs in a network namespace of its own: it has a private loopback (tests that
open local sockets run as they do on a developer's machine) and no route to anything else, so
the agent's shell can reach neither the network nor this machine's credential proxy. The one
door is the relay: this script carries TCP between the session's loopback and the relay on
the host's loopback through a unix socket, which the two namespaces share by the filesystem.

  mem_corpus_c3_bridge.py up                 bring the namespace's loopback up (as root)
  mem_corpus_c3_bridge.py in PORT SOCKET     in the session: listen on 127.0.0.1:PORT, forward to SOCKET
  mem_corpus_c3_bridge.py out SOCKET PORT    on the host: listen on SOCKET, forward to 127.0.0.1:PORT
  mem_corpus_c3_bridge.py probe PORT         exit 0 once 127.0.0.1:PORT is listening
"""
import fcntl
import os
import socket
import struct
import sys
import threading


def up():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ifr = struct.pack("16sH14s", b"lo", 0, b"")
    flags = struct.unpack("16sH14s", fcntl.ioctl(s, 0x8913, ifr))[1]  # SIOCGIFFLAGS
    fcntl.ioctl(s, 0x8914, struct.pack("16sH14s", b"lo", flags | 1, b""))  # SIOCSIFFLAGS, IFF_UP


def pump(a, b):
    try:
        while True:
            data = a.recv(65536)
            if not data:
                break
            b.sendall(data)
    except OSError:
        pass
    finally:
        try:
            b.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def serve(listener, dial):
    while True:
        conn, _ = listener.accept()
        try:
            peer = dial()
        except OSError:
            conn.close()
            continue
        threading.Thread(target=pump, args=(conn, peer), daemon=True).start()
        threading.Thread(target=pump, args=(peer, conn), daemon=True).start()


def main():
    mode = sys.argv[1]
    if mode == "up":
        up()
    elif mode == "probe":
        try:
            socket.create_connection(("127.0.0.1", int(sys.argv[2])), 1).close()
        except OSError:
            sys.exit(1)
    elif mode == "in":
        port, path = int(sys.argv[2]), sys.argv[3]
        ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ls.bind(("127.0.0.1", port))
        ls.listen(64)

        def dial():
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(path)
            return s
        serve(ls, dial)
    elif mode == "out":
        path, port = sys.argv[2], int(sys.argv[3])
        if os.path.exists(path):
            os.unlink(path)
        ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        ls.bind(path)
        os.chmod(path, 0o600)
        ls.listen(64)
        serve(ls, lambda: socket.create_connection(("127.0.0.1", port)))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
