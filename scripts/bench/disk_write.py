"""How fast a disk takes files of 20 MB, with and without the sync a spill made (PR-SPILL-STEP). Usage: disk_write.py <dir>"""
import fcntl
import os
import statistics
import sys
import time

data = os.urandom(20 << 20)
for sync in (True, False, False, True):
    ms = []
    for i in range(20):
        path = os.path.join(sys.argv[1], "disk-write-%d" % i)
        t = time.perf_counter()
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC)
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        if sync:
            fcntl.fcntl(fd, getattr(fcntl, "F_FULLFSYNC", None)) if hasattr(fcntl, "F_FULLFSYNC") else os.fsync(fd)
        os.close(fd)
        ms.append((time.perf_counter() - t) * 1e3)
    for i in range(20):
        os.remove(os.path.join(sys.argv[1], "disk-write-%d" % i))
    print("DISK sync=%d median_ms=%.1f min_ms=%.1f max_ms=%.1f" % (sync, statistics.median(ms), min(ms), max(ms)))
