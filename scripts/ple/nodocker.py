#!/usr/bin/env python3
"""The few `docker` commands that baseline.py and one_task use, without Docker (PLE-2).

For a machine that gives root but no container engine and no namespaces, such
as a Kaggle notebook. Put it on PATH under the name `docker`; everything is
kept under $NODOCKER_HOME (default /tmp/nodocker).

An image is a folder made from its Dockerfile: FROM is fetched from a public
registry, RUN runs in a chroot. A container is a copy of that folder, and a
command in it runs under chroot, with the image's environment.

What holds: a command sees the container's files alone, cannot open a network
socket under `--network none` (a seccomp filter; even loopback is shut), and
cannot make device nodes or change root again.

What does not: there is no /proc, no limit on memory or CPU, and processes of
the host can be signalled. It keeps harnesses under equal conditions and the
grader out of sight; it is no jail for a hostile program.

Provenance: written in this repository (packet PLE-2, 2026-12-23).
"""

import ctypes
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.request

HOME = pathlib.Path(os.environ.get("NODOCKER_HOME", "/tmp/nodocker"))
# Mirrors of Docker Hub's official images that need no account.
REGISTRIES = ("mirror.gcr.io", "public.ecr.aws/docker")
BASE_ENV = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root"}
TAKES_VALUE = {"--network", "--cpus", "--memory", "--name", "--build-arg", "-t", "-w"}


def die(text):
    sys.exit(f"nodocker: {text}")


# --- the confined process ---------------------------------------------------

def confine(root, workdir, offline):
    """Runs in the child, between fork and exec."""
    libc = ctypes.CDLL(None, use_errno=True)
    os.chroot(root)
    os.chdir(workdir)
    for capability in (18, 27):  # CAP_SYS_CHROOT, CAP_MKNOD
        if libc.prctl(24, capability, 0, 0, 0):  # PR_CAPBSET_DROP
            raise OSError(ctypes.get_errno(), "PR_CAPBSET_DROP")
    if not offline:
        return
    allow, refuse, kill = 0x7FFF0000, 0x00050000 | 101, 0x80000000  # 101 is ENETUNREACH
    code = [
        (0x20, 0, 0, 4),            # the architecture
        (0x15, 1, 0, 0xC000003E),   # x86-64, or
        (0x06, 0, 0, kill),
        (0x20, 0, 0, 0),            # the call's number
        (0x15, 0, 4, 41),           # socket()?
        (0x20, 0, 0, 16),           # its domain
        (0x15, 1, 0, 2),            # AF_INET
        (0x15, 0, 1, 10),           # AF_INET6
        (0x06, 0, 0, refuse),
        (0x06, 0, 0, allow),
    ]
    raw = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *c) for c in code))

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    program = Program(len(code), ctypes.addressof(raw))
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(program), 0, 0):
        raise OSError(ctypes.get_errno(), "seccomp")


def run_in(root, argv, env, workdir="/", offline=False, **kw):
    # preexec_fn is safe here: this program has one thread.
    return subprocess.run(argv, env=env, check=False,
                          preexec_fn=lambda: confine(root, workdir, offline), **kw).returncode


# --- images -----------------------------------------------------------------

def get(url, token=None, accept="*/*", to=None):
    head = {"Accept": accept, "User-Agent": "nodocker"}
    if token:
        head["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url)
    for k, v in head.items():
        # Not sent on to the store a blob is redirected to.
        (request.add_unredirected_header if k == "Authorization" else request.add_header)(k, v)
    with urllib.request.urlopen(request, timeout=300) as r:
        if to is None:
            return json.load(r)
        with open(to, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)


def pull(name, root):
    """The layers of an official image such as python:3.12-slim, into `root`."""
    repo, _, tag = name.partition(":")
    kinds = ", ".join(f"application/vnd.{k}+json" for k in (
        "oci.image.index.v1", "docker.distribution.manifest.list.v2",
        "oci.image.manifest.v1", "docker.distribution.manifest.v2"))
    problem = None
    for registry in REGISTRIES:
        host, _, prefix = registry.partition("/")
        path = "/".join(x for x in (prefix, "library", repo) if x)
        base = f"https://{host}/v2/{path}"
        realm = f"https://{host}/v2/token" if host == "mirror.gcr.io" else f"https://{host}/token/"
        try:
            token = get(f"{realm}?service={host}&scope=repository:{path}:pull")["token"]
            manifest = get(f"{base}/manifests/{tag or 'latest'}", token, kinds)
            if "manifests" in manifest:
                [digest] = [m["digest"] for m in manifest["manifests"]
                            if m["platform"]["architecture"] == "amd64" and m["platform"]["os"] == "linux"]
                manifest = get(f"{base}/manifests/{digest}", token, kinds)
            config = get(f"{base}/blobs/{manifest['config']['digest']}", token)
            for layer in manifest["layers"]:
                blob = HOME / "layer"
                get(f"{base}/blobs/{layer['digest']}", token, to=blob)
                unpack(blob, root)
                blob.unlink()
            print(f"{name} from {host}", flush=True)
            return dict(e.split("=", 1) for e in config["config"].get("Env", []))
        except Exception as e:  # noqa: BLE001 - the next registry may do
            problem = f"{host}: {e!r}"
            shutil.rmtree(root)
            root.mkdir()
    die(f"{name} could not be fetched; {problem}")


def unpack(blob, root):
    """One layer over the ones before it, with its deletions."""
    names = subprocess.run(["tar", "-tf", blob], check=True, capture_output=True, text=True).stdout.split("\n")
    for name in names:
        folder, _, last = name.rpartition("/")
        if last == ".wh..wh..opq":
            for old in (root / folder).iterdir() if (root / folder).is_dir() else ():
                remove(old)
        elif last.startswith(".wh."):
            remove(root / folder / last[4:])
    subprocess.run(["tar", "-xpf", blob, "-C", root, "--numeric-owner", "--exclude=.wh.*"], check=True)


def remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def devices(root):
    dev = root / "dev"
    dev.mkdir(exist_ok=True)
    for name, minor in (("null", 3), ("zero", 5), ("full", 7), ("random", 8), ("urandom", 9)):
        remove(dev / name)
        os.mknod(dev / name, 0o020666, os.makedev(1, minor))
        os.chmod(dev / name, 0o666)
    (dev / "shm").mkdir(exist_ok=True)
    os.chmod(dev / "shm", 0o1777)


def build(options, context):
    context = pathlib.Path(context)
    text = re.sub(r"^\s*#.*\n", "", (context / "Dockerfile").read_text(), flags=re.M)
    text = re.sub(r"\\\n", " ", text)
    image = HOME / "images" / options["-t"][-1]
    if image.exists():
        shutil.rmtree(image)
    root = image / "root"
    root.mkdir(parents=True)
    given = dict(a.split("=", 1) for a in options.get("--build-arg", []))
    env, workdir = dict(BASE_ENV), "/"
    for line in filter(None, map(str.strip, text.splitlines())):
        word, _, rest = line.partition(" ")
        rest = rest.strip()
        print(f"> {line[:150]}", flush=True)
        if word == "FROM":
            env.update(pull(rest, root))
            devices(root)
            shutil.copy("/etc/resolv.conf", root / "etc" / "resolv.conf")
        elif word == "ENV":
            env.update(p.split("=", 1) for p in shlex.split(rest))
        elif word == "WORKDIR":
            workdir = rest
            inside(root, workdir).mkdir(parents=True, exist_ok=True)
        elif word == "COPY":
            *sources, target = shlex.split(rest)
            to = inside(root, os.path.join(workdir, target))
            for source in sources:
                source = context / source
                if source.is_dir():
                    shutil.copytree(source, to, symlinks=True, dirs_exist_ok=True)
                else:
                    if target.endswith("/"):
                        to.mkdir(parents=True, exist_ok=True)
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(source, to)
        elif word == "RUN":
            code = run_in(root, ["/bin/sh", "-c", rest], {**env, **given}, workdir)
            if code:
                die(f"this step of the image ended with {code}: {line[:300]}")
        else:
            die(f"{word} is not known here")
    (image / "image.json").write_text(json.dumps({"env": env, "workdir": workdir}))


# --- containers -------------------------------------------------------------

def inside(root, path):
    """`path` of the container as a path of the host, its links followed within
    the container; the last part is not followed."""
    parts, done, links = [p for p in str(path).split("/") if p], [], 0
    while parts:
        part = parts.pop(0)
        if part == "..":
            done = done[:-1]
        elif part != ".":
            here = root.joinpath(*done, part)
            if parts and here.is_symlink():
                links += 1
                if links > 40:
                    die(f"too many links in {path}")
                target = os.readlink(here)
                parts = [p for p in target.split("/") if p] + parts
                done = [] if target.startswith("/") else done
            else:
                done.append(part)
    return root.joinpath(*done)


def box(name):
    folder = HOME / "boxes" / name
    if not folder.is_dir():
        die(f"no container {name}")
    return folder, json.loads((folder / "box.json").read_text())


def create(options, tag, argv):
    image = HOME / "images" / tag
    if not (image / "image.json").is_file():
        die(f"no image {tag}")
    [name] = options["--name"]
    folder = HOME / "boxes" / name
    folder.mkdir(parents=True)
    subprocess.run(["cp", "-a", "--reflink=auto", image / "root", folder / "root"], check=True)
    meta = json.loads((image / "image.json").read_text())
    meta.update(argv=argv, offline=options.get("--network") == ["none"])
    (folder / "box.json").write_text(json.dumps(meta))
    print(name)


def execute(name, argv, workdir=None):
    folder, meta = box(name)
    code = run_in(folder / "root", argv, meta["env"], workdir or meta["workdir"], meta["offline"])
    return code if code >= 0 else 128 - code


def stop(name):
    """Kills what runs in the container: the processes whose root it is."""
    root = os.path.realpath(HOME / "boxes" / name / "root")
    for _ in range(50):
        found = False
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                if os.readlink(f"/proc/{pid}/root") == root and " Z " not in pathlib.Path(f"/proc/{pid}/stat").read_text():
                    os.kill(int(pid), signal.SIGKILL)
                    found = True
            except OSError:
                pass
        if not found:
            return
        time.sleep(0.1)
    die(f"processes of {name} would not end")


def copy(source, target):
    ends = []
    for end in (source, target):
        name, colon, path = str(end).partition(":")
        if colon and "/" not in name:
            folder, _ = box(name)
            whole = str(inside(folder / "root", path)) + ("/." if path.endswith("/.") else "")
        else:
            whole = end
        ends.append(whole)
    return subprocess.run(["cp", "-a", *ends], check=False).returncode


def main(argv):
    if not argv:
        die("no command")
    command, rest, options = argv[0], argv[1:], {}
    while rest and rest[0].startswith("-"):
        flag = rest.pop(0)
        # `stop -t` takes seconds, `build -t` a name: both take a value.
        options.setdefault(flag, []).append(rest.pop(0) if flag in TAKES_VALUE else "")
    HOME.mkdir(parents=True, exist_ok=True)
    if command == "build":
        return build(options, rest[0])
    if command == "run":  # always with `sleep infinity`: nothing need run
        return create(options, rest[0], rest[1:])
    if command == "create":
        return create(options, rest[0], rest[1:])
    if command == "start":
        code = execute(rest[0], box(rest[0])[1]["argv"])
        stop(rest[0])
        return code
    if command == "exec":
        return execute(rest[0], rest[1:], options.get("-w", [None])[-1])
    if command == "cp":
        return copy(*rest)
    if command == "stop":
        return stop(rest[0])
    if command == "rm":
        stop(rest[0])
        return shutil.rmtree(HOME / "boxes" / rest[0], ignore_errors=True)
    die(f"{command} is not known here")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
