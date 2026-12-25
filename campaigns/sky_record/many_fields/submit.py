"""Send the campaign to CANFAR: a set of fields to /arc, or sessions to the queue.

Sessions run the code of this folder and of a torchsky checkout (its last commit) as they are now. Both go to /arc under
a name made from their content, so that a session never sees its code change. The account comes from ``CADC_USERNAME``
and ``CADC_PASSWORD``; nothing of it is printed or stored.

usage: submit.py fields SET.json
       submit.py --torchsky CHECKOUT [--sessions 3] prepare SET
       submit.py --torchsky CHECKOUT [--name torchsky-rule] [--cores 8] [--ram 96] [--gpus 1] JOB -- SET NAME [ARGS]
       submit.py --torchsky CHECKOUT [--sessions 3] jobs FOLDER [MINUTES]
       submit.py --torchsky CHECKOUT later -- FOLDER JOB SET NAME [ARGS]
where the third runs a JOB that the head of canfar.sh names. When sessions wait long for their turn, start a few with
``jobs``, and leave them what they should do with ``later``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlencode

HERE = Path(__file__).resolve().parent
PATH = "/projects/astroai/torchsky/onesky/many_fields"
ROOT = f"/arc{PATH}"
IMAGE = "images.canfar.net/astroai/base:latest"
LOGIN = "https://cadc-west-01.canfar.net/ac/login"
ARC = "https://ws-uv.canfar.net/arc"
SESSIONS = "https://ws-uv.canfar.net/skaha/v1/session"
FOLDER = """<?xml version="1.0" encoding="UTF-8"?>
<vos:node xmlns:vos="http://www.ivoa.net/xml/VOSpace/v2.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
 uri="vos://cadc.nrc.ca~arc{path}" xsi:type="vos:ContainerNode"><vos:properties/><vos:nodes/></vos:node>"""


class Canfar:
    def __init__(self) -> None:
        account = {
            "username": os.environ["CADC_USERNAME"],
            "password": os.environ["CADC_PASSWORD"],
        }
        login = urllib.request.urlopen(LOGIN, urlencode(account).encode(), timeout=60)
        self._token = login.read().decode().strip()

    def ask(
        self,
        url: str,
        method: str = "GET",
        data: bytes | None = None,
        kind: str | None = None,
    ) -> bytes:
        request = urllib.request.Request(
            url, data, {"Authorization": f"Bearer {self._token}"}, method=method
        )
        if kind:
            request.add_header("Content-Type", kind)
        with urllib.request.urlopen(request, timeout=300) as answer:
            return answer.read()

    def exists(self, path: str) -> bool:
        try:
            self.ask(f"{ARC}/nodes{quote(path)}?limit=0")
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            return False
        return True

    def folder(self, path: str) -> None:
        if not self.exists(path):
            node = f"{ARC}/nodes{quote(path)}"
            self.ask(node, "PUT", FOLDER.format(path=path).encode(), "text/xml")

    def put(self, name: str, data: bytes) -> None:
        url = f"{ARC}/files{quote(PATH)}/{quote(name)}"
        self.ask(url, "PUT", data, "application/octet-stream")
        print(f"{ROOT}/{name}: {len(data)} bytes")

    def start(
        self, name: str, arguments: str, cores: int, ram: int | None, gpus: int
    ) -> str:
        params = {
            "name": name,
            "image": IMAGE,
            "type": "headless",
            "cmd": "bash",
            "args": arguments,
            "env": [f"MANY_FIELDS={ROOT}", f"MANY_CORES={cores}"],
        }
        if ram:
            params |= {"cores": cores, "ram": ram}
        if gpus:
            params["gpus"] = gpus
        form = urlencode(params, doseq=True).encode()
        kind = "application/x-www-form-urlencoded"
        return self.ask(SESSIONS, "POST", form, kind).decode().strip()


def bundle(torchsky: Path) -> bytes:
    """This folder's code, and ``torchsky/`` as it was last committed."""
    git = ["git", "-C", str(torchsky)]
    if subprocess.check_output([*git, "status", "--porcelain", "--", "src"]):
        raise SystemExit(f"commit what changed in {torchsky} first, else it stays here")
    archive = ["archive", "--format=tar", "--prefix=torchsky/", "HEAD"]
    out = io.BytesIO(subprocess.check_output([*git, *archive]))
    with tarfile.open(fileobj=out, mode="a") as tar:
        for path in sorted([*HERE.glob("*.py"), HERE / "megacam_layout.json"]):
            entry = tarfile.TarInfo(path.name)  # without dates and owners
            entry.size = path.stat().st_size
            with path.open("rb") as file:
                tar.addfile(entry, file)
    return out.getvalue()


def send_code(canfar: Canfar, torchsky: Path) -> str:
    """Send the code, unless it is there, and return the path of the script that runs it."""
    code, script = bundle(torchsky), (HERE / "canfar.sh").read_bytes()
    name = hashlib.sha256(code + script).hexdigest()[:12]
    for path in (PATH, f"{PATH}/code"):
        canfar.folder(path)
    if not canfar.exists(f"{PATH}/code/{name}.sh"):
        canfar.put(f"code/{name}.tar", code)
        canfar.put(f"code/{name}.sh", script)
    return f"{ROOT}/code/{name}.sh"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    jobs = ["prepare", "add", "ground", "noise", "pattern", "clean", "train", "sure"]
    jobs += ["learn", "squares", "reads", "hidden", "score", "picture", "patch", "map"]
    jobs += ["dates", "report", "curves", "motions", "blur"]
    p.add_argument("what", choices=["fields", *jobs, "jobs", "later"])
    p.add_argument("rest", nargs="+")
    p.add_argument("--torchsky", type=Path)
    p.add_argument("--sessions", type=int, default=3, help="that share the work")
    p.add_argument("--cores", type=int, default=16)
    p.add_argument("--ram", type=int, default=48, help="to set aside, in GB")
    p.add_argument(
        "--flexible",
        action="store_true",
        help="set only 1 core and 4 GB aside, and use up to 32 GB if the node has them",
    )
    p.add_argument("--gpus", type=int, default=0)
    p.add_argument("--name", default="torchsky-many-fields")
    a = p.parse_args()
    canfar = Canfar()
    if a.what == "fields":
        fields = Path(a.rest[0])
        canfar.folder(PATH)
        canfar.put(fields.name, json.dumps(json.loads(fields.read_text())).encode())
        return
    script = send_code(canfar, a.torchsky)
    if a.what == "later":
        folder, *words = a.rest
        if words[0] not in jobs:
            p.error(f"no job {words[0]}")
        canfar.folder(f"{PATH}/{folder}")
        name = f"{folder}/{time.time():.0f}-{'-'.join(words[2:4])}.job"
        canfar.put(name, " ".join([Path(script).stem, *words]).encode())
        return
    command = " ".join([script, a.what, *a.rest])
    names = [a.name]
    if a.what in ("prepare", "jobs"):
        names = [f"{a.name}-{k + 1}" for k in range(a.sessions)]
    for name in names:
        ram = None if a.flexible else a.ram
        print(name, canfar.start(name, command, a.cores, ram, a.gpus))


if __name__ == "__main__":
    main()
