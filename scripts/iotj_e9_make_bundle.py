"""E9: build the self-contained device bundle (PROTOCOL_E9.md section 3).

The file list is the set of repository files that the E6/E9 benchmark opened in the
traced x86 reference run (iotj_experiments/e9/reference/file_trace_cpu.json, virtualenv
files excluded), plus every src/*.py, the E9 device scripts, the comparison script, the
reference records and the protocol. Paths keep their repository-relative layout because
iotj_edge_bench.py resolves data paths from its own location.

  python3 scripts/iotj_e9_make_bundle.py   -> iotj_experiments/e9/e9_bundle.tar.gz
                                              + iotj_experiments/e9/e9_bundle.MANIFEST.sha256
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import tarfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E9 = os.path.join(REPO, "iotj_experiments/e9")
FORBIDDEN = ("fltrust_root", "data/splits/fgat_v3/train", ".env", "deployed_contracts")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    with open(os.path.join(E9, "reference/file_trace_cpu.json")) as f:
        traced = [p for p in json.load(f)["opened"]
                  if not p.startswith(".venv") and "__pycache__" not in p]
    files = set(traced)
    files |= {os.path.relpath(p, REPO) for p in glob.glob(os.path.join(REPO, "src/*.py"))}
    files |= {os.path.relpath(p, REPO) for p in glob.glob(os.path.join(E9, "device/*"))}
    files |= {"scripts/iotj_edge_bench.py", "scripts/iotj_e9_compare.py",
              "iotj_experiments/e9/PROTOCOL_E9.md",
              "iotj_experiments/e9/reference/x86_host_cpu_t1.json",
              "iotj_experiments/e9/reference/x86_host_cpu_t1_records.json"}
    files = sorted(files)
    bad = [p for p in files if any(x in p for x in FORBIDDEN)]
    assert not bad, f"refusing to bundle: {bad}"
    missing = [p for p in files if not os.path.isfile(os.path.join(REPO, p))]
    assert not missing, f"missing: {missing}"

    manifest = "".join(f"{sha256(os.path.join(REPO, p))}  {p}\n" for p in files)
    out = os.path.join(E9, "e9_bundle.tar.gz")
    with tarfile.open(out, "w:gz") as tar:
        for p in files:
            ti = tar.gettarinfo(os.path.join(REPO, p), arcname=f"e9_bundle/{p}")
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            if p.endswith(".sh"):
                ti.mode = 0o755
            with open(os.path.join(REPO, p), "rb") as f:
                tar.addfile(ti, f)
        data = manifest.encode()
        ti = tarfile.TarInfo("e9_bundle/MANIFEST.sha256")
        ti.size, ti.mode = len(data), 0o644
        tar.addfile(ti, io.BytesIO(data))
    with open(os.path.join(E9, "e9_bundle.MANIFEST.sha256"), "w") as f:
        f.write(manifest)
    print(f"wrote {out}: {len(files)} files, {os.path.getsize(out) / 1e6:.1f} MB, "
          f"sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
