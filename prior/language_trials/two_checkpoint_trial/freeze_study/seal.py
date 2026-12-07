"""Record the fitted audits and code before either outcome split is scored."""
import argparse
from hashlib import file_digest
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as fd:
        return file_digest(fd, "sha256").hexdigest()


def seal(out):
    items = [
        HERE / "PROTOCOL.md", HERE / "prepare.py", HERE / "support/scores.py",
        HERE / "certificates/frozen.py", HERE / "certificates/solver.cpp",
        HERE / "certificates/sampler.py", HERE / "certificates/sim.cpp",
    ]
    for tag in ("cifar100", "imagenet"):
        root = HERE / "certificates/results" / tag
        items += [root / "fitted.npz", root / "frozen_audits.json"]
        if (out / tag / "outcomes.npz").exists():
            raise RuntimeError("The blind seal must precede the first outcome calculation")
    payload = {"time_utc": datetime.now(timezone.utc).isoformat(),
               "sha256": {str(f.relative_to(HERE)):checksum(f) for f in items}}
    for tag in ("cifar100", "imagenet"):
        path = out / tag / "auditors_frozen.json"
        with path.open("x") as out_file:
            json.dump(payload, out_file, indent=2)
            out_file.write("\n")
    (HERE / "AUDITOR_SEAL.json").write_text(json.dumps(payload, indent=2)+"\n")
    print(json.dumps(payload,indent=2))

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/tmp/audit_freeze_input"))
    seal(p.parse_args().root)
