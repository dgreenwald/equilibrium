import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path

root = Path.cwd()
run = root / ".autopilot-checkpoints/egm-20261204"
scope = [
    "tests/test_approx_package.py",
    "src/equilibrium/approx/UPSTREAM.md",
    "src/equilibrium/approx/__init__.py",
    "src/equilibrium/solvers/egm_lifecycle.py",
    "tests/test_egm_lifecycle.py",
    "docs/endogenous-grid.md",
    "src/equilibrium/solvers/markov.py",
    "tests/test_egm_markov.py",
    "src/equilibrium/approx/nodal.py",
    "tests/test_egm_constraints.py",
    "src/equilibrium/solvers/collocation.py",
    "src/equilibrium/solvers/colloc_spec.py",
    "src/equilibrium/solvers/results.py",
    "src/equilibrium/solvers/_nonlinear.py",
    "src/equilibrium/solvers/_policy.py",
    "src/equilibrium/solvers/egm_spec.py",
    "src/equilibrium/solvers/egm.py",
    "src/equilibrium/approx/regrid.py",
    "src/equilibrium/solvers/__init__.py",
    "src/equilibrium/__init__.py",
    "src/equilibrium/model/model.py",
    "tests/test_collocation.py",
    "tests/test_collocation_residual.py",
    "tests/test_colloc_spec.py",
    "tests/test_nonlinear.py",
    "tests/test_egm_spec.py",
    "tests/test_egm.py",
    "tests/test_approx_regrid.py",
    "tests/conftest.py",
    "docs/endogenous-grid-integration.md",
]
label, validation = sys.argv[1:3]
target = run / label
assert not target.exists()
temp = run / (label + ".tmp")
temp.mkdir()
entries = []
for name in scope:
    p = root / name
    entry = {"path": name, "absent": not p.exists() and not p.is_symlink()}
    if not entry["absent"]:
        entry["mode"] = stat.S_IMODE(p.lstat().st_mode)
        out = temp / "files" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.is_symlink():
            entry["symlink"] = os.readlink(p)
            out.symlink_to(entry["symlink"])
            assert os.readlink(out) == entry["symlink"]
        else:
            shutil.copy2(p, out)
            entry["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            assert hashlib.sha256(out.read_bytes()).hexdigest() == entry["sha256"]
    if not entry["absent"]:
        assert stat.S_IMODE((temp / "files" / name).lstat().st_mode) == entry["mode"]
    entries.append(entry)
manifest = {
    "checkpoint": label,
    "validation": validation,
    "step_status": "baseline" if label.startswith("000") else "complete",
    "files": entries,
}
(temp / "manifest.json").write_text(json.dumps(manifest, indent=2))
assert json.loads((temp / "manifest.json").read_text()) == manifest
temp.rename(target)
print(str(target))
