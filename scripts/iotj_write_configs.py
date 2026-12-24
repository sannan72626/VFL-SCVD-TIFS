"""Write IoT-J revision run configs (iotj_experiments/PROTOCOL.md §3).

Every config is the frozen exploratory_protocol_v1 config of the same condition with only:
seed, experiment_name, output_root and, for CV folds, split_dir / class_weights /
assignment_sha256 / max_steps_per_round recomputed for the fold.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fgat_v3_federated import family_source_stratified_allocation, read_manifest_v3  # noqa

CONDS = ["centralized", "local_client_00", "local_client_01", "local_client_02", "fedavg"]
CV_SEEDS = [20261124, 20261201, 20261202]
EXTRA_SEEDS = [20261201, 20261202, 20261203, 20261204]
OUT = ROOT / "iotj_experiments" / "configs"


def base(cond: str) -> dict:
    return yaml.safe_load((ROOT / "exploratory_protocol_v1/configs" / f"{cond}.yaml").read_text())


def write(path: Path, cfg: dict, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(f"# {header}\n" + yaml.safe_dump(cfg, sort_keys=False))
    assert yaml.safe_load(path.read_text()) == cfg


def main() -> int:
    index = {}
    # reproduction of the frozen centralized run (determinism check)
    cfg = base("centralized")
    cfg.update(experiment_name="iotj_repro_centralized", output_root="iotj_experiments/runs/repro")
    write(OUT / "repro/centralized.yaml", cfg, "IoT-J: reproduction of explv1_centralized")
    # E2: extra seeds on the frozen split
    for s in EXTRA_SEEDS:
        for c in CONDS:
            cfg = base(c)
            cfg.update(seed=s, experiment_name=f"iotj_seed{s}_{c}", output_root="iotj_experiments/runs/seeds")
            write(OUT / f"seeds/s{s}/{c}.yaml", cfg, f"IoT-J E2: {c}, seed {s}, frozen fgat_v3 split")
    # E1: CV folds
    for k in range(5):
        sd = f"iotj_experiments/splits/cv5_fold{k}"
        pool = read_manifest_v3(ROOT / sd, "client_train")["entries"]
        n = len(pool)
        counts = [sum(e["label"] == c for e in pool) for c in range(4)]
        cw = [n / (4 * int(c)) for c in counts]
        _, alloc = family_source_stratified_allocation(pool, 3, 20261126)
        steps = -(-n // 16)
        index[f"fold{k}"] = {"rows": n, "class_counts": counts, "class_weights": cw,
                             "assignment_sha256": alloc["assignment_sha256"], "max_steps_per_round": steps}
        for s in CV_SEEDS:
            for c in CONDS:
                cfg = base(c)
                cfg.update(seed=s, experiment_name=f"iotj_cv_f{k}_s{s}_{c}",
                           output_root="iotj_experiments/runs/cv")
                cfg["dataset"].update(split_dir=sd, class_weights=cw,
                                      assignment_sha256=alloc["assignment_sha256"])
                cfg["federated"]["max_steps_per_round"] = steps
                write(OUT / f"cv/fold{k}/s{s}/{c}.yaml", cfg, f"IoT-J E1: {c}, fold {k}, seed {s}")
    (OUT / "cv_fold_index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps(index, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
