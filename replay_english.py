"""Run the translated analyses on stored predictions in a disposable workspace."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from verify_public import ROOT, ASSET, check, relative

RUNS = {
    "r1_name_holdout": ("R1_name_holdout/R1_20261208", ["metrics_by_fold.csv", "shared_exposure.csv"]),
    "r4_sparse_pool": ("R4_sparse_pool/R4_20261208", ["per_rep_values.csv"]),
    "m_matched": ("M_name_color_matched/M_20261208", ["distribution_audit.csv"]),
}
COMMON = ["metrics.csv", "contrasts.csv", "per_seed_contrasts.csv", "tables.md", "summary.json"]


def comparable(obj):
    if isinstance(obj, list):
        return [comparable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: comparable(v) for k, v in obj.items()
                if k not in ("created", "analysis_sec") and not (k == "withheld_reason" and v is None)}
    return obj


def main():
    check(ROOT)
    check(ROOT / "ESM_1")
    with tempfile.TemporaryDirectory() as tmp, ZipFile(ROOT / ASSET) as asset:
        work = Path(tmp)
        for folder in ("src", "configs"):
            shutil.copytree(ROOT / "ESM_1" / folder, work / folder)
        for name in asset.namelist():
            if name.startswith("ESM_2/additional_experiments/"):
                path = work / relative(name).relative_to("ESM_2")
                path.parent.mkdir(parents=True, exist_ok=True)
                with asset.open(name) as source, path.open("xb") as out:
                    shutil.copyfileobj(source, out)
        data = work / "additional_experiments"
        vocab = work / "data/vocabulary/context/e71f84ab1056/vocabulary.json"
        vocab.parent.mkdir(parents=True)
        shutil.copyfile(data / "common/vocabulary.json", vocab)
        for script, (folder, extra) in RUNS.items():
            outputs = [data / folder / filename for filename in COMMON + extra]
            for path in outputs:
                path.unlink()
            subprocess.run([sys.executable, "-I", "-B", str(data / "code" / (script + ".py")), "analyze"],
                           cwd=work, check=True)
            for path in outputs:
                previous = asset.read("ESM_2/" + path.relative_to(work).as_posix())
                current = path.read_bytes()
                if path.name == "summary.json":
                    previous, current = (comparable(json.loads(raw)) for raw in (previous, current))
                if current != previous:
                    raise ValueError(f"Replay mismatch in {folder}/{path.name}")
            print(f"{script}: {len(outputs)} outputs matched.", flush=True)


if __name__ == "__main__":
    main()
