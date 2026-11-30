"""Read saved reference data or results generated in the current run directory."""
import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def filename(name):
    if Path(name).name != name or not name.endswith(".json"):
        raise ValueError(f"Expected a JSON basename, got {name!r}")
    return name


def output_file(name):
    run = Path(os.environ.get("SCALAR_RUNS", ROOT / "runs"))
    run.mkdir(exist_ok=True, parents=True)
    return run / filename(name)


def read_result(name, *, reference=False):
    name = filename(name)
    path = Path(os.environ.get("SCALAR_RUNS", ROOT / "runs")) / name
    if path.is_file() and not reference:
        value = json.loads(path.read_bytes())
    elif not reference and os.environ.get('SCALAR_FRESH') == '1':
        raise FileNotFoundError(f'Missing regenerated input: {path}')
    else:
        archive = Path(os.environ.get("SCALAR_DATA", DATA))
        with gzip.open(archive / (name + ".gz"), "rt", encoding="utf-8") as stream:
            value = json.load(stream)
    if isinstance(value, dict) and value.get("completed") is False:
        raise ValueError(f"Incomplete calculation: {name}")
    return value
