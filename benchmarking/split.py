"""The fixed train / held-out split of the manual recordings.

``manual_split.json`` lists Recordings by audio fingerprint, so renaming a file or adding new ones
never moves a training recording into the test set. Recordings missing from the file have not been
trained on: they are scored as held-out and left out of training until they are assigned with

    python -m benchmarking.split --assign-new

Retrain after assigning; the bundled models only know the recordings that were in "train" before.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Tuple

from pcg import annotation, batch

SPLIT_FILE = Path(__file__).with_name("manual_split.json")
# A file whose name starts like this excludes its folder from benchmark scores.
EXCLUDE_MARKER = "do not benchmark"

Pair = Tuple[Path, Path]  # recording, annotation


def manual_pairs(root: Path) -> List[Pair]:
    """Every annotated manual recording under *root*."""
    return batch.annotated_recordings([root])


def is_excluded(path: Path) -> bool:
    return any(p.name.lower().startswith(EXCLUDE_MARKER) for p in path.parent.iterdir())


def source_group(name: str) -> str:
    """Recordings likely sharing an uploader or subject."""
    handle = re.search(r"@([A-Za-z0-9_]+)", name)
    if handle:
        return "@" + handle.group(1).lower()
    if "remileith" in name.lower():
        return "remileith"
    if re.match(r"(\[rest\] )?#\d+ ", name):
        return "numbered-series"
    return name


def load_split() -> Dict[str, List[str]]:
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))


def training_pairs(pairs: Iterable[Pair]) -> List[Pair]:
    train = set(load_split()["train"])
    return [p for p in pairs if annotation.load(p[1]).fingerprint in train]


def held_out_annotations(pairs: Iterable[Pair]) -> set[Path]:
    """Annotations of recordings the bundled models were not trained on."""
    pairs = list(pairs)
    trained = {ann for _, ann in training_pairs(pairs)}
    return {ann for _, ann in pairs if ann not in trained}


def unseen_source_annotations(pairs: Iterable[Pair]) -> set[Path]:
    """Held-out annotations whose uploader / subject does not appear in training either."""
    pairs = list(pairs)
    held = held_out_annotations(pairs)
    trained_groups = {source_group(wav.name) for wav, ann in pairs if ann not in held}
    return {ann for wav, ann in pairs if ann in held and source_group(wav.name) not in trained_groups}


def assign_new(split: Dict[str, List[str]], items: Iterable[Tuple[str, str]]) -> Dict[str, List[str]]:
    """Add ``(fingerprint, source group)`` items not in *split*, keeping each group on one side."""
    items = sorted(set(items))
    out = {k: list(split[k]) for k in ("train", "held_out")}
    side_of = {g: side for side in ("held_out", "train") for fp, g in items if fp in split[side]}
    for fp, group in items:
        if fp in split["train"] or fp in split["held_out"]:
            continue
        side = side_of.setdefault(group, "held_out" if int(fp[:8], 16) % 4 == 0 else "train")
        out[side].append(fp)
    return {k: sorted(v) for k, v in out.items()}


def main() -> int:
    from benchmarking.datasets import MANUAL_ROOT

    ap = argparse.ArgumentParser(description="Show or extend the manual train / held-out split.")
    ap.add_argument("--assign-new", action="store_true", help="add unlisted recordings to manual_split.json")
    args = ap.parse_args()
    split = load_split()
    items = [(annotation.load(ann).fingerprint, source_group(wav.name)) for wav, ann in manual_pairs(MANUAL_ROOT)]
    new = assign_new(split, items)
    print(f"train {len(split['train'])}, held out {len(split['held_out'])}")
    print(f"unlisted: {len(new['train']) - len(split['train'])} would train, "
          f"{len(new['held_out']) - len(split['held_out'])} would be held out")
    if args.assign_new and new != split:
        SPLIT_FILE.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"updated {SPLIT_FILE.name}; retrain before trusting new held-out scores")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
