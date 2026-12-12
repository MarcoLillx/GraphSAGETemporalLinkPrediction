"""Read-only synthetic post-batch audit; no model, graph, real data or labels used."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NAMES = tuple(f"batch_{i}_synthetic.tsv" for i in range(3))
REQUIRED = {"account_id", "id", "content", "snapshot"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(root: Path) -> dict:
    user_sets: list[set[str]] = []
    seen_posts: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()
    batches = []
    for i, name in enumerate(NAMES):
        path = root / name
        users: set[str] = set()
        keys: set[tuple[str, str]] = set()
        ids: set[str] = set()
        rows = 0
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t", strict=True)
            if not REQUIRED.issubset(reader.fieldnames or []):
                raise ValueError(f"{name}: required fields missing")
            for row in reader:
                rows += 1
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"{name}: malformed record {rows}")
                uid, pid = row["account_id"], row["id"]
                if not uid.strip() or not pid.strip() or not row["content"].strip():
                    raise ValueError(f"{name}: empty required field at record {rows}")
                if row["snapshot"] != str(i):
                    raise ValueError(f"{name}: unexpected snapshot at record {rows}")
                key = (uid, pid)
                if key in keys or key in seen_posts:
                    raise ValueError(f"{name}: repeated account/post pair at record {rows}")
                users.add(uid)
                keys.add(key)
                ids.add(pid)
        if not rows:
            raise ValueError(f"{name}: empty batch")
        previous = set().union(*user_sets)
        batches.append({"batch": i, "file": name, "sha256": digest(path),
                        "posts": rows, "unique_users": len(users),
                        "users_seen_in_previous_batches": len(users & previous),
                        "users_first_seen": len(users - previous),
                        "distinct_post_ids": len(ids),
                        "post_id_overlap_with_previous_batches": len(ids & seen_ids),
                        "account_post_key_duplicates": 0})
        user_sets.append(users)
        seen_posts.update(keys)
        seen_ids.update(ids)
    union = set.union(*user_sets)
    intersection = set.intersection(*user_sets)
    return {"scope": "synthetic post batches only; no ground-truth edges",
            "batches": batches, "total_posts": len(seen_posts),
            "distinct_users": len(union), "distinct_post_ids": len(seen_ids),
            "users_present_in_all_batches": len(intersection),
            "identical_user_sets": all(s == user_sets[0] for s in user_sets),
            "pairwise_user_overlap": {f"{i}-{j}": len(user_sets[i] & user_sets[j])
                                      for i in range(3) for j in range(i+1, 3)},
            "ground_truth_edges_available_in_inputs": False,
            "cohorts_assigned": False,
            "note": "Counts only. No account IDs, post texts or other profile attributes are exported."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset" / "synthetic_snapshots")
    parser.add_argument("--output", type=Path, help="Optional new aggregate JSON report; refuses overwrite")
    args = parser.parse_args()
    report = audit(args.dataset_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"[SAVED] {args.output}")
    print("[OK] Audit only: no feature encoding, training, inference or graph generation.")


if __name__ == "__main__":
    main()
