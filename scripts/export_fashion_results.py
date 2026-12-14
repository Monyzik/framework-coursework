"""Export the audited Fashion metrics and run metadata without copying weights."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


SERIES = Path("runs/official-fixed-20-b6ac")
EQUAL_STEPS = Path("runs/fold-1-equal-1035")
FOLDS = tuple(f"fold-{number}" for number in range(1, 6))
BASE_VARIANTS = ("R", "R+H", "R+S", "R+H+S")
VARIANTS = {"global": (*BASE_VARIANTS, "R+S_eq"), **dict.fromkeys(FOLDS, BASE_VARIANTS)}
METRICS = ("mask mAP50–95", "mask mAP50", "F1 clean", "F1 JPEG")
SETTINGS = ("epochs", "imgsz", "batch", "workers", "seed", "optimizer", "lr0", "weight_decay")
RUN_FIELDS = (
    "part", "variant", "train_images", "val_images", "test_images", "train_R_images", "train_H_images", "train_S_images",
    "seconds", "peak_vram_mib",
    "peak_vram_scope", "resumed_after_epoch", "checkpoint_best_sha256", "checkpoint_last_sha256", *SETTINGS,
)
EQUAL_STEP_FIELDS = (
    "target_updates", "optimizer_updates", "training_batches", "training_images_seen", "train_images_per_epoch",
    "val_images", "epoch", "elapsed_seconds", "test_seconds", "mask_map50_95_test", "mask_map50_test",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def export_equal_steps(backup, output, metadata):
    control = backup / EQUAL_STEPS
    summary = json.loads((control / "summary.json").read_text(encoding="utf-8"))
    check((control / "exit-status").read_text(encoding="utf-8").strip() == "0"
          and set(summary) == {"R", "R+S"}, "The equal-step control did not finish successfully.")
    rows = []
    for variant, result in summary.items():
        split = next(row for row in metadata if (row["part"], row["variant"]) == ("fold-1", variant))
        args = (control / variant / "args.yaml").read_text(encoding="utf-8").splitlines()
        checkpoint = control / variant / "weights/last.pt"
        check(result["target_updates"] == result["optimizer_updates"] == 1035
              and result["training_batches"] == 8280 and result["train_images_per_epoch"] == split["train_images"]
              and result["val_images"] == split["val_images"] and Path(result["checkpoint"]).name == checkpoint.name
              and {"batch: 8", "nbs: 64", "workers: 8", "optimizer: AdamW", "mosaic: 0"}.issubset(args)
              and all(0 <= float(result[metric]) <= 1 for metric in ("mask_map50_95_test", "mask_map50_test")),
              f"{variant}: the source does not match the equal-step design.")
        rows.append({"part": "fold-1", "variant": variant, **{name: result[name] for name in EQUAL_STEP_FIELDS},
                     "test_images": split["test_images"], "batch": 8, "workers": 8, "optimizer": "AdamW",
                     "checkpoint": checkpoint.name, "checkpoint_sha256": sha256(checkpoint)})
    fields = ("part", "variant", *EQUAL_STEP_FIELDS[:6], "test_images", "epoch", "batch", "workers", "optimizer",
              *EQUAL_STEP_FIELDS[7:], "checkpoint", "checkpoint_sha256")
    write_csv(output / "equal_steps.csv", rows, fields)


def export(backup, output):
    runs = backup / SERIES
    audit = json.loads((backup / "final-audit.json").read_text(encoding="utf-8"))
    state = json.loads((runs / "status.json").read_text(encoding="utf-8"))
    check(audit["ready_for_shutdown"] is True and not audit["problems"] and audit["phase"] == "complete"
          and (audit["verified_runs"], audit["verified_test_reports"]) == (25, 6),
          "A clean final audit for all 25 runs and all six reports is required.")
    check((state["phase"], state["global_trained"], state["fold_trained"], state["evaluated_partitions"])
          == ("complete", 5, 20, 6), "The backup does not have the completed Fashion status.")
    check(set(state["fold_evaluation_csvs"]) == set(FOLDS), "A canonical fold report is missing.")
    names = {"global": state["global_evaluation_csv"], **state["fold_evaluation_csvs"]}
    aggregate_file = runs / state["fold_aggregate_csv"]
    aggregate = read_csv(aggregate_file)
    check(aggregate == audit["fold_aggregate"], "The aggregate differs from the final audit.")

    history, evaluation, metadata = [], [], []
    history_fields = report_fields = None
    for part, variants in VARIANTS.items():
        report_file = runs / names[part]
        rows = read_csv(report_file)
        check(tuple((row["part"], row["variant"]) for row in rows) == tuple((part, v) for v in variants),
              f"{part}: the report variants do not match the audited design.")
        report_fields = report_fields or tuple(rows[0])
        check(tuple(rows[0]) == report_fields, f"{part}: different test report columns.")
        for variant, evaluation_row in zip(variants, rows, strict=True):
            key = f"{part}-{variant}"
            folder = runs / key
            finished = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
            digest = audit["checkpoint_digests"][key]
            check(finished["dataset"] == state["dataset_id"] and finished["part"] == part
                  and finished["variant"] == variant and finished["weights"] == digest["best_sha256"]
                  and finished["weights"] == evaluation_row["checkpoint"],
                  f"{key}: completion metadata, test report and audit refer to different runs.")
            for name in ("best", "last"):
                check(sha256(folder / "weights" / f"{name}.pt") == digest[f"{name}_sha256"],
                      f"{key}: {name}.pt changed after the audit.")

            journal = read_csv(folder / "results.csv")
            check([int(row["epoch"]) for row in journal] == list(range(1, 21)) and digest["epochs"] == 20,
                  f"{key}: an epoch is missing or out of order.")
            history_fields = history_fields or tuple(journal[0])
            check(tuple(journal[0]) == history_fields and all(
                math.isfinite(float(value)) for row in journal for value in row.values()
            ), f"{key}: the journal has missing or invalid values.")
            check(all(0 <= float(evaluation_row[metric]) <= 1 for metric in METRICS),
                  f"{key}: a required test metric is out of range.")
            settings = finished["settings"]
            weights = [row["checkpoint"] for row in rows]
            signature = {"dataset": state["dataset_id"], "part": part, "variants": list(variants),
                         "weights": weights, "model": finished["model"], "settings": settings,
                         "evaluation": "mask-metrics-v1"}
            evaluation_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
            check(report_file.name == f"evaluation-{part}-{evaluation_id[:16]}.csv"
                  and evaluation_row["evaluation_id"] == evaluation_id, f"{part}: invalid report signature.")

            split = backup / "yolo26-seg" / part / variant
            counts = {f"{name}_images": len((split / f"{name}.txt").read_text(encoding="utf-8").splitlines())
                      for name in ("train", "val", "test")}
            train_paths = (split / "train.txt").read_text(encoding="utf-8").splitlines()
            cohorts = Counter(Path(path).parent.name for path in train_paths)
            check(set(cohorts) <= {"R", "H", "S"} and len(set(train_paths)) == counts["train_images"],
                  f"{key}: unknown cohort or duplicate training image.")
            history.extend({"part": part, "variant": variant, **row} for row in journal)
            evaluation.append(evaluation_row)
            metadata.append({
                "part": part, "variant": variant, **counts,
                **{f"train_{cohort}_images": cohorts[cohort] for cohort in ("R", "H", "S")},
                "seconds": finished["seconds"],
                "peak_vram_mib": finished.get("peak_vram_mib"),
                "peak_vram_scope": finished.get("peak_vram_scope", "entire_run"),
                "resumed_after_epoch": (finished.get("speed_transition") or {}).get("saved_epoch"),
                "checkpoint_best_sha256": digest["best_sha256"], "checkpoint_last_sha256": digest["last_sha256"],
                **{name: settings[name] for name in SETTINGS},
            })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "history.csv", history, ("part", "variant", *history_fields))
    write_csv(output / "evaluation.csv", evaluation, report_fields)
    write_csv(output / "fold_aggregate.csv", aggregate, tuple(aggregate[0]))
    write_csv(output / "runs.csv", metadata, RUN_FIELDS)
    export_equal_steps(backup, output, metadata)

    protocol_file = backup / "yolo26-seg" / "split_protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    split_fields = ("part", "train_images", "val_images", "test_images")
    splits = [{"part": part, **{f"{name}_images": len(split[name]) for name in ("train", "val", "test")}}
              for part, split in protocol["real_splits"].items()]
    check(splits == [{name: row[name] for name in split_fields} for row in metadata if row["variant"] == "R"],
          "Real-data splits differ from the run lists.")
    write_csv(output / "splits.csv", splits, split_fields)
    manifest = {
        "dataset_revision": state["release"],
        "dataset_id": state["dataset_id"],
        "model": "YOLO26n-seg",
        "epochs_per_run": 20,
        "global_runs": state["global_trained"],
        "fold_runs": state["fold_trained"],
        "history_rows": len(history),
        "test_rows": len(evaluation),
        "source_test_reports": names,
        "split_protocol": {
            "sha256": sha256(protocol_file), "seed": protocol["seed"], "real_photo_groups": len(protocol["real_groups"]),
            "development_only_train_images": len(protocol["development_only_ids"]),
        },
        "source_equal_steps_report": (EQUAL_STEPS / "summary.json").as_posix(),
        "files_sha256": {name: sha256(output / name)
                         for name in ("history.csv", "evaluation.csv", "fold_aggregate.csv", "runs.csv", "splits.csv",
                                      "equal_steps.csv")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path, help="Root of the verified Fashion backup")
    parser.add_argument("--output", type=Path, default=Path("data/fashion-training-results"))
    args = parser.parse_args()
    export(args.backup, args.output)


if __name__ == "__main__":
    main()
