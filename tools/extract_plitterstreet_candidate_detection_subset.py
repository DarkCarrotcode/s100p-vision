from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any
import zlib
from zipfile import ZipFile

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.extract_plitterstreet_grouped_eval import choose_one_per_group


SPLITS = ("train", "val", "test")
SOURCE_TO_RUNTIME = {
    "Plastic": (0, "candidate_plastic"),
    "Pile": (1, "candidate_pile"),
    "Face mask": (2, "candidate_face_mask"),
    "Trash bin": (3, "bin"),
}
RARE_TRAIN_CLASSES = ("Pile", "Face mask", "Trash bin")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def yolo_line(annotation: dict[str, Any], width: int, height: int, class_id: int) -> str:
    x, y, box_width, box_height = (float(value) for value in annotation["bbox"])
    values = (
        (x + box_width / 2.0) / width,
        (y + box_height / 2.0) / height,
        box_width / width,
        box_height / height,
    )
    if any(not 0.0 <= value <= 1.0 for value in values) or values[2] <= 0 or values[3] <= 0:
        raise ValueError(f"cleaned annotation {annotation['id']} produced invalid YOLO coordinates")
    return f"{class_id} " + " ".join(f"{value:.9f}" for value in values)


def choose_training_frames(
    dataset: dict[str, Any], rare_per_group: int,
) -> list[dict[str, Any]]:
    """Keep the label-agnostic group anchor and add only train-side rare positives."""
    base = choose_one_per_group(dataset)
    if rare_per_group <= 0:
        return base
    categories = {int(row["id"]): str(row["name"]) for row in dataset["categories"]}
    names_by_image: dict[int, set[str]] = defaultdict(set)
    for annotation in dataset["annotations"]:
        names_by_image[int(annotation["image_id"])].add(
            categories[int(annotation["category_id"])]
        )
    images_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in dataset["images"]:
        images_by_group[str(image["capture_group"])].append(image)
    selected = {int(image["id"]): image for image in base}
    for group, images in sorted(images_by_group.items()):
        for category in RARE_TRAIN_CLASSES:
            candidates = [
                image for image in images
                if category in names_by_image[int(image["id"])]
            ]
            candidates.sort(
                key=lambda image: hashlib.sha256(
                    f"{group}\0{category}\0{image['file_name']}".encode("utf-8")
                ).hexdigest()
            )
            for image in candidates[:rare_per_group]:
                selected[int(image["id"])] = image
    return sorted(
        selected.values(),
        key=lambda image: (str(image["capture_group"]), str(image["file_name"])),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract one hash-selected pLitterStreet frame per grouped sequence for candidate-role training"
    )
    parser.add_argument("--annotations-root", required=True, type=Path)
    images_source = parser.add_mutually_exclusive_group(required=True)
    images_source.add_argument("--images-url")
    images_source.add_argument(
        "--images-zip", type=Path,
        help="Local official images.zip; avoids one HTTP range request per selected image",
    )
    parser.add_argument("--reuse-eval-root", type=Path)
    parser.add_argument(
        "--reuse-candidate-root", type=Path,
        help="Previously immutable candidate subset whose matching image hashes may be reused",
    )
    parser.add_argument(
        "--train-rare-per-group", type=int, default=0,
        help="Add up to N train-only frames per group for each Pile/Face mask/Trash bin class",
    )
    parser.add_argument(
        "--download-workers", type=int, default=1,
        help="Concurrent remote ZIP readers; ignored for a local ZIP",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume only an incomplete output (no report.json/dataset.yaml), revalidating existing images",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.train_rare_per_group < 0:
        raise SystemExit("--train-rare-per-group must be nonnegative")
    if args.download_workers < 1:
        raise SystemExit("--download-workers must be positive")
    output = args.output.resolve()
    if output.exists():
        if not args.resume:
            raise SystemExit(f"refusing to overwrite immutable candidate subset: {output}")
        if (output / "report.json").exists() or (output / "dataset.yaml").exists():
            raise SystemExit(f"refusing to resume a completed candidate subset: {output}")
        for split in SPLITS:
            if not (output / "images" / split).is_dir():
                raise SystemExit(f"resume output lacks images/{split}: {output}")
            if not (output / "labels" / split).is_dir():
                raise SystemExit(f"resume output lacks labels/{split}: {output}")
    else:
        for split in SPLITS:
            (output / "images" / split).mkdir(parents=True, exist_ok=False)
            (output / "labels" / split).mkdir(parents=True, exist_ok=False)

    reuse_by_name: dict[tuple[str, str], tuple[Path, str, str]] = {}
    reuse_root = args.reuse_eval_root.resolve() if args.reuse_eval_root else None
    if reuse_root is not None:
        reuse_report = json.loads((reuse_root / "report.json").read_text(encoding="utf-8"))
        for record in reuse_report["records"]:
            source = reuse_root / "images" / str(record["split"]) / str(record["file_name"])
            reuse_by_name[(str(record["split"]), str(record["file_name"]))] = (
                source, str(record["payload_sha256"]), "grouped_eval_v1",
            )
    candidate_reuse_root = (
        args.reuse_candidate_root.resolve() if args.reuse_candidate_root else None
    )
    if candidate_reuse_root is not None:
        candidate_report = json.loads(
            (candidate_reuse_root / "report.json").read_text(encoding="utf-8")
        )
        for record in candidate_report["records"]:
            source = (
                candidate_reuse_root / "images" / str(record["split"])
                / str(record["file_name"])
            )
            reuse_by_name[(str(record["split"]), str(record["file_name"]))] = (
                source, str(record["payload_sha256"]), "candidate_subset",
            )

    if args.images_url:
        try:
            from remotezip import RemoteZip
        except ImportError as error:
            raise SystemExit("remotezip is required") from error
        archive_context = RemoteZip(args.images_url)
        source_archive = {"url": args.images_url}
    else:
        images_zip = args.images_zip.resolve()
        if not images_zip.is_file():
            raise SystemExit(f"local images ZIP does not exist: {images_zip}")
        archive_context = ZipFile(images_zip)
        source_archive = {
            "path": str(images_zip),
            "sha256": sha256_path(images_zip),
        }

    datasets = {}
    selected_by_split = {}
    annotations_by_split_image = {}
    categories_by_split = {}
    source_files = {}
    for split in SPLITS:
        path = (args.annotations_root / f"annotations_{split}.json").resolve()
        payload = path.read_bytes()
        dataset = json.loads(payload)
        datasets[split] = dataset
        selected_by_split[split] = (
            choose_training_frames(dataset, args.train_rare_per_group)
            if split == "train"
            else choose_one_per_group(dataset)
        )
        categories = {int(item["id"]): str(item["name"]) for item in dataset["categories"]}
        if set(categories.values()) != set(SOURCE_TO_RUNTIME):
            raise ValueError(f"unexpected source categories: {categories}")
        categories_by_split[split] = categories
        by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in dataset["annotations"]:
            by_image[int(annotation["image_id"])].append(annotation)
        annotations_by_split_image[split] = by_image
        source_files[split] = {"path": str(path), "sha256": sha256_bytes(payload)}

    records = []
    remote_payloads: dict[str, Future[bytes]] = {}
    executor: ThreadPoolExecutor | None = None
    worker_local = threading.local()
    if args.images_url and args.download_workers > 1:
        executor = ThreadPoolExecutor(max_workers=args.download_workers)

        def read_remote_member(member: str) -> bytes:
            last_error: Exception | None = None
            for attempt in range(6):
                try:
                    worker_archive = getattr(worker_local, "archive", None)
                    if worker_archive is None:
                        worker_archive = RemoteZip(args.images_url)
                        worker_local.archive = worker_archive
                    return worker_archive.read(member)
                except Exception as error:
                    last_error = error
                    worker_archive = getattr(worker_local, "archive", None)
                    if worker_archive is not None:
                        worker_archive.close()
                    worker_local.archive = None
                    if attempt < 5:
                        time.sleep(min(60.0, 2.0 ** (attempt + 1)))
            assert last_error is not None
            raise last_error

        for split in SPLITS:
            for image_record in selected_by_split[split]:
                name = str(image_record["file_name"])
                existing = output / "images" / split / name
                if (split, name) not in reuse_by_name and not existing.is_file():
                    member = f"images/{name}"
                    remote_payloads[member] = executor.submit(read_remote_member, member)
    with archive_context as archive:
        info_by_name = {item.filename: item for item in archive.infolist()}
        for split in SPLITS:
            categories = categories_by_split[split]
            for image_record in selected_by_split[split]:
                name = str(image_record["file_name"])
                member = f"images/{name}"
                info = info_by_name.get(member)
                if info is None:
                    raise ValueError(f"missing remote ZIP member: {member}")
                reused_from = None
                destination = output / "images" / split / name
                reused_record = reuse_by_name.get((split, name))
                if destination.is_file():
                    source = destination
                    payload = destination.read_bytes()
                    reused_from = "interrupted_output"
                elif reused_record is not None:
                    source, expected_hash, reused_from = reused_record
                    payload = source.read_bytes()
                    if sha256_bytes(payload) != expected_hash:
                        raise ValueError(f"reused image hash mismatch: {source}")
                else:
                    payload = (
                        remote_payloads.pop(member).result()
                        if remote_payloads else archive.read(member)
                    )
                crc32 = zlib.crc32(payload) & 0xFFFFFFFF
                if crc32 != info.CRC:
                    raise ValueError(f"CRC mismatch for {member}")
                if reused_from in {"grouped_eval_v1", "candidate_subset"}:
                    shutil.copyfile(source, destination)
                elif reused_from is None:
                    destination.write_bytes(payload)
                with Image.open(destination) as image:
                    image.load()
                    size = image.size
                expected = (int(image_record["width"]), int(image_record["height"]))
                if size != expected:
                    raise ValueError(f"dimension mismatch for {member}: {size} != {expected}")
                annotations = annotations_by_split_image[split][int(image_record["id"])]
                lines = []
                source_counts: Counter[str] = Counter()
                runtime_counts: Counter[str] = Counter()
                for annotation in annotations:
                    source_name = categories[int(annotation["category_id"])]
                    class_id, runtime_name = SOURCE_TO_RUNTIME[source_name]
                    lines.append(yolo_line(annotation, size[0], size[1], class_id))
                    source_counts[source_name] += 1
                    runtime_counts[runtime_name] += 1
                (output / "labels" / split / f"{destination.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                records.append({
                    "split": split,
                    "image_id": int(image_record["id"]),
                    "file_name": name,
                    "capture_group": image_record["capture_group"],
                    "source_domain": image_record.get("source_domain"),
                    "payload_sha256": sha256_bytes(payload),
                    "remote_crc32": f"{info.CRC:08x}",
                    "downloaded_crc32": f"{crc32:08x}",
                    "reused_from_grouped_eval_v1": reused_from == "grouped_eval_v1",
                    "reused_from_candidate_subset": reused_from == "candidate_subset",
                    "resumed_from_interrupted_output": reused_from == "interrupted_output",
                    "width": size[0],
                    "height": size[1],
                    "annotation_count": len(annotations),
                    "source_category_counts": dict(sorted(source_counts.items())),
                    "runtime_category_counts": dict(sorted(runtime_counts.items())),
                })
    if executor is not None:
        executor.shutdown(wait=True)

    yaml = [
        f"path: {output.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for source_name, (class_id, runtime_name) in sorted(
        SOURCE_TO_RUNTIME.items(), key=lambda item: item[1][0]
    ):
        yaml.append(f"  {class_id}: {runtime_name}")
    (output / "dataset.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    split_report = {}
    for split in SPLITS:
        rows = [record for record in records if record["split"] == split]
        runtime_counts = sum(
            (Counter(record["runtime_category_counts"]) for record in rows), Counter()
        )
        split_report[split] = {
            "images": len(rows),
            "capture_groups": len({record["capture_group"] for record in rows}),
            "annotations": sum(record["annotation_count"] for record in rows),
            "runtime_category_counts": dict(sorted(runtime_counts.items())),
            "reused_images": sum(
                record["reused_from_grouped_eval_v1"]
                or record["reused_from_candidate_subset"]
                or record["resumed_from_interrupted_output"]
                for record in rows
            ),
        }
    group_sets = {
        split: {record["capture_group"] for record in records if record["split"] == split}
        for split in SPLITS
    }
    report = {
        "schema": (
            "plitterstreet-candidate-detection-subset/2"
            if args.train_rare_per_group else "plitterstreet-candidate-detection-subset/1"
        ),
        "source_files": source_files,
        "source_images_archive": source_archive,
        "selection": (
            "Validation/test use exactly one label-agnostic deterministic frame per V4 capture_group. "
            "Train keeps the same anchor and adds deterministic rare-positive frames inside train-only "
            f"groups, capped at {args.train_rare_per_group} per group and rare class."
        ),
        "train_rare_per_group": args.train_rare_per_group,
        "runtime_roles": {
            source: runtime for source, (_, runtime) in SOURCE_TO_RUNTIME.items()
        },
        "splits": split_report,
        "capture_group_overlap": {
            "train_val": len(group_sets["train"] & group_sets["val"]),
            "train_test": len(group_sets["train"] & group_sets["test"]),
            "val_test": len(group_sets["val"] & group_sets["test"]),
        },
        "all_crc_match": all(
            record["remote_crc32"] == record["downloaded_crc32"] for record in records
        ),
        "all_payload_hashes_unique": len({record["payload_sha256"] for record in records}) == len(records),
        "dataset_yaml": "dataset.yaml",
        "records": records,
        "training_role": "candidate search and bin obstacle pretraining only",
        "prohibited_use": (
            "candidate_* predictions must never update sweepable litter or create a cleaning route "
            "without the hash-bound traversable-surface/capacity/hazard promotion gate"
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "records"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
