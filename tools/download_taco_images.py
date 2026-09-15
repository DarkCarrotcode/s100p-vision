from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

from PIL import Image


def valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def download_one(item: dict, root: Path, retries: int) -> tuple[str, str]:
    destination = root / item["file_name"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and valid_image(destination):
        return item["file_name"], "cached"
    urls = [item.get("flickr_640_url"), item.get("flickr_url"), item.get("coco_url")]
    urls = [url for url in urls if url]
    last_error = "no URL"
    for attempt in range(retries):
        for url in urls:
            temporary = destination.with_suffix(destination.suffix + ".part")
            try:
                request = Request(url, headers={"User-Agent": "sanitation-vision/0.1 dataset preparation"})
                with urlopen(request, timeout=30) as response, temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if not valid_image(temporary):
                    raise ValueError("downloaded file is not a valid image")
                temporary.replace(destination)
                return item["file_name"], "downloaded"
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
                temporary.unlink(missing_ok=True)
        time.sleep(min(2 ** attempt, 5))
    return item["file_name"], last_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent, resumable TACO image downloader")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--image-ids", type=int, nargs="+", help="Only download or revalidate selected COCO image IDs")
    args = parser.parse_args()
    with open(args.annotations, "r", encoding="utf-8") as stream:
        images = json.load(stream)["images"]
    if args.image_ids:
        wanted = set(args.image_ids)
        images = [item for item in images if int(item["id"]) in wanted]
        missing_ids = sorted(wanted - {int(item["id"]) for item in images})
        if missing_ids:
            raise SystemExit(f"Unknown image IDs: {missing_ids}")
    if args.limit:
        images = images[: args.limit]
    root = Path(args.output)
    counts = {"downloaded": 0, "cached": 0, "failed": 0}
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(download_one, item, root, args.retries) for item in images]
        for index, future in enumerate(as_completed(futures), start=1):
            name, status = future.result()
            if status in counts:
                counts[status] += 1
            else:
                counts["failed"] += 1
                errors.append({"file_name": name, "error": status})
            if index % 50 == 0 or index == len(futures):
                print(f"{index}/{len(futures)} downloaded={counts['downloaded']} cached={counts['cached']} failed={counts['failed']}", flush=True)
    report = {"total": len(images), **counts, "errors": errors}
    root.mkdir(parents=True, exist_ok=True)
    (root / "download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    raise SystemExit(0 if not errors else 2)


if __name__ == "__main__":
    main()
