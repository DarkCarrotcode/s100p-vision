from __future__ import annotations

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time

import requests


def chunk_ranges(prefix_bytes: int, total_bytes: int, chunk_bytes: int) -> list[tuple[int, int]]:
    if not 0 < prefix_bytes < total_bytes:
        raise ValueError("prefix length must be inside the remote file")
    if chunk_bytes <= 0:
        raise ValueError("chunk length must be positive")
    ranges = []
    start = prefix_bytes
    while start < total_bytes:
        end = min(total_bytes - 1, start + chunk_bytes - 1)
        ranges.append((start, end))
        start = end + 1
    return ranges


def download_range(
    url: str, start: int, end: int, output: Path, attempts: int
) -> tuple[int, int, str, int]:
    expected = end - start + 1
    if output.is_file() and output.stat().st_size == expected:
        return start, end, "validated_existing", 0
    temporary = output.with_name(f"{output.name}.part")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                allow_redirects=True,
                stream=True,
                timeout=(30, 300),
            ) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError(f"server returned HTTP {response.status_code}, not 206")
                expected_prefix = f"bytes {start}-{end}/"
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(expected_prefix):
                    raise ValueError(f"unexpected Content-Range: {content_range!r}")
                written = 0
                with temporary.open("wb") as stream:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            stream.write(block)
                            written += len(block)
                if written != expected:
                    raise ValueError(f"received {written} bytes, expected {expected}")
                os.replace(temporary, output)
                return start, end, "remote_range", attempt
        except (requests.RequestException, OSError, ValueError) as error:
            last_error = error
            if temporary.exists():
                temporary.unlink()
            if attempt < attempts:
                time.sleep(min(10.0, 0.5 * 2 ** (attempt - 1)))
    raise RuntimeError(f"range {start}-{end} failed after {attempts} attempts: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume an explicit-size remote file in validated HTTP Range chunks."
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--total-bytes", required=True, type=int)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--chunks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-bytes", type=int, default=32 * 1024 * 1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=12)
    args = parser.parse_args()
    if not args.url.lower().startswith("https://"):
        raise SystemExit("only HTTPS sources are accepted")
    expected_sha256 = args.expected_sha256.lower()
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise SystemExit("expected-sha256 must be 64 lowercase hexadecimal characters")
    if not 1 <= args.workers <= 12 or args.attempts <= 0:
        raise SystemExit("workers must be 1..12 and attempts must be positive")
    prefix = args.prefix.resolve()
    if not prefix.is_file() or prefix.read_bytes()[:4] != b"PK\x03\x04":
        raise SystemExit("prefix must exist and begin with a ZIP local-file signature")
    ranges = chunk_ranges(prefix.stat().st_size, args.total_bytes, args.chunk_bytes)
    args.chunks.mkdir(parents=True, exist_ok=True)
    paths = {
        (start, end): args.chunks / f"chunk_{start}_{end}.bin" for start, end in ranges
    }
    missing = sum(
        not path.is_file() or path.stat().st_size != end - start + 1
        for (start, end), path in paths.items()
    )
    print(f"prepared {len(ranges)} chunks; {missing} require download", flush=True)
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_range, args.url, start, end, paths[(start, end)], args.attempts):
            (start, end)
            for start, end in ranges
        }
        for future in as_completed(futures):
            start, end, source, attempts = future.result()
            completed += 1
            if completed % 12 == 0 or completed == len(ranges):
                print(
                    f"validated {completed}/{len(ranges)} chunks; latest={start}-{end}, "
                    f"source={source}, attempts={attempts}",
                    flush=True,
                )

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.part")
    digest = hashlib.sha256()
    written = 0
    with temporary.open("wb") as destination:
        for source in [prefix, *(paths[key] for key in ranges)]:
            with source.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    destination.write(block)
                    digest.update(block)
                    written += len(block)
    actual_sha256 = digest.hexdigest()
    if written != args.total_bytes or actual_sha256 != expected_sha256:
        raise SystemExit(
            f"assembled verification failed: bytes={written}/{args.total_bytes}, "
            f"sha256={actual_sha256}/{expected_sha256}; keeping {temporary} for diagnosis"
        )
    os.replace(temporary, output)
    print(f"verified complete file: bytes={written}, sha256={actual_sha256}", flush=True)


if __name__ == "__main__":
    main()
