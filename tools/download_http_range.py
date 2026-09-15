from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import time

import requests


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Atomically download and validate one explicit HTTP byte range."
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--attempts", type=int, default=12)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.start < 0 or args.end < args.start:
        raise SystemExit("range must satisfy 0 <= start <= end")
    if args.attempts <= 0:
        raise SystemExit("attempts must be positive")
    if args.sha256 is not None and (
        len(args.sha256) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in args.sha256)
    ):
        raise SystemExit("sha256 must contain exactly 64 hexadecimal characters")

    expected_length = args.end - args.start + 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.name}.part")
    last_error: Exception | None = None
    for attempt in range(1, args.attempts + 1):
        try:
            with requests.get(
                args.url,
                headers={"Range": f"bytes={args.start}-{args.end}"},
                allow_redirects=True,
                stream=True,
                timeout=(30, 300),
            ) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError(
                        f"server ignored Range and returned HTTP {response.status_code}"
                    )
                content_range = response.headers.get("Content-Range", "")
                expected_prefix = f"bytes {args.start}-{args.end}/"
                if not content_range.startswith(expected_prefix):
                    raise ValueError(f"unexpected Content-Range: {content_range!r}")
                digest = hashlib.sha256()
                written = 0
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                            digest.update(chunk)
                            written += len(chunk)
                if written != expected_length:
                    raise ValueError(
                        f"range length mismatch: received {written}, expected {expected_length}"
                    )
                actual_sha256 = digest.hexdigest()
                if args.sha256 is not None and actual_sha256 != args.sha256.lower():
                    raise ValueError(
                        f"range SHA-256 mismatch: {actual_sha256} != {args.sha256.lower()}"
                    )
                os.replace(temporary, args.output)
                print(
                    f"verified bytes {args.start}-{args.end}: "
                    f"{written} bytes, sha256={actual_sha256}, attempts={attempt}"
                )
                return
        except (requests.RequestException, OSError, ValueError) as error:
            last_error = error
            if temporary.exists():
                temporary.unlink()
            if attempt < args.attempts:
                time.sleep(min(10.0, 0.5 * 2 ** (attempt - 1)))
    raise SystemExit(f"range download failed after {args.attempts} attempts: {last_error}")


if __name__ == "__main__":
    main()
