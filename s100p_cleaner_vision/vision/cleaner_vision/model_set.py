from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


MODEL_SET_PROTOCOL = "cleaner.vision-candidate-model-set/1.0"
EXPECTED_ROLES = {"obstacle", "search", "refine", "surface"}
OPTIONAL_MODEL_PROTOCOL = "cleaner.vision-optional-model-candidate/1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_candidate_model_set(
    manifest_path: str | Path,
    *,
    require_artifacts: bool,
) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != MODEL_SET_PROTOCOL:
        raise ValueError("unsupported candidate model-set schema")
    if payload.get("status") != "candidates_not_deployable":
        raise ValueError("candidate model set must not claim deployment qualification")
    models = payload.get("models")
    if not isinstance(models, list) or len(models) != len(EXPECTED_ROLES):
        raise ValueError("candidate model set must contain exactly four model roles")
    roles = [model.get("role") for model in models if isinstance(model, dict)]
    if len(roles) != len(models) or set(roles) != EXPECTED_ROLES or len(set(roles)) != len(roles):
        raise ValueError("candidate model roles are missing or duplicated")
    qualification = payload.get("qualification")
    if not isinstance(qualification, dict) or not qualification:
        raise ValueError("candidate model set lacks qualification gates")
    if any(value is not False for value in qualification.values()):
        raise ValueError("an unverified candidate qualification gate is not false")

    optional_candidates = payload.get("optional_candidates", [])
    if not isinstance(optional_candidates, list):
        raise ValueError("optional_candidates must be a list")
    optional_roles: set[str] = set()
    optional_manifests: list[dict[str, Any]] = []
    for candidate in optional_candidates:
        if not isinstance(candidate, dict):
            raise ValueError("optional candidate entry must be an object")
        role = candidate.get("role")
        if not isinstance(role, str) or not role or role in optional_roles:
            raise ValueError("optional candidate roles are missing or duplicated")
        optional_roles.add(role)
        activation = candidate.get("activation")
        if not isinstance(activation, str) or not activation.startswith("disabled_"):
            raise ValueError(f"optional candidate {role} must remain disabled")
        manifest_name = candidate.get("manifest")
        if (
            not isinstance(manifest_name, str)
            or not manifest_name
            or Path(manifest_name).name != manifest_name
        ):
            raise ValueError(f"optional candidate {role} has an unsafe manifest path")
        candidate_manifest = manifest_file.parent / manifest_name
        if not candidate_manifest.is_file():
            raise ValueError(f"optional candidate manifest is missing for role {role}")
        candidate_payload = json.loads(candidate_manifest.read_text(encoding="utf-8"))
        if (
            not isinstance(candidate_payload, dict)
            or candidate_payload.get("schema") != OPTIONAL_MODEL_PROTOCOL
            or candidate_payload.get("role") != role
        ):
            raise ValueError(f"optional candidate manifest contract mismatch for role {role}")
        candidate_qualification = candidate_payload.get("qualification")
        if not isinstance(candidate_qualification, dict) or not candidate_qualification:
            raise ValueError(f"optional candidate {role} lacks qualification gates")
        if any(value is not False for value in candidate_qualification.values()):
            raise ValueError(f"optional candidate {role} claims an unverified qualification")
        optional_manifests.append({
            "role": role,
            "path": str(candidate_manifest.resolve()),
            "sha256": _sha256(candidate_manifest),
            "disabled": True,
            "qualification_gates": sorted(candidate_qualification),
        })

    artifacts: list[dict[str, Any]] = []
    all_verified = True
    for model in models:
        path = Path(str(model.get("host_source", "")))
        expected_bytes = model.get("bytes")
        expected_sha = model.get("sha256")
        if (
            not isinstance(expected_bytes, int)
            or isinstance(expected_bytes, bool)
            or expected_bytes <= 0
            or not isinstance(expected_sha, str)
            or len(expected_sha) != 64
        ):
            raise ValueError(f"invalid artifact contract for role {model['role']}")
        present = path.is_file()
        actual_bytes = path.stat().st_size if present else None
        actual_sha = _sha256(path) if present else None
        verified = bool(
            present and actual_bytes == expected_bytes and actual_sha == expected_sha
        )
        if require_artifacts and not verified:
            raise ValueError(f"artifact verification failed for role {model['role']}")
        all_verified &= verified
        artifacts.append({
            "role": model["role"],
            "path": str(path),
            "present": present,
            "expected_bytes": expected_bytes,
            "actual_bytes": actual_bytes,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "verified": verified,
        })
    return {
        "schema": "cleaner.vision-candidate-model-set-verification/1.0",
        "manifest_path": str(manifest_file),
        "manifest_sha256": _sha256(manifest_file),
        "artifacts_required": require_artifacts,
        "all_artifacts_verified": all_verified,
        "artifacts": artifacts,
        "optional_manifests": optional_manifests,
        "deployment_eligible": False,
        "motion_authorized": False,
        "remaining_gates": [name for name, passed in qualification.items() if not passed],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase-A candidate model artifacts")
    parser.add_argument("manifest")
    parser.add_argument("--require-artifacts", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    report = verify_candidate_model_set(
        args.manifest, require_artifacts=args.require_artifacts
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
