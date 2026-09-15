from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


TARGET_SCHEMA = "sanitation-target-ontology/1"
ALIGNMENT_SCHEMA = "dataset-semantic-alignment/1"
ALLOWED_ANNOTATION_TYPES = {"box", "polygon", "semantic_mask", "instance_mask"}
ALLOWED_DECISIONS = {"qualified", "pending", "rejected"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _nonempty_string(value: Any, field: str, reasons: list[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        reasons.append(f"{field} must be a non-empty string")
        return ""
    return value.strip()


def _https_url(value: Any, field: str, reasons: list[str]) -> str:
    text = _nonempty_string(value, field, reasons)
    if text:
        parsed = urlparse(text)
        if parsed.scheme != "https" or not parsed.netloc:
            reasons.append(f"{field} must be an absolute HTTPS URL")
    return text


def _string_list(value: Any, field: str, reasons: list[str], *, minimum: int = 1) -> list[str]:
    if not isinstance(value, list) or len(value) < minimum:
        reasons.append(f"{field} must contain at least {minimum} item(s)")
        return []
    result: list[str] = []
    for index, item in enumerate(value):
        result.append(_nonempty_string(item, f"{field}[{index}]", reasons))
    return [item for item in result if item]


def validate_target_ontology(target: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if target.get("schema") != TARGET_SCHEMA:
        reasons.append(f"target schema must be {TARGET_SCHEMA}")
    _nonempty_string(target.get("role"), "target.role", reasons)
    _nonempty_string(target.get("canonical_name"), "target.canonical_name", reasons)
    _nonempty_string(target.get("definition"), "target.definition", reasons)
    _string_list(target.get("include"), "target.include", reasons)
    _string_list(target.get("exclude"), "target.exclude", reasons)
    uses = target.get("required_annotation_uses")
    if not isinstance(uses, dict) or not uses:
        reasons.append("target.required_annotation_uses must be a non-empty object")
    else:
        for use, allowed in uses.items():
            _nonempty_string(use, "target.required_annotation_uses key", reasons)
            types = _string_list(allowed, f"target.required_annotation_uses.{use}", reasons)
            unknown = sorted(set(types) - ALLOWED_ANNOTATION_TYPES)
            if unknown:
                reasons.append(
                    f"target.required_annotation_uses.{use} has unsupported annotation types: {unknown}"
                )
    return reasons


def validate_alignment(
    target_path: Path,
    alignment_path: Path,
    *,
    required_use: str,
) -> dict[str, Any]:
    target_path = target_path.resolve()
    alignment_path = alignment_path.resolve()
    target = read_json_object(target_path)
    alignment = read_json_object(alignment_path)
    reasons = validate_target_ontology(target)

    if alignment.get("schema") != ALIGNMENT_SCHEMA:
        reasons.append(f"alignment schema must be {ALIGNMENT_SCHEMA}")
    dataset = alignment.get("dataset")
    if not isinstance(dataset, dict):
        reasons.append("alignment.dataset must be an object")
        dataset = {}
    _nonempty_string(dataset.get("name"), "alignment.dataset.name", reasons)
    _https_url(dataset.get("homepage"), "alignment.dataset.homepage", reasons)
    _nonempty_string(dataset.get("license"), "alignment.dataset.license", reasons)
    _https_url(dataset.get("license_url"), "alignment.dataset.license_url", reasons)

    source = alignment.get("source_class")
    if not isinstance(source, dict):
        reasons.append("alignment.source_class must be an object")
        source = {}
    _nonempty_string(source.get("name"), "alignment.source_class.name", reasons)
    _nonempty_string(source.get("definition"), "alignment.source_class.definition", reasons)
    annotation_type = _nonempty_string(
        source.get("annotation_type"), "alignment.source_class.annotation_type", reasons
    )
    if annotation_type and annotation_type not in ALLOWED_ANNOTATION_TYPES:
        reasons.append(f"unsupported source annotation type: {annotation_type}")
    evidence_urls = _string_list(
        source.get("evidence_urls"), "alignment.source_class.evidence_urls", reasons
    )
    for index, url in enumerate(evidence_urls):
        _https_url(url, f"alignment.source_class.evidence_urls[{index}]", reasons)

    target_ref = alignment.get("target")
    if not isinstance(target_ref, dict):
        reasons.append("alignment.target must be an object")
        target_ref = {}
    if target_ref.get("role") != target.get("role"):
        reasons.append("alignment.target.role does not match target ontology role")
    expected_relative = target_path.name
    if target_ref.get("ontology_path") != expected_relative:
        reasons.append(
            f"alignment.target.ontology_path must be {expected_relative!r} for this audit"
        )
    target_sha = sha256_file(target_path)
    if target_ref.get("ontology_sha256") != target_sha:
        reasons.append("alignment target ontology SHA-256 does not match the supplied ontology")

    requested_uses = _string_list(
        alignment.get("requested_uses"), "alignment.requested_uses", reasons
    )
    if required_use not in requested_uses:
        reasons.append(f"required use {required_use!r} is absent from requested_uses")
    use_contracts = target.get("required_annotation_uses", {})
    if required_use not in use_contracts:
        reasons.append(f"required use {required_use!r} is undefined by target ontology")
    elif annotation_type and annotation_type not in use_contracts[required_use]:
        reasons.append(
            f"annotation type {annotation_type!r} cannot support required use {required_use!r}"
        )

    review = alignment.get("review")
    if not isinstance(review, dict):
        reasons.append("alignment.review must be an object")
        review = {}
    decision = _nonempty_string(review.get("decision"), "alignment.review.decision", reasons)
    if decision and decision not in ALLOWED_DECISIONS:
        reasons.append(f"alignment.review.decision must be one of {sorted(ALLOWED_DECISIONS)}")
    _nonempty_string(review.get("reviewer"), "alignment.review.reviewer", reasons)
    _nonempty_string(review.get("rationale"), "alignment.review.rationale", reasons)
    reviewed_at = _nonempty_string(review.get("reviewed_at"), "alignment.review.reviewed_at", reasons)
    if reviewed_at:
        try:
            timestamp = datetime.fromisoformat(reviewed_at)
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                reasons.append("alignment.review.reviewed_at must include a timezone offset")
        except ValueError:
            reasons.append("alignment.review.reviewed_at must be ISO-8601")
    qualified_uses = _string_list(
        review.get("qualified_uses"), "alignment.review.qualified_uses", reasons, minimum=0
    )

    structurally_valid = not reasons
    qualified = structurally_valid and decision == "qualified" and required_use in qualified_uses
    if structurally_valid and decision != "qualified":
        reasons.append(f"semantic alignment review decision is {decision!r}, not 'qualified'")
    elif structurally_valid and required_use not in qualified_uses:
        reasons.append(f"review does not qualify required use {required_use!r}")

    return {
        "schema": "dataset-semantic-alignment-report/1",
        "qualified": qualified,
        "required_use": required_use,
        "dataset": dataset.get("name"),
        "source_class": source.get("name"),
        "source_annotation_type": annotation_type,
        "target_role": target.get("role"),
        "decision": decision,
        "reasons": reasons,
        "target_ontology": str(target_path),
        "target_ontology_sha256": target_sha,
        "alignment": str(alignment_path),
        "alignment_sha256": sha256_file(alignment_path),
    }
