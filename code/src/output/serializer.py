"""Strict serialization + validation of the output contract."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from ..models import CaseResult, Step

HEADER = ["case_id", "deletion_status", "steps_json"]


def serialize_steps(steps: Iterable[Step]) -> str:
    rows = []
    for s in steps:
        rows.append({
            "step_no": s.step_no,
            "phase": s.phase.value,
            "system_id": s.system_id,
            "resource_id": s.resource_id,
            "operation": s.operation,
            "state": s.state,
            "evidence_id": s.evidence_id,
        })
    return json.dumps(rows, sort_keys=True, separators=(",", ":"))


def write_output_csv(path: Path, results: list[CaseResult]) -> None:
    results = sorted(results, key=lambda r: r.case_id)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for r in results:
            w.writerow([r.case_id, r.deletion_status.value, serialize_steps(r.steps)])
