"""Pin the hardware runner's QPU-usage accounting against a fake job object.

This exists because of a real bug caught during the first calibration run:
``_reported_qpu_seconds`` read ``job.metrics()["usage"]["quantum_seconds"]``,
which is not a key IBM's client exposes, so it silently fell through to
"unavailable" and the ledger under-reported a paid job as 0.0s spent. The fix
uses the documented ``RuntimeJobV2.usage(partial=True)`` method. These tests
use a stand-in object rather than a live account, so the accessor is pinned
without spending any of the (non-refundable) budget.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
sys.path.insert(0, str(_REPO_ROOT / "src"))

hardware_arm = importlib.import_module("run_hardware_arm")


class _FakeJob:
    def __init__(self, seconds=None, raises=False):
        self._seconds = seconds
        self._raises = raises

    def usage(self, partial: bool = False) -> float:
        if self._raises:
            raise RuntimeError("network error")
        return self._seconds


def test_reported_qpu_seconds_uses_the_documented_usage_method():
    job = _FakeJob(seconds=12.34)
    assert hardware_arm._reported_qpu_seconds(job) == pytest.approx(12.34)


def test_reported_qpu_seconds_reports_zero_as_a_real_float_not_a_string():
    """0.0 is a legitimate reading (e.g. usage accounting not caught up yet);
    it must stay numeric so the ledger's sum still includes it, but the caller
    is expected to warn rather than trust it silently -- see main()."""

    job = _FakeJob(seconds=0.0)
    result = hardware_arm._reported_qpu_seconds(job)
    assert isinstance(result, float)
    assert result == 0.0


def test_reported_qpu_seconds_never_raises():
    job = _FakeJob(raises=True)
    result = hardware_arm._reported_qpu_seconds(job)
    assert isinstance(result, str)
    assert "unavailable" in result


def test_ledger_accumulates_numeric_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware_arm, "OUT_DIR", tmp_path)
    monkeypatch.setattr(hardware_arm, "LEDGER", tmp_path / "usage_ledger.json")

    hardware_arm._record_usage("SUBMIT", "ibm_marrakesh", 16, 1024, 3.5, job_id="abc")
    hardware_arm._record_usage("SUBMIT", "ibm_marrakesh", 16, 1024, 2.5, job_id="def")

    ledger = json.loads((tmp_path / "usage_ledger.json").read_text(encoding="utf-8"))
    assert ledger["total_qpu_seconds"] == pytest.approx(6.0)
    assert [e["job_id"] for e in ledger["entries"]] == ["abc", "def"]


def test_ledger_does_not_silently_drop_a_failed_read(tmp_path, monkeypatch, capsys):
    """The old bug: an unreadable usage value must not vanish into the total
    without a visible warning -- that is exactly what let 0.0s go unnoticed."""

    monkeypatch.setattr(hardware_arm, "OUT_DIR", tmp_path)
    monkeypatch.setattr(hardware_arm, "LEDGER", tmp_path / "usage_ledger.json")

    hardware_arm._record_usage(
        "SUBMIT", "ibm_marrakesh", 16, 1024, "unavailable (RuntimeError: x)",
        job_id="ghi",
    )
    ledger = json.loads((tmp_path / "usage_ledger.json").read_text(encoding="utf-8"))
    assert ledger["total_qpu_seconds"] == 0.0
    assert "WARNING" in capsys.readouterr().out


def test_ledger_warns_on_a_reported_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hardware_arm, "OUT_DIR", tmp_path)
    monkeypatch.setattr(hardware_arm, "LEDGER", tmp_path / "usage_ledger.json")

    hardware_arm._record_usage("SUBMIT", "ibm_marrakesh", 16, 1024, 0.0, job_id="jkl")
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "jkl" in out


def test_ledger_does_not_warn_on_a_reported_zero_in_dry_run(tmp_path, monkeypatch, capsys):
    """A dry run legitimately reports 0.0s -- that must not trip the same
    "check the dashboard" warning meant for a real, possibly-underreported job."""

    monkeypatch.setattr(hardware_arm, "OUT_DIR", tmp_path)
    monkeypatch.setattr(hardware_arm, "LEDGER", tmp_path / "usage_ledger.json")

    hardware_arm._record_usage("DRY RUN", "dry-run", 16, 1024, 0.0, job_id=None)
    assert "WARNING" not in capsys.readouterr().out
