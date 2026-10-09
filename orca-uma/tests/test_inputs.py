"""Unit tests for ORCA input generation (no external programs needed)."""

from pathlib import Path

import pytest

from uma_workflow.inputs import build_orca_input

XYZ = Path("/tmp/example/structure.xyz")
OET = Path("/home/wkb/MLP/acscat/uma-workflow/bin/oet_uma")


def test_opt_input():
    inp = build_orca_input(XYZ, "test_opt", job="opt", oet_script=OET)
    assert "ExtOpt OPT" in inp
    assert 'ProgExt "' in inp
    assert "* xyzfile 0 1" in inp


def test_nebts_input():
    inp = build_orca_input(XYZ, "test_neb", job="neb-ts", oet_script=OET)
    assert "ExtOpt NEB-TS" in inp


def test_freq_input():
    inp = build_orca_input(XYZ, "test_freq", job="freq", oet_script=OET)
    assert "ExtOpt NUMFREQ" in inp


def test_solvent_param():
    inp = build_orca_input(XYZ, "test_solv", job="opt", solvent="toluene", oet_script=OET)
    assert "--solvent toluene" in inp


def test_invalid_job():
    with pytest.raises(ValueError):
        build_orca_input(XYZ, "bad", job="not-a-job", oet_script=OET)


def test_gas_phase_no_solvent():
    inp = build_orca_input(XYZ, "test_gas", job="opt", solvent=None, oet_script=OET)
    assert "--solvent" not in inp
