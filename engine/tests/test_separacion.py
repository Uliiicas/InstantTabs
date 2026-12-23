"""Comando de Demucs (sin correrlo)."""
from pathlib import Path

from instanttabs import separation


def test_una_pasada_por_defecto(monkeypatch):
    monkeypatch.delenv("INSTANTTABS_DEMUCS_SHIFTS", raising=False)
    cmd = separation.demucs_command(Path("a.wav"), Path("out"))
    assert "--shifts" not in cmd and cmd[-1] == "a.wav" and "--two-stems" in cmd


def test_varias_pasadas(monkeypatch):
    monkeypatch.setenv("INSTANTTABS_DEMUCS_SHIFTS", "5")
    cmd = separation.demucs_command(Path("a.wav"), Path("out"))
    assert cmd[cmd.index("--shifts") + 1] == "5"


def test_valor_raro(monkeypatch):
    monkeypatch.setenv("INSTANTTABS_DEMUCS_SHIFTS", "muchas")
    assert separation.shifts() == 1
    monkeypatch.setenv("INSTANTTABS_DEMUCS_SHIFTS", "99")
    assert separation.shifts() == 20
