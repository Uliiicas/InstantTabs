"""Comando de Demucs (sin correrlo)."""
from pathlib import Path

from instanttabs import separation


def test_cinco_pasadas_por_defecto(monkeypatch):
    monkeypatch.delenv("INSTANTTABS_DEMUCS_SHIFTS", raising=False)
    cmd = separation.demucs_command(Path("a.wav"), Path("out"))
    assert cmd[cmd.index("--shifts") + 1] == "5" and cmd[-1] == "a.wav" and "--two-stems" in cmd


def test_una_pasada(monkeypatch):
    monkeypatch.setenv("INSTANTTABS_DEMUCS_SHIFTS", "1")
    assert "--shifts" not in separation.demucs_command(Path("a.wav"), Path("out"))


def test_varias_pasadas(monkeypatch):
    monkeypatch.setenv("INSTANTTABS_DEMUCS_SHIFTS", "5")
    cmd = separation.demucs_command(Path("a.wav"), Path("out"))
    assert cmd[cmd.index("--shifts") + 1] == "5"


def test_valor_raro(monkeypatch):
    monkeypatch.setenv("INSTANTTABS_DEMUCS_SHIFTS", "muchas")
    assert separation.shifts() == separation.SHIFTS
    monkeypatch.setenv("INSTANTTABS_DEMUCS_SHIFTS", "99")
    assert separation.shifts() == 20
