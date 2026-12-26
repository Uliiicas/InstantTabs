"""Baja de Zenodo solo los archivos que hacen falta de adentro de un zip enorme (pedidos HTTP por tramos).

EG-IPT son 135 GB; de ahí se usan unas 3.500 notas. ``datos/banco.json.gz`` trae la posición de cada una dentro del zip.
"""
from __future__ import annotations

import struct
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GAP = 400_000  # si entre dos archivos sobran menos bytes que esto conviene un solo pedido
CHUNK = 24_000_000


def _range(url: str, a: int, b: int, tries: int = 9) -> bytes:
    err: Exception | None = None
    for k in range(tries):
        wait = min(60, 2 ** k)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8", "Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=180) as f:
                if f.status != 206:
                    raise OSError(f"el servidor no aceptó el tramo (HTTP {f.status})")
                d = f.read()
            if len(d) == b - a:
                return d
            err = OSError(f"llegaron {len(d)} de {b - a} bytes")
        except urllib.error.HTTPError as e:
            err = e
            if e.code in (429, 503) and (e.headers.get("Retry-After") or "").isdigit():
                wait = min(120, int(e.headers["Retry-After"]) + 1)
        except OSError as e:
            err = e
        time.sleep(wait)
    raise OSError(f"no se pudo bajar {url} [{a}-{b}]: {err}")


def _fix_wav(raw: bytes) -> bytes:
    """Un wav cortado sigue siendo un wav válido si la cabecera dice cuánto audio quedó."""
    b = bytearray(raw)
    i = 12
    while i + 8 <= len(b):
        n = struct.unpack("<I", b[i + 4:i + 8])[0]
        if bytes(b[i:i + 4]) == b"data":
            have = len(b) - i - 8
            have -= have % 12  # múltiplo de cualquier cuadro de 16 o 24 bits, mono o estéreo
            if have < n:
                b = b[:i + 8 + have]
                b[i + 4:i + 8] = struct.pack("<I", have)
                b[4:8] = struct.pack("<I", len(b) - 8)
            break
        i += 8 + n + (n & 1)
    return bytes(b)


def _member(buf: bytes, name: str, method: int, comp: int, size: int, max_raw: int | None) -> bytes:
    if buf[:4] != b"PK\x03\x04":
        raise OSError(f"{name}: la posición guardada no coincide con el zip")
    n, x = struct.unpack("<HH", buf[26:30])
    body = buf[30 + n + x:30 + n + x + comp]
    raw = zlib.decompressobj(-15).decompress(body) if method == 8 else body
    if max_raw and size > max_raw:
        return _fix_wav(raw[:max_raw])
    if len(raw) != size:
        raise OSError(f"{name}: llegó cortado")
    return raw


def fetch(record: str, key: str, files: dict, out: Path, max_raw: int | None = None, workers: int = 6) -> int:
    """``files``: nombre dentro del zip → [posición, bytes comprimidos, bytes, método]. Saltea lo que ya está."""
    url = f"https://zenodo.org/api/records/{record}/files/{key}/content"
    todo = []
    for name, (off, comp, size, method) in files.items():
        if (out / name).exists():
            continue
        want = comp if not max_raw or size <= max_raw else min(comp, int(comp * max_raw / size * 1.25) + 60_000)
        todo.append((off, off + 30 + len(name.encode()) + 256 + want, name, comp, size, method))
    todo.sort()
    groups: list[list] = []
    for t in todo:
        if groups and t[0] - groups[-1][-1][1] < GAP and t[1] - groups[-1][0][0] < CHUNK:
            groups[-1].append(t)
        else:
            groups.append([t])

    def run(g):
        a, b = g[0][0], max(t[1] for t in g)
        d = _range(url, a, b)
        for off, _, name, comp, size, method in g:
            raw = _member(d[off - a:], name, method, comp, size, max_raw)
            p = out / name
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".parte")
            tmp.write_bytes(raw)
            tmp.rename(p)
        return b - a

    with ThreadPoolExecutor(workers) as ex:
        done = sum(ex.map(run, groups))
    print(f"{key}: {len(todo)} archivos nuevos en {len(groups)} pedidos, {done / 1e6:.0f} MB", flush=True)
    return len(todo)
