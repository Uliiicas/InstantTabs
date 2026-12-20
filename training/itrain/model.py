"""Separa nmp.onnx en «frontal fijo» + «cabeza entrenable» y vuelve a unirlos.

- Frontal: CQT + apilado armónico (sin parámetros entrenables).
- Cabeza: las convoluciones que producen ``note``, ``onset`` y ``contour``
  (≈16 700 parámetros), convertida a PyTorch con onnx2torch.

El ONNX exportado conserva nombres de entrada y salida del original, así que
el motor lo carga igual que ``nmp.onnx``.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

IN_NAME = "serving_default_input_2:0"
# orden de salida de la cabeza convertida: onset, note, contour
OUT_NAMES = ["StatefulPartitionedCall:2", "StatefulPartitionedCall:1", "StatefulPartitionedCall:0"]
FEAT_NODE = 229  # salida del apilado armónico (B, 8, T, 264)


def original_onnx() -> Path:
    from basic_pitch import ICASSP_2022_MODEL_PATH

    return Path(ICASSP_2022_MODEL_PATH).parent / "nmp.onnx"


def split(workdir: Path) -> tuple[Path, Path, str]:
    import onnx

    workdir.mkdir(parents=True, exist_ok=True)
    src = original_onnx()
    m = onnx.load(src)
    feat = m.graph.node[FEAT_NODE].output[0]
    assert "harmonic-stacking" in m.graph.node[FEAT_NODE].input[0], "estructura de nmp.onnx inesperada"
    fe, hd = workdir / "frontend.onnx", workdir / "head.onnx"
    if not fe.exists():
        onnx.utils.extract_model(str(src), str(fe), [IN_NAME], [feat])
    if not hd.exists():
        onnx.utils.extract_model(str(src), str(hd), [feat], OUT_NAMES)
    return fe, hd, feat


def load_head(head_onnx: Path):
    import onnx2torch

    return onnx2torch.convert(str(head_onnx))


def export(head_module, workdir: Path, out_path: Path) -> Path:
    """Exporta la cabeza entrenada y la une al frontal: ONNX con la interfaz original."""
    import onnx
    import torch

    fe, _, feat = split(workdir)
    front = onnx.load(fe)
    opset = next(o.version for o in front.opset_import if o.domain in ("", "ai.onnx"))
    head_module = head_module.eval()
    tmp = workdir / "head_trained.onnx"
    dummy = torch.zeros(1, 8, 172, 264)
    torch.onnx.export(head_module, (dummy,), str(tmp), input_names=["feat_in"], output_names=OUT_NAMES,
                      dynamic_axes={"feat_in": {0: "b"}, **{o: {0: "b"} for o in OUT_NAMES}},
                      opset_version=opset, dynamo=False)
    head = onnx.load(tmp)
    head.ir_version = front.ir_version
    head = onnx.compose.add_prefix(head, "ft_", rename_inputs=False, rename_outputs=False)
    merged = onnx.compose.merge_models(front, head, io_map=[(feat, "feat_in")])
    onnx.checker.check_model(merged)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(merged, out_path)
    return out_path


class OnnxTranscriber:
    """Inferencia por ventanas idéntica a ``engine/instanttabs/transcribe.infer``."""

    def __init__(self, path: Path | None = None, threads: int = 4):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path or original_onnx()), so, providers=["CPUExecutionProvider"])

    def __call__(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        from basic_pitch.constants import AUDIO_N_SAMPLES, FFT_HOP
        from basic_pitch.inference import unwrap_output, window_audio_file

        n_ov = 30
        overlap_len = n_ov * FFT_HOP
        hop = AUDIO_N_SAMPLES - overlap_len
        padded = np.concatenate([np.zeros(overlap_len // 2, np.float32), audio.astype(np.float32)])
        wins = np.stack([w for w, _ in window_audio_file(padded, hop)])
        outs = {"note": [], "onset": [], "contour": []}
        for i in range(0, len(wins), 16):
            res = self.sess.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
                                {IN_NAME: wins[i:i + 16]})
            for k, v in zip(["note", "onset", "contour"], res):
                outs[k].append(v)
        return {k: unwrap_output(np.concatenate(v), len(audio), n_ov) for k, v in outs.items()}
