import json
import os
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import onnxruntime as ort


@dataclass
class VoiceModelInfo:
    id: str
    name: str
    filename: str
    path: str
    version: str  # "v2" (768-dim) or "v1" (256-dim)
    sample_rate: int
    license: str
    source: str
    is_custom: bool = False
    description: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_MODELS = [
    {
        "id": "female_1",
        "name": "Female Voice 1 (Clara)",
        "filename": "woman_1.onnx",
        "license": "MIT",
        "source": "ozada/onnx_rvc",
        "description": "Warm, natural conversational female voice (RVC v2, 40kHz).",
    },
    {
        "id": "female_2",
        "name": "Female Voice 2 (Aria)",
        "filename": "woman_2.onnx",
        "license": "MIT",
        "source": "ozada/onnx_rvc",
        "description": "Clear, bright female vocal timbre (RVC v2, 40kHz).",
    },
    {
        "id": "female_3",
        "name": "Female Voice 3 (Elena)",
        "filename": "woman_3.onnx",
        "license": "MIT",
        "source": "ozada/onnx_rvc",
        "description": "Expressive high-definition female voice (RVC v2, 48kHz).",
    },
]


def inspect_rvc_onnx(model_path: str) -> Tuple[str, int, dict]:
    """
    Validate an RVC ONNX checkpoint and inspect architecture, tensor shapes, and sample rate.
    Returns: (version, detected_sample_rate, metadata_summary)
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inputs = {i.name: i for i in sess.get_inputs()}
    outputs = sess.get_outputs()

    required_inputs = {"phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"}
    missing = required_inputs - set(inputs.keys())
    if missing:
        raise ValueError(
            f"Incompatible RVC ONNX model. Missing required inputs: {sorted(missing)}. "
            f"Found inputs: {list(inputs.keys())}"
        )

    if len(outputs) == 0:
        raise ValueError("ONNX model has no outputs.")

    phone_shape = inputs["phone"].shape
    if len(phone_shape) != 3 or phone_shape[2] not in (256, 768):
        raise ValueError(
            f"Unexpected 'phone' tensor shape {phone_shape}. Expected [1, T, 768] (RVC v2) or [1, T, 256] (RVC v1)."
        )

    feat_dim = int(phone_shape[2])
    version = "v2" if feat_dim == 768 else "v1"

    # Auto-detect sample rate from metadata or a small probe forward pass
    tgt_sr = 0
    meta = sess.get_modelmeta().custom_metadata_map
    if "config" in meta:
        try:
            cfg = json.loads(meta["config"])
            if isinstance(cfg, (list, tuple)) and len(cfg) > 0 and int(cfg[-1]) in (32000, 40000, 48000):
                tgt_sr = int(cfg[-1])
        except Exception:
            pass

    probe_len = 8
    probe_inputs = {
        "phone": np.zeros((1, probe_len, feat_dim), dtype=np.float32),
        "phone_lengths": np.array([probe_len], dtype=np.int64),
        "pitch": np.full((1, probe_len), 100, dtype=np.int64),
        "pitchf": np.full((1, probe_len), 220.0, dtype=np.float32),
        "ds": np.array([0], dtype=np.int64),
        "rnd": np.zeros((1, 192, probe_len), dtype=np.float32),
    }
    probe_out = sess.run(None, probe_inputs)[0]
    if probe_out.ndim < 2 or probe_out.shape[-1] < probe_len * 100:
        raise ValueError(f"Unexpected output audio shape from model: {probe_out.shape}")

    samples_per_frame = probe_out.shape[-1] // probe_len
    inferred_sr = samples_per_frame * 100
    if tgt_sr == 0:
        tgt_sr = inferred_sr

    summary = {
        "inputs": {k: {"shape": v.shape, "type": v.type} for k, v in inputs.items()},
        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in outputs],
        "feature_dim": feat_dim,
        "samples_per_frame": samples_per_frame,
        "sample_rate": tgt_sr,
    }
    return version, tgt_sr, summary


class ModelRegistry:
    """Manages built-in and user-imported RVC ONNX voice models."""

    def __init__(self, models_dir: str) -> None:
        self.models_dir = Path(models_dir)
        self.custom_dir = self.models_dir / "custom"
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.models_dir / "registry.json"
        self.models: Dict[str, VoiceModelInfo] = {}
        self.scan_models()

    def scan_models(self) -> List[VoiceModelInfo]:
        self.models.clear()
        for entry in DEFAULT_MODELS:
            path = self.models_dir / entry["filename"]
            if path.is_file():
                try:
                    version, sr, _ = inspect_rvc_onnx(str(path))
                    self.models[entry["id"]] = VoiceModelInfo(
                        id=entry["id"],
                        name=entry["name"],
                        filename=entry["filename"],
                        path=str(path.resolve()),
                        version=version,
                        sample_rate=sr,
                        license=entry["license"],
                        source=entry["source"],
                        is_custom=False,
                        description=entry["description"],
                    )
                except Exception as exc:
                    print(f"[ModelRegistry] Skipping invalid model {path}: {exc}")

        if self.registry_file.is_file():
            try:
                custom_entries = json.loads(self.registry_file.read_text(encoding="utf-8"))
                for item in custom_entries:
                    p = Path(item["path"])
                    if p.is_file():
                        self.models[item["id"]] = VoiceModelInfo(**item)
            except Exception as exc:
                print(f"[ModelRegistry] Failed reading custom registry: {exc}")

        # Also pick up any custom .onnx placed directly in models/custom/
        for onnx_file in sorted(self.custom_dir.glob("*.onnx")):
            model_id = f"custom_{onnx_file.stem}"
            if model_id not in self.models:
                try:
                    version, sr, _ = inspect_rvc_onnx(str(onnx_file))
                    self.models[model_id] = VoiceModelInfo(
                        id=model_id,
                        name=f"Custom: {onnx_file.stem}",
                        filename=onnx_file.name,
                        path=str(onnx_file.resolve()),
                        version=version,
                        sample_rate=sr,
                        license="User Imported",
                        source="local-upload",
                        is_custom=True,
                        description=f"User-imported RVC {version} ONNX model ({sr}Hz).",
                    )
                except Exception as exc:
                    print(f"[ModelRegistry] Invalid custom model {onnx_file.name}: {exc}")

        self._save_custom_registry()
        return list(self.models.values())

    def _save_custom_registry(self) -> None:
        custom = [m.to_dict() for m in self.models.values() if m.is_custom]
        self.registry_file.write_text(json.dumps(custom, indent=2), encoding="utf-8")

    def register_custom_onnx(self, temp_path: str, display_name: str, original_filename: str) -> Tuple[VoiceModelInfo, dict]:
        version, sr, summary = inspect_rvc_onnx(temp_path)
        if version != "v2":
            raise ValueError(
                f"Imported model is RVC {version} ({summary['feature_dim']}-dim). "
                "This runtime expects RVC v2 (768-dim) ONNX models."
            )

        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(original_filename).stem).strip("_")
        if not safe_stem:
            safe_stem = "custom_voice"
        dest_path = self.custom_dir / f"{safe_stem}.onnx"
        counter = 1
        while dest_path.exists():
            dest_path = self.custom_dir / f"{safe_stem}_{counter}.onnx"
            counter += 1

        shutil.move(temp_path, str(dest_path))
        model_id = f"custom_{dest_path.stem}"
        info = VoiceModelInfo(
            id=model_id,
            name=display_name.strip() or f"Custom: {dest_path.stem}",
            filename=dest_path.name,
            path=str(dest_path.resolve()),
            version=version,
            sample_rate=sr,
            license="User Imported",
            source="local-upload",
            is_custom=True,
            description=f"User-imported RVC {version} ONNX model ({sr}Hz).",
        )
        self.models[model_id] = info
        self._save_custom_registry()
        return info, summary

    def get(self, model_id: str) -> Optional[VoiceModelInfo]:
        return self.models.get(model_id)

    def list_all(self) -> List[VoiceModelInfo]:
        return list(self.models.values())
