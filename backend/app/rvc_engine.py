import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
import psutil
import scipy.signal
import soxr

from app.model_registry import ModelRegistry, VoiceModelInfo, inspect_rvc_onnx
from app.rmvpe import RMVPEPredictor


@dataclass
class StreamMetrics:
    chunks_processed: int = 0
    silence_skipped: int = 0
    last_preprocess_ms: float = 0.0
    last_vec_ms: float = 0.0
    last_rmvpe_ms: float = 0.0
    last_synth_ms: float = 0.0
    last_postprocess_ms: float = 0.0
    last_total_ms: float = 0.0
    avg_total_ms: float = 0.0
    rtf: float = 0.0


@dataclass
class StreamSession:
    """Per-stream rolling context & overlap-add state for gapless voice conversion."""

    block_frames: int = 48        # 480ms per emitted chunk (at 10ms/frame)
    context_left_frames: int = 12 # 120ms left neural context
    lookahead_frames: int = 4     # 40ms right lookahead (20ms xfade tail + 20ms guard)
    crossfade_frames: int = 2     # 20ms Hann crossfade
    output_sr: int = 48000
    pitch_shift: float = 12.0     # +12 semitones default for male -> female
    protect: float = 0.33
    rms_mix_rate: float = 0.25
    noise_gate_rms: float = 0.0015
    enabled: bool = True

    input_buffer_16k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    prev_tail_tgt: Optional[np.ndarray] = None
    prev_model_sr: int = 0
    initialized_context: bool = False
    metrics: StreamMetrics = field(default_factory=StreamMetrics)

    def reset(self) -> None:
        self.input_buffer_16k = np.zeros(0, dtype=np.float32)
        self.prev_tail_tgt = None
        self.initialized_context = False


class RVCStreamingEngine:
    """Real-time RVC v2 ONNX Runtime voice conversion engine."""

    INPUT_SR = 16000
    FRAME_SAMPLES_16K = 160  # 10ms

    def __init__(self, models_dir: str, num_threads: int = 4) -> None:
        self.models_dir = Path(models_dir)
        self.num_threads = max(1, min(num_threads, os.cpu_count() or 4))

        self.providers = self._select_providers()
        self.sess_options = ort.SessionOptions()
        self.sess_options.intra_op_num_threads = self.num_threads
        self.sess_options.inter_op_num_threads = 1
        self.sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._lock = threading.Lock()
        self.registry = ModelRegistry(str(self.models_dir))

        vec_path = self.models_dir / "vec-768-layer-12.onnx"
        rmvpe_path = self.models_dir / "rmvpe.onnx"
        if not vec_path.is_file():
            raise FileNotFoundError(
                f"Missing ContentVec ONNX model at {vec_path}. Run backend/scripts/download_models.py."
            )
        if not rmvpe_path.is_file():
            raise FileNotFoundError(
                f"Missing RMVPE ONNX model at {rmvpe_path}. Run backend/scripts/download_models.py."
            )

        self.vec_session = ort.InferenceSession(
            str(vec_path), sess_options=self.sess_options, providers=self.providers
        )
        self.vec_input_name = self.vec_session.get_inputs()[0].name
        self.rmvpe = RMVPEPredictor(
            str(rmvpe_path), sess_options=self.sess_options, providers=self.providers
        )

        # High-pass filter coefficients (48 Hz rumble removal at 16kHz)
        self._hp_b, self._hp_a = scipy.signal.butter(N=5, Wn=48, btype="high", fs=self.INPUT_SR)

        self.active_model_info: Optional[VoiceModelInfo] = None
        self.rvc_session: Optional[ort.InferenceSession] = None
        self.rvc_sr: int = 40000
        self.samples_per_frame: int = 400
        self.ready: bool = False
        self.load_error: Optional[str] = None

        available = self.registry.list_all()
        if available:
            self.load_model(available[0].id)
        else:
            self.load_error = "No RVC female voice models found in models/ directory."

    @staticmethod
    def _select_providers() -> list:
        avail = ort.get_available_providers()
        preferred = []
        if "CUDAExecutionProvider" in avail:
            preferred.append("CUDAExecutionProvider")
        preferred.append("CPUExecutionProvider")
        return preferred

    def load_model(self, model_id: str) -> VoiceModelInfo:
        info = self.registry.get(model_id)
        if info is None:
            raise KeyError(f"Unknown voice model ID: {model_id}")

        version, tgt_sr, summary = inspect_rvc_onnx(info.path)
        if version != "v2":
            raise ValueError(f"Unsupported model version {version}; expected RVC v2.")

        new_session = ort.InferenceSession(
            info.path, sess_options=self.sess_options, providers=self.providers
        )
        samples_per_frame = summary["samples_per_frame"]

        # Warm up all 3 ONNX sessions at default 64-frame window so first live chunk has no JIT spike
        self._warmup(new_session, samples_per_frame)

        with self._lock:
            self.rvc_session = new_session
            self.active_model_info = info
            self.rvc_sr = tgt_sr
            self.samples_per_frame = samples_per_frame
            self.ready = True
            self.load_error = None

        return info

    def _warmup(self, rvc_sess: ort.InferenceSession, samples_per_frame: int) -> None:
        n_frames = 64
        dummy_wav = np.zeros((1, 1, n_frames * self.FRAME_SAMPLES_16K + 320), dtype=np.float32)
        self.vec_session.run(None, {self.vec_input_name: dummy_wav})
        self.rmvpe.infer_from_audio(np.zeros(n_frames * self.FRAME_SAMPLES_16K, dtype=np.float32))
        rvc_sess.run(
            None,
            {
                "phone": np.zeros((1, n_frames, 768), dtype=np.float32),
                "phone_lengths": np.array([n_frames], dtype=np.int64),
                "pitch": np.full((1, n_frames), 100, dtype=np.int64),
                "pitchf": np.full((1, n_frames), 220.0, dtype=np.float32),
                "ds": np.array([0], dtype=np.int64),
                "rnd": np.zeros((1, 192, n_frames), dtype=np.float32),
            },
        )

    def get_status(self) -> dict:
        return {
            "ready": self.ready,
            "error": self.load_error,
            "providers": self.providers,
            "active_provider": self.rvc_session.get_providers()[0] if self.rvc_session else "none",
            "num_threads": self.num_threads,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "memory_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1),
            "active_model": self.active_model_info.to_dict() if self.active_model_info else None,
            "models": [m.to_dict() for m in self.registry.list_all()],
            "auxiliary_models": {
                "contentvec": "vec-768-layer-12.onnx",
                "pitch_extractor": "rmvpe.onnx",
            },
        }

    @staticmethod
    def _quantize_f0(f0: np.ndarray) -> np.ndarray:
        f0_min, f0_max = 50.0, 1100.0
        f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)

        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        voiced = f0_mel > 0
        f0_mel[voiced] = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        f0_mel[f0_mel <= 1.0] = 1.0
        f0_mel[f0_mel > 255.0] = 255.0
        return np.rint(f0_mel).astype(np.int64)

    @staticmethod
    def _match_rms(ref_16k: np.ndarray, out_tgt: np.ndarray, rms_mix_rate: float) -> np.ndarray:
        if len(out_tgt) == 0:
            return out_tgt
        rms_in = float(np.sqrt(np.mean(np.square(ref_16k)) + 1e-8))
        rms_out = float(np.sqrt(np.mean(np.square(out_tgt)) + 1e-8))
        target_rms = (rms_in ** (1.0 - rms_mix_rate)) * (rms_out ** rms_mix_rate)
        gain = min(target_rms / rms_out, 3.0)
        scaled = out_tgt * gain
        peak = float(np.max(np.abs(scaled)))
        if peak > 0.96:
            scaled = scaled * (0.96 / peak)
        return scaled.astype(np.float32, copy=False)

    def process_stream_chunk(
        self, session: StreamSession, pcm_16k: np.ndarray
    ) -> Tuple[Optional[np.ndarray], dict]:
        """
        Append incoming 16kHz float32 audio and convert any ready blocks continuously.
        Returns (converted_pcm_at_output_sr_or_None, metrics_dict).
        """
        if pcm_16k.size == 0:
            return None, {}

        session.input_buffer_16k = np.concatenate(
            [session.input_buffer_16k, pcm_16k.astype(np.float32, copy=False)]
        )

        # Keep bounded input backlog (never grow unbounded if caller bursts)
        max_buf_samples = self.INPUT_SR * 2
        if len(session.input_buffer_16k) > max_buf_samples:
            session.input_buffer_16k = session.input_buffer_16k[-max_buf_samples:]

        block_samples = session.block_frames * self.FRAME_SAMPLES_16K
        left_samples = session.context_left_frames * self.FRAME_SAMPLES_16K
        look_samples = session.lookahead_frames * self.FRAME_SAMPLES_16K

        if not session.initialized_context:
            # Pre-seed left context with silence so conversion starts promptly on first speech
            session.input_buffer_16k = np.concatenate(
                [np.zeros(left_samples, dtype=np.float32), session.input_buffer_16k]
            )
            session.initialized_context = True

        needed_samples = left_samples + block_samples + look_samples
        if len(session.input_buffer_16k) < needed_samples:
            return None, {}

        outputs = []
        last_stats = {}

        while len(session.input_buffer_16k) >= needed_samples:
            window_16k = session.input_buffer_16k[:needed_samples]
            block_16k = window_16k[left_samples : left_samples + block_samples]

            # Advance buffer by exactly block_samples (preserving left context + lookahead overlap)
            session.input_buffer_16k = session.input_buffer_16k[block_samples:]

            converted_block, stats = self._convert_window(session, window_16k, block_16k)
            outputs.append(converted_block)
            last_stats = stats

        if not outputs:
            return None, {}

        merged = np.concatenate(outputs) if len(outputs) > 1 else outputs[0]
        if session.output_sr != self.rvc_sr:
            merged = soxr.resample(merged, self.rvc_sr, session.output_sr).astype(np.float32)

        return merged, last_stats

    def _convert_window(
        self, session: StreamSession, window_16k: np.ndarray, block_16k: np.ndarray
    ) -> Tuple[np.ndarray, dict]:
        t_start = time.perf_counter()
        spf = self.samples_per_frame
        block_tgt_len = session.block_frames * spf
        xfade_tgt_len = session.crossfade_frames * spf

        # Bypass mode (only for local studio A/B preview; WebRTC call enforces converted-only)
        if not session.enabled:
            out = soxr.resample(block_16k, self.INPUT_SR, self.rvc_sr).astype(np.float32)
            out = out[:block_tgt_len]
            if len(out) < block_tgt_len:
                out = np.pad(out, (0, block_tgt_len - len(out)))
            session.prev_tail_tgt = None
            return out, {"mode": "bypass", "total_ms": 0.0}

        # Silence fast-path to prevent background noise synthesis and save CPU
        block_rms = float(np.sqrt(np.mean(np.square(block_16k))))
        if block_rms < session.noise_gate_rms:
            out = np.zeros(block_tgt_len, dtype=np.float32)
            if session.prev_tail_tgt is not None and len(session.prev_tail_tgt) == xfade_tgt_len:
                fade_out = np.linspace(1.0, 0.0, xfade_tgt_len, dtype=np.float32)
                out[:xfade_tgt_len] = session.prev_tail_tgt * fade_out
            session.prev_tail_tgt = np.zeros(xfade_tgt_len, dtype=np.float32)
            session.metrics.silence_skipped += 1
            return out, {
                "silence_gated": True,
                "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "model_sr": self.rvc_sr,
            }

        # 1. Preprocess (peak limit + 48Hz highpass)
        t_pre0 = time.perf_counter()
        wav = window_16k.copy()
        peak_ratio = float(np.max(np.abs(wav))) / 0.95
        if peak_ratio > 1.0:
            wav /= peak_ratio
        wav = scipy.signal.filtfilt(self._hp_b, self._hp_a, wav).astype(np.float32)
        # Pad 320 samples on right so ContentVec CNN yields full frame count
        wav_vec = np.pad(wav, (0, 320), mode="edge")
        t_pre1 = time.perf_counter()

        total_frames = session.context_left_frames + session.block_frames + session.lookahead_frames

        with self._lock:
            if not self.ready or self.rvc_session is None:
                raise RuntimeError("RVC model is not loaded")

            # 2. ContentVec feature extraction
            t_vec0 = time.perf_counter()
            v_out = self.vec_session.run(
                None, {self.vec_input_name: wav_vec[None, None, :]}
            )[0]  # (1, T_vec, 768)
            feats = np.repeat(v_out, 2, axis=1).astype(np.float32, copy=False)
            t_vec1 = time.perf_counter()

            # 3. RMVPE pitch estimation
            t_rmv0 = time.perf_counter()
            f0 = self.rmvpe.infer_from_audio(wav, thred=0.03)
            t_rmv1 = time.perf_counter()

            # Align frame counts
            p_len = min(total_frames, feats.shape[1], len(f0))
            feats = feats[:, :p_len, :]
            f0 = f0[:p_len] * (2.0 ** (session.pitch_shift / 12.0))
            pitch = self._quantize_f0(f0)[None, :]
            pitchf = f0.astype(np.float32, copy=False)[None, :]

            # Unvoiced protection
            if session.protect < 0.5:
                pitchff = np.where(pitchf > 0, 1.0, session.protect).astype(np.float32)[..., None]
                feats = feats * pitchff + feats * (1.0 - pitchff)

            ds = np.array([0], dtype=np.int64)
            rnd = np.random.randn(1, 192, p_len).astype(np.float32)

            # 4. RVC v2 generator synthesis
            t_syn0 = time.perf_counter()
            audio_opt = self.rvc_session.run(
                None,
                {
                    "phone": feats,
                    "phone_lengths": np.array([p_len], dtype=np.int64),
                    "pitch": pitch,
                    "pitchf": pitchf,
                    "ds": ds,
                    "rnd": rnd,
                },
            )[0].squeeze()
            t_syn1 = time.perf_counter()
            model_sr = self.rvc_sr

        # 5. Post-process: slice interior block + RMS match + Hann crossfade
        t_post0 = time.perf_counter()
        start_idx = session.context_left_frames * spf
        end_idx = start_idx + block_tgt_len
        tail_end_idx = end_idx + xfade_tgt_len

        if len(audio_opt) < tail_end_idx:
            audio_opt = np.pad(audio_opt, (0, tail_end_idx - len(audio_opt)))

        raw_block = audio_opt[start_idx:end_idx].astype(np.float32, copy=True)
        next_tail = audio_opt[end_idx:tail_end_idx].astype(np.float32, copy=True)

        # Match RMS on block+tail consistently
        combined = np.concatenate([raw_block, next_tail])
        ref_slice = window_16k[
            session.context_left_frames * self.FRAME_SAMPLES_16K : (
                session.context_left_frames + session.block_frames + session.crossfade_frames
            )
            * self.FRAME_SAMPLES_16K
        ]
        combined = self._match_rms(ref_slice, combined, session.rms_mix_rate)
        raw_block = combined[:block_tgt_len]
        next_tail = combined[block_tgt_len:]

        if (
            session.prev_tail_tgt is not None
            and session.prev_model_sr == model_sr
            and len(session.prev_tail_tgt) == xfade_tgt_len
            and xfade_tgt_len > 0
        ):
            t = np.linspace(0.0, np.pi * 0.5, xfade_tgt_len, dtype=np.float32)
            fade_in = np.sin(t) ** 2
            fade_out = np.cos(t) ** 2
            raw_block[:xfade_tgt_len] = (
                session.prev_tail_tgt * fade_out + raw_block[:xfade_tgt_len] * fade_in
            )

        session.prev_tail_tgt = next_tail
        session.prev_model_sr = model_sr
        t_post1 = time.perf_counter()

        preprocess_ms = (t_pre1 - t_pre0) * 1000.0
        vec_ms = (t_vec1 - t_vec0) * 1000.0
        rmvpe_ms = (t_rmv1 - t_rmv0) * 1000.0
        synth_ms = (t_syn1 - t_syn0) * 1000.0
        post_ms = (t_post1 - t_post0) * 1000.0
        total_ms = (t_post1 - t_start) * 1000.0

        m = session.metrics
        m.chunks_processed += 1
        m.last_preprocess_ms = round(preprocess_ms, 2)
        m.last_vec_ms = round(vec_ms, 2)
        m.last_rmvpe_ms = round(rmvpe_ms, 2)
        m.last_synth_ms = round(synth_ms, 2)
        m.last_postprocess_ms = round(post_ms, 2)
        m.last_total_ms = round(total_ms, 2)
        m.avg_total_ms = round(
            ((m.avg_total_ms * (m.chunks_processed - 1)) + total_ms) / m.chunks_processed, 2
        )
        block_dur_ms = session.block_frames * 10.0
        m.rtf = round(total_ms / block_dur_ms, 3)

        return raw_block, {
            "silence_gated": False,
            "preprocess_ms": m.last_preprocess_ms,
            "vec_ms": m.last_vec_ms,
            "rmvpe_ms": m.last_rmvpe_ms,
            "synth_ms": m.last_synth_ms,
            "postprocess_ms": m.last_postprocess_ms,
            "total_ms": m.last_total_ms,
            "avg_total_ms": m.avg_total_ms,
            "rtf": m.rtf,
            "block_ms": block_dur_ms,
            "model_sr": model_sr,
            "output_sr": session.output_sr,
        }

    def convert_offline_audio(
        self,
        audio_16k: np.ndarray,
        pitch_shift: float = 12.0,
        protect: float = 0.33,
        rms_mix_rate: float = 0.25,
        output_sr: int = 48000,
    ) -> Tuple[np.ndarray, dict]:
        """Convert a complete 16kHz mono float32 clip using the streaming block pipeline."""
        sess = StreamSession(
            pitch_shift=pitch_shift,
            protect=protect,
            rms_mix_rate=rms_mix_rate,
            output_sr=output_sr,
            noise_gate_rms=0.0,
        )
        pad_tail = np.zeros(
            (sess.block_frames + sess.lookahead_frames) * self.FRAME_SAMPLES_16K, dtype=np.float32
        )
        padded = np.concatenate([audio_16k.astype(np.float32, copy=False), pad_tail])
        out, stats = self.process_stream_chunk(sess, padded)
        if out is None:
            return np.zeros(0, dtype=np.float32), stats
        expected_len = int(len(audio_16k) * output_sr / self.INPUT_SR)
        return out[:expected_len], stats
