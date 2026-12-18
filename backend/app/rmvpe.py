from typing import List, Optional
import numpy as np
import onnxruntime as ort

from app.mel import MelSpectrogram


class RMVPEPredictor:
    """Persistent ONNX Runtime RMVPE fundamental frequency (F0) estimator."""

    def __init__(
        self,
        model_path: str,
        sess_options: Optional[ort.SessionOptions] = None,
        providers: Optional[List[str]] = None,
    ) -> None:
        self.mel_extractor = MelSpectrogram(
            n_mel_channels=128,
            sampling_rate=16000,
            win_length=1024,
            hop_length=160,
            n_fft=1024,
            mel_fmin=30.0,
            mel_fmax=8000.0,
        )
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        cents_mapping = 20.0 * np.arange(360, dtype=np.float32) + 1997.3794084376191
        self.cents_mapping = np.pad(cents_mapping, (4, 4))  # (368,)
        self._offsets = np.arange(-4, 5, dtype=np.int64)[None, :]  # (1, 9)

    def infer_from_audio(self, audio: np.ndarray, thred: float = 0.03) -> np.ndarray:
        """Estimate F0 in Hz (1D float32 array) from 16kHz mono float32 audio."""
        mel = self.mel_extractor.forward(audio, center=True)
        n_frames = mel.shape[-1]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            mel = np.pad(mel, ((0, 0), (0, n_pad)), mode="constant")

        mel_input = np.expand_dims(mel, axis=0).astype(np.float32, copy=False)
        hidden = self.session.run([self.output_name], {self.input_name: mel_input})[0]
        salience = hidden[0, :n_frames, :]  # (n_frames, 360)

        cents = self._to_local_average_cents(salience, thred=thred)
        f0 = 10.0 * np.power(2.0, cents / 1200.0)
        f0[f0 <= 10.01] = 0.0
        return f0.astype(np.float32)

    def _to_local_average_cents(self, salience: np.ndarray, thred: float = 0.03) -> np.ndarray:
        """Vectorized local weighted average decoding around peak salience bin."""
        center = np.argmax(salience, axis=1) + 4
        sal_pad = np.pad(salience, ((0, 0), (4, 4)))
        idx = center[:, None] + self._offsets  # (frames, 9)

        todo_salience = np.take_along_axis(sal_pad, idx, axis=1)
        todo_cents = self.cents_mapping[idx]

        product_sum = np.sum(todo_salience * todo_cents, axis=1)
        weight_sum = np.maximum(np.sum(todo_salience, axis=1), 1e-9)

        averaged = product_sum / weight_sum
        max_val = np.max(salience, axis=1)
        averaged[max_val <= thred] = 0.0
        return averaged
