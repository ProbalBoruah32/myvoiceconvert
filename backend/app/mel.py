from typing import Optional
import numpy as np
import scipy.signal
import librosa


class MelSpectrogram:
    """Fast log-Mel spectrogram extractor for RMVPE pitch estimation."""

    def __init__(
        self,
        n_mel_channels: int = 128,
        sampling_rate: int = 16000,
        win_length: int = 1024,
        hop_length: int = 160,
        n_fft: Optional[int] = None,
        mel_fmin: float = 30.0,
        mel_fmax: Optional[float] = 8000.0,
        clamp: float = 1e-5,
    ) -> None:
        self.n_fft = win_length if n_fft is None else n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sampling_rate = sampling_rate
        self.n_mel_channels = n_mel_channels
        self.clamp = clamp

        self.mel_basis = librosa.filters.mel(
            sr=sampling_rate,
            n_fft=self.n_fft,
            n_mels=n_mel_channels,
            fmin=mel_fmin,
            fmax=mel_fmax,
            htk=True,
        ).astype(np.float32)

        self.hann_window = scipy.signal.windows.hann(win_length, sym=False).astype(np.float32)

    def forward(self, audio: np.ndarray, center: bool = True) -> np.ndarray:
        """Compute (n_mel_channels, time) log-Mel spectrogram from 1D float32 audio."""
        stft_result = librosa.stft(
            audio.astype(np.float32, copy=False),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window,
            center=center,
        )
        magnitude = np.abs(stft_result)
        mel_output = np.dot(self.mel_basis, magnitude)
        return np.log(np.maximum(mel_output, self.clamp)).astype(np.float32, copy=False)
