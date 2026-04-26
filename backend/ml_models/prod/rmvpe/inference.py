import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample
from .constants import SAMPLE_RATE, N_MELS, WINDOW_LENGTH, MEL_FMIN, MEL_FMAX
from .model import E2E, E2E0
from .spec import MelSpectrogram
from .utils import to_local_average_f0, to_viterbi_f0


class RMVPE:
    """RMVPE pitch estimator (Wei et al., 2023).

    Loads pretrained weights and provides f0 estimation from audio.
    Output: f0 in Hz at 100fps (hop=160 at 16kHz), 0 = unvoiced.
    """

    def __init__(self, model_path, hop_length=160, device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.resample_kernel = {}
        self.hop_length = hop_length

        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
        state = ckpt.get('model', ckpt)

        # Try E2E first (with TimbreFilter), fall back to E2E0
        try:
            model = E2E(4, 1, (2, 2))
            model.load_state_dict(state)
        except RuntimeError:
            model = E2E0(4, 1, (2, 2))
            model.load_state_dict(state)
        model.eval()
        self.model = model.to(device)

        self.mel_extractor = MelSpectrogram(
            N_MELS, SAMPLE_RATE, WINDOW_LENGTH, hop_length,
            None, MEL_FMIN, MEL_FMAX,
        ).to(device)

    def mel2hidden(self, mel):
        with torch.no_grad():
            n_frames = mel.shape[-1]
            mel = F.pad(mel, (0, 32 * ((n_frames - 1) // 32 + 1) - n_frames), mode='reflect')
            hidden = self.model(mel)
            return hidden[:, :n_frames]

    def mel2hidden_states(self, mel):
        """Return (bigru_hidden, pitch_logits) — exposes BiGRU features for onset head."""
        with torch.no_grad():
            n_frames = mel.shape[-1]
            mel = F.pad(mel, (0, 32 * ((n_frames - 1) // 32 + 1) - n_frames), mode='reflect')
            bigru_h, pitch_logits = self.model(mel, return_hidden=True)
            return bigru_h[:, :n_frames], pitch_logits[:, :n_frames]

    def infer_from_audio_with_hidden(self, audio, sample_rate=16000, thred=0.03, use_viterbi=False):
        """Like infer_from_audio but also returns BiGRU hidden states for onset head."""
        device = self.device
        audio = torch.from_numpy(audio).float().unsqueeze(0).to(device)
        if sample_rate != 16000:
            key_str = str(sample_rate)
            if key_str not in self.resample_kernel:
                self.resample_kernel[key_str] = Resample(sample_rate, 16000, lowpass_filter_width=128)
            self.resample_kernel[key_str] = self.resample_kernel[key_str].to(device)
            audio = self.resample_kernel[key_str](audio)
        T = audio.shape[1]
        n_frames = T // self.hop_length + 1
        T_pad = 32 * self.hop_length * ((T // (32 * self.hop_length)) + 1) - T
        audio = F.pad(audio, (0, T_pad))
        mel = self.mel_extractor(audio, center=True)
        bigru_h, pitch_logits = self.mel2hidden_states(mel)
        f0 = self.decode(pitch_logits[:, :n_frames], thred=thred, use_viterbi=use_viterbi)
        return f0, bigru_h[0, :n_frames].cpu()  # (n_frames,) f0, (n_frames, 512) hidden

    def decode(self, hidden, thred=0.03, use_viterbi=False):
        if use_viterbi:
            return to_viterbi_f0(hidden, thred=thred)
        return to_local_average_f0(hidden, thred=thred)

    def infer_from_audio(self, audio, sample_rate=16000, thred=0.03, use_viterbi=False):
        """Estimate f0 from audio numpy array.

        Args:
            audio: numpy array (samples,) at any sample rate.
            sample_rate: sample rate of input audio.
            thred: voicing confidence threshold (0.03 default).

        Returns:
            f0: numpy array (n_frames,) in Hz, 0 = unvoiced. At ~100fps.
        """
        device = self.device
        audio = torch.from_numpy(audio).float().unsqueeze(0).to(device)

        if sample_rate != 16000:
            key_str = str(sample_rate)
            if key_str not in self.resample_kernel:
                self.resample_kernel[key_str] = Resample(sample_rate, 16000,
                                                          lowpass_filter_width=128)
            self.resample_kernel[key_str] = self.resample_kernel[key_str].to(device)
            audio = self.resample_kernel[key_str](audio)

        T = audio.shape[1]
        n_frames = T // self.hop_length + 1
        T_pad = 32 * self.hop_length * ((T // (32 * self.hop_length)) + 1) - T
        audio = F.pad(audio, (0, T_pad))

        mel = self.mel_extractor(audio, center=True)
        with torch.no_grad():
            hidden = self.model(mel)
        f0 = self.decode(hidden[:, :n_frames], thred=thred, use_viterbi=use_viterbi)
        return f0
