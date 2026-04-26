"""PyTorch ports of DDSP core primitives (Engel et al., ICLR 2020).

These ops are differentiable DSP primitives — no learned parameters here.
The neural network lives in synths/*.py and produces the control signals
(amplitudes, filter coefficients) that are passed to these ops.
"""
import math

import torch
import torch.nn.functional as F


def harmonic_synthesis(
    f0: torch.Tensor,            # [B, T_frames] fundamental Hz per frame
    amplitudes: torch.Tensor,    # [B, T_frames, K] raw harmonic amplitudes (pre-sigmoid)
    n_samples: int,              # output waveform length
    sr: int,                     # sample rate
) -> torch.Tensor:               # [B, n_samples] synthesized audio
    """Harmonic oscillator bank — DDSP paper Eqs. 1-3.

    x(n) = sum_k A_k(n) * sin(phi_k(n))
    phi_k(n) = cumsum(2*pi * k * f_0(n) / sr)
    A_k(n) = sigmoid(raw_amplitudes) * nyquist_mask
    """
    B, T_frames, K = amplitudes.shape
    assert f0.shape == (B, T_frames), f"f0 shape {f0.shape} != ({B}, {T_frames})"

    # Upsample frame-rate signals to sample rate via linear interpolation
    f0_samples = _linear_upsample(f0, n_samples)                              # [B, n_samples]
    amp_samples = _linear_upsample(amplitudes.transpose(1, 2), n_samples)     # [B, K, n_samples]

    # Harmonic frequencies: k * f0 for k = 1..K
    k = torch.arange(1, K + 1, device=f0.device, dtype=f0.dtype)              # [K]
    harmonic_freqs = f0_samples.unsqueeze(1) * k.view(1, K, 1)                # [B, K, n_samples]

    # Nyquist mask: silence harmonics above sr/2
    nyquist = sr / 2
    mask = (harmonic_freqs < nyquist).to(harmonic_freqs.dtype)                # [B, K, n_samples]

    # Normalize raw amplitudes via sigmoid + mask
    amp_norm = torch.sigmoid(amp_samples) * mask                              # [B, K, n_samples]

    # Instantaneous phase per harmonic via cumsum of (2*pi*f/sr)
    phase_increment = 2.0 * math.pi * harmonic_freqs / sr                     # [B, K, n_samples]
    phases = torch.cumsum(phase_increment, dim=-1)                            # [B, K, n_samples]

    # Sum of sinusoids weighted by amplitudes
    audio = (amp_norm * torch.sin(phases)).sum(dim=1)                         # [B, n_samples]
    return audio


def _linear_upsample(x: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Linear interpolation from frame rate to sample rate.

    x: [B, T_frames] or [B, C, T_frames]
    Returns: [B, n_samples] or [B, C, n_samples]
    """
    if x.dim() == 2:
        x = x.unsqueeze(1)  # [B, 1, T]
        out = F.interpolate(x, size=n_samples, mode="linear", align_corners=True)
        return out.squeeze(1)
    if x.dim() == 3:
        return F.interpolate(x, size=n_samples, mode="linear", align_corners=True)
    raise ValueError(f"unsupported shape {x.shape}")


def frequency_sampling_fir(
    coeffs: torch.Tensor,   # [B, T_frames, F_filter] magnitude spectrum per frame
) -> torch.Tensor:          # [B, T_frames, ir_length] time-domain impulse response
    """Design FIR filters per frame via frequency-sampling method.

    Paper Section 3.4. Interpret coeffs as desired frequency-domain transfer
    function magnitudes; IFFT to get impulse response; circular-shift to
    center the impulse; apply Hann window to taper filter edges.
    """
    # irfft interprets input as one half of a real symmetric spectrum.
    ir = torch.fft.irfft(coeffs, dim=-1)            # [B, T_frames, ir_length]
    ir_length = ir.shape[-1]

    # Circular shift so impulse is centered (linear-phase + causal)
    ir = torch.roll(ir, shifts=ir_length // 2, dims=-1)

    # Apply Hann window to smooth filter edges
    window = torch.hann_window(ir_length, device=ir.device, dtype=ir.dtype)
    ir = ir * window.view(1, 1, -1)
    return ir


def filtered_noise_synthesis(
    filter_coeffs: torch.Tensor,   # [B, T_frames, F_filter]
    n_samples: int,
    sr: int,
) -> torch.Tensor:                  # [B, n_samples]
    """Filtered-noise generator — DDSP paper Section 3.5.

    Produces frame-rate time-varying filtered noise by:
      1. Generate one noise frame per conditioning frame
      2. Filter each noise frame with a per-frame FIR (from freq-sampling)
      3. Overlap-add with 50% overlap + Hann window
    """
    B, T_frames, _ = filter_coeffs.shape
    samples_per_frame = max(1, n_samples // T_frames)
    # Round up to even for overlap-add
    frame_size = samples_per_frame * 2

    # Generate noise per frame, centered at zero mean
    noise = torch.rand(
        B, T_frames, frame_size,
        device=filter_coeffs.device, dtype=filter_coeffs.dtype,
    ) * 2.0 - 1.0

    # Build impulse responses per frame
    ir = frequency_sampling_fir(filter_coeffs)  # [B, T_frames, ir_length]

    # Zero-pad or truncate IR to frame_size
    ir_length = ir.shape[-1]
    if ir_length < frame_size:
        pad = frame_size - ir_length
        ir = F.pad(ir, (0, pad))
    else:
        ir = ir[..., :frame_size]

    # Convolve noise with IR via FFT (per-frame)
    noise_fft = torch.fft.rfft(noise, dim=-1)
    ir_fft = torch.fft.rfft(ir, dim=-1)
    filtered_fft = noise_fft * ir_fft
    filtered = torch.fft.irfft(filtered_fft, n=frame_size, dim=-1)  # [B, T_frames, frame_size]

    # Overlap-add with Hann window (50% overlap)
    window = torch.hann_window(
        frame_size, device=filter_coeffs.device, dtype=filter_coeffs.dtype,
    )
    filtered = filtered * window.view(1, 1, -1)

    hop = frame_size // 2
    # Vectorized overlap-add via F.fold.
    # Sliding windows start at t*hop for t in [0, T_frames), so the signal
    # covers samples [0, (T_frames-1)*hop + frame_size).
    total = hop * (T_frames - 1) + frame_size

    # filtered: [B, T_frames, frame_size] → [B, frame_size, T_frames]
    # F.fold treats the second dim as the flattened kernel (1 channel × 1 × frame_size),
    # so we get [B, 1, 1, total] back which we squeeze to [B, total].
    filtered_for_fold = filtered.permute(0, 2, 1).contiguous()  # [B, frame_size, T_frames]
    output = F.fold(
        filtered_for_fold,
        output_size=(1, total),
        kernel_size=(1, frame_size),
        stride=(1, hop),
    ).squeeze(2).squeeze(1)  # [B, total]

    # Trim or pad to exactly n_samples
    if output.shape[-1] >= n_samples:
        return output[:, :n_samples]
    return F.pad(output, (0, n_samples - output.shape[-1]))


def multi_scale_stft_loss(
    real: torch.Tensor,     # [B, n_samples] or [n_samples]
    synth: torch.Tensor,    # same shape as real
    scales=(2048, 1024, 512, 256, 128, 64),
    alpha: float = 1.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Multi-scale spectral loss — DDSP paper Eq. 4.

    L_i = ||S_i - S_hat_i||_1 + alpha * ||log(S_i + eps) - log(S_hat_i + eps)||_1

    Summed over the given scales. Both L1 on magnitude and L1 on log-magnitude.
    Hann window, hop = scale//4, center=True. Both tensors must be
    sample-aligned at the same sample rate.
    """
    if real.dim() == 1:
        real = real.unsqueeze(0)
        synth = synth.unsqueeze(0)

    total = torch.tensor(0.0, device=real.device, dtype=real.dtype)
    for scale in scales:
        # Skip scales larger than the input to avoid torch.stft errors on short clips
        if scale > real.shape[-1]:
            continue
        hop = scale // 4
        window = torch.hann_window(scale, device=real.device, dtype=real.dtype)
        real_stft = torch.stft(
            real, n_fft=scale, hop_length=hop, win_length=scale,
            window=window, center=True, return_complex=True,
        )
        synth_stft = torch.stft(
            synth, n_fft=scale, hop_length=hop, win_length=scale,
            window=window, center=True, return_complex=True,
        )
        real_mag = real_stft.abs()
        synth_mag = synth_stft.abs()

        l1_mag = (real_mag - synth_mag).abs().mean()
        l1_logmag = (
            torch.log(real_mag + eps) - torch.log(synth_mag + eps)
        ).abs().mean()
        total = total + l1_mag + alpha * l1_logmag

    return total
