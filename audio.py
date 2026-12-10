from math import gcd
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.signal import fftconvolve, resample_poly
from scipy.ndimage import uniform_filter
import soundfile as sf
import torch
import torch.nn.functional as F


SAMPLE_RATE = 44100
FFT_SIZE = 2048
HOP_SIZE = 512


def read_audio(path):
    """Đọc âm thanh thành mảng (số mẫu, số kênh) ở 44,1 kHz."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file âm thanh: {path}")
    if path.suffix.lower() not in {".wav", ".flac", ".mp3"}:
        raise ValueError(f"Chỉ hỗ trợ WAV, FLAC hoặc MP3: {path}")

    try:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except (RuntimeError, ValueError) as error:
        if path.suffix.lower() != ".mp3" or not shutil.which("ffmpeg"):
            raise ValueError(
                f"Không đọc được file: {path}. Với MP3, hãy kiểm tra bộ giải mã hoặc cài FFmpeg."
            ) from error
        with tempfile.TemporaryDirectory() as folder:
            decoded = Path(folder) / "decoded.wav"
            result = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path), "-c:a", "pcm_f32le", str(decoded)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise ValueError(f"FFmpeg không giải mã được file: {path}") from error
            samples, sample_rate = sf.read(decoded, dtype="float32", always_2d=True)

    if samples.shape[0] == 0 or samples.shape[1] not in (1, 2):
        raise ValueError(f"File rỗng hoặc không phải mono/stereo: {path}")
    if not np.isfinite(samples).all():
        raise ValueError(f"File chứa giá trị âm thanh không hợp lệ: {path}")
    if sample_rate != SAMPLE_RATE:
        divisor = gcd(sample_rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, sample_rate // divisor, axis=0)
    return samples.astype(np.float32, copy=False), SAMPLE_RATE


def write_audio(path, samples):
    """Ghi mảng mono/stereo ở 44,1 kHz thành file WAV dạng số thực."""
    path = Path(path)
    samples = np.asarray(samples, dtype=np.float32)
    if path.suffix.lower() != ".wav":
        raise ValueError("File đầu ra phải có đuôi .wav")
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] not in (1, 2):
        raise ValueError("Âm thanh phải có dạng (số mẫu, 1 hoặc 2 kênh) và không rỗng")
    if not np.isfinite(samples).all():
        raise ValueError("Âm thanh chứa giá trị không hợp lệ")
    sf.write(path, samples, SAMPLE_RATE, format="WAV", subtype="FLOAT")


def prepare_music(vocals, drums, bass, other, rir=None):
    """Tạo mix và hai tham chiếu; các đầu vào ở 44,1 kHz, dạng (mẫu, kênh)."""
    stems = [np.asarray(stem, dtype=np.float32) for stem in (vocals, drums, bass, other)]
    for stem in stems:
        if stem.ndim != 2 or stem.shape[0] == 0 or stem.shape[1] not in (1, 2):
            raise ValueError("Stem phải có dạng (số mẫu, 1 hoặc 2 kênh) và không rỗng")
        if not np.isfinite(stem).all():
            raise ValueError("Stem chứa giá trị không hợp lệ")

    channels = max(stem.shape[1] for stem in stems)
    length = max(len(stem) for stem in stems)
    aligned = []
    for stem in stems:
        if stem.shape[1] != channels:
            stem = np.repeat(stem, channels, axis=1)
        aligned.append(np.pad(stem, ((0, length - len(stem)), (0, 0))))

    if rir is not None:
        rir = np.asarray(rir, dtype=np.float32)
        if rir.ndim != 2 or rir.shape[0] == 0 or rir.shape[1] not in (1, channels):
            raise ValueError("RIR phải có dạng (số mẫu, 1 kênh hoặc cùng số kênh với nhạc)")
        if not np.isfinite(rir).all() or not np.any(rir):
            raise ValueError("RIR phải hữu hạn và có tín hiệu khác 0")
        if rir.shape[1] == 1 and channels == 2:
            rir = np.repeat(rir, channels, axis=1)
        aligned = [
            np.stack([fftconvolve(stem[:, ch], rir[:, ch], mode="full") for ch in range(channels)], axis=1)
            for stem in aligned
        ]

    vocal_ref = aligned[0]
    instrumental_ref = aligned[1] + aligned[2] + aligned[3]
    mixture = vocal_ref + instrumental_ref
    peak = max(np.max(np.abs(signal)) for signal in (mixture, vocal_ref, instrumental_ref))
    gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0
    return mixture * gain, vocal_ref * gain, instrumental_ref * gain, float(gain)


def mix_crowd(vocals, instrumental, crowd=None, snr_db=None, *, seed=0,
              split, crowd_source=None, music_start_sample=0):
    """Trộn crowd với hai tham chiếu 44,1 kHz và trả thông tin tái lập."""
    vocals = np.asarray(vocals, dtype=np.float32)
    instrumental = np.asarray(instrumental, dtype=np.float32)
    if (vocals.ndim != 2 or vocals.shape[0] == 0 or vocals.shape[1] not in (1, 2)
            or instrumental.shape != vocals.shape):
        raise ValueError("Hai tham chiếu phải cùng kích thước (số mẫu, 1 hoặc 2 kênh)")
    if not np.isfinite(vocals).all() or not np.isfinite(instrumental).all():
        raise ValueError("Tham chiếu chứa giá trị không hợp lệ")
    if split not in ("train", "validation", "test"):
        raise ValueError("split phải là train, validation hoặc test")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed phải là số nguyên không âm")
    if not isinstance(music_start_sample, int) or music_start_sample < 0:
        raise ValueError("Vị trí bắt đầu nhạc phải là số nguyên không âm")

    music = vocals + instrumental
    crowd_start = None
    crowd_gain = None
    if snr_db is None:
        if crowd is not None:
            raise ValueError("Không cung cấp crowd khi chọn điều kiện không có crowd")
        mixture = music.copy()
    else:
        if snr_db not in (-5, 0, 5) or crowd is None or not crowd_source:
            raise ValueError("Cần crowd, nguồn crowd và SNR -5, 0 hoặc 5 dB")
        crowd = np.asarray(crowd, dtype=np.float32)
        if crowd.ndim != 2 or crowd.shape[0] < len(music) or crowd.shape[1] not in (1, 2):
            raise ValueError("Crowd phải là mono/stereo và dài ít nhất bằng đoạn nhạc")
        if not np.isfinite(crowd).all():
            raise ValueError("Crowd chứa giá trị không hợp lệ")
        crowd_start = int(np.random.default_rng(seed).integers(0, len(crowd) - len(music) + 1))
        crowd = crowd[crowd_start:crowd_start + len(music)]
        if music.shape[1] == 2 and crowd.shape[1] == 1:
            crowd = np.repeat(crowd, 2, axis=1)
        elif music.shape[1] == 1 and crowd.shape[1] == 2:
            crowd = crowd.mean(axis=1, keepdims=True)
        music_rms = float(np.sqrt(np.mean(music.astype(np.float64) ** 2)))
        crowd_rms = float(np.sqrt(np.mean(crowd.astype(np.float64) ** 2)))
        if crowd_rms == 0:
            raise ValueError("Đoạn crowd đã chọn im lặng; không thể tính SNR")
        if music_rms == 0:
            raise ValueError("Nhạc im lặng; không thể tính SNR")
        crowd_gain = music_rms / crowd_rms * 10 ** (-snr_db / 20)
        mixture = music + crowd * crowd_gain

    peak = max(np.max(np.abs(signal)) for signal in (mixture, vocals, instrumental))
    gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0
    info = {
        "split": split,
        "seed": seed,
        "music_start_sample": music_start_sample,
        "length_samples": len(music),
        "crowd_source": str(crowd_source) if snr_db is not None else None,
        "crowd_start_sample": crowd_start,
        "snr_db": snr_db,
        "crowd_gain": crowd_gain,
        "common_gain": float(gain),
        "sample_rate": SAMPLE_RATE,
    }
    return mixture * gain, vocals * gain, instrumental * gain, info


def stft(samples):
    """Chuyển mảng (số mẫu, số kênh) thành phổ phức (kênh, tần số, khung)."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] not in (1, 2):
        raise ValueError("Âm thanh phải có dạng (số mẫu, 1 hoặc 2 kênh) và không rỗng")
    if not np.isfinite(samples).all():
        raise ValueError("Âm thanh chứa giá trị không hợp lệ")

    signal = torch.from_numpy(samples.T.copy())
    if signal.shape[-1] <= FFT_SIZE // 2:
        signal = F.pad(signal, (0, FFT_SIZE // 2 + 1 - signal.shape[-1]))
    window = torch.hann_window(FFT_SIZE, periodic=True, dtype=signal.dtype, device=signal.device)
    return torch.stft(signal, FFT_SIZE, HOP_SIZE, window=window, center=True, return_complex=True)


def istft(spectrum, length):
    """Tái tạo âm thanh và cắt về đúng số mẫu ban đầu."""
    if not isinstance(spectrum, torch.Tensor) or not spectrum.is_complex():
        raise ValueError("Phổ phải là tensor phức từ STFT")
    if spectrum.ndim != 3 or spectrum.shape[0] not in (1, 2) or spectrum.shape[1] != FFT_SIZE // 2 + 1:
        raise ValueError("Phổ phải có dạng (1 hoặc 2 kênh, 1025 tần số, số khung)")
    if not isinstance(length, int) or length <= 0:
        raise ValueError("Độ dài đầu ra phải là số nguyên dương")
    window = torch.hann_window(FFT_SIZE, periodic=True, dtype=spectrum.real.dtype, device=spectrum.device)
    signal = torch.istft(spectrum, FFT_SIZE, HOP_SIZE, window=window, center=True, length=length)
    return signal.transpose(0, 1).cpu().numpy()


def reduce_crowd(samples, crowd_sample=None, *, strength=0.3, floor=0.5):
    """Giảm phổ theo mẫu crowd hoặc phân vị thấp của chính tín hiệu."""
    if not 0 <= strength <= 1 or not 0 <= floor <= 1:
        raise ValueError("strength và floor phải nằm trong khoảng 0–1")
    spectrum = stft(samples)
    magnitude = spectrum.abs().numpy()
    if crowd_sample is None:
        noise = np.percentile(magnitude, 20, axis=2, keepdims=True)
    else:
        crowd_sample = np.asarray(crowd_sample, dtype=np.float32)
        noise_magnitude = stft(crowd_sample).abs().numpy()
        if not np.any(noise_magnitude):
            raise ValueError("Mẫu crowd im lặng, không thể ước lượng nhiễu")
        noise = np.median(noise_magnitude, axis=2, keepdims=True)
        if noise.shape[0] != magnitude.shape[0]:
            noise = np.repeat(noise, 2, axis=0) if noise.shape[0] == 1 else noise.mean(axis=0, keepdims=True)
    mask = 1.0 - strength * noise / (magnitude + 1e-8)
    mask = uniform_filter(np.clip(mask, floor, 1.0), size=(1, 3, 5), mode="nearest")
    return istft(spectrum * torch.from_numpy(mask.astype(np.float32)), len(samples))


def si_sdr(reference, estimate):
    """SI-SDR stereo với hệ số chung; None khi tham chiếu im lặng."""
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if reference.ndim != 2 or not len(reference) or reference.shape[1] not in (1, 2):
        raise ValueError("Tham chiếu phải có dạng (số mẫu, 1 hoặc 2 kênh)")
    if reference.shape != estimate.shape:
        raise ValueError("Tham chiếu và đầu ra phải cùng độ dài và số kênh")
    if not np.isfinite(reference).all() or not np.isfinite(estimate).all():
        raise ValueError("Âm thanh chứa giá trị không hợp lệ")
    ref = (reference - reference.mean(axis=0)).reshape(-1)
    est = (estimate - estimate.mean(axis=0)).reshape(-1)
    power = np.dot(ref, ref)
    if power <= 1e-12:
        return None
    target = np.dot(est, ref) / power * ref
    error = est - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(error, error) + 1e-12)))
