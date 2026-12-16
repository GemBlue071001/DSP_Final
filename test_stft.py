"""Kiểm tra STFT/iSTFT tự viết trong audio.py, lấy torch.stft/istft làm chuẩn đối chiếu."""

from pathlib import Path

import numpy as np
import torch

from audio import FFT_SIZE, HOP_SIZE, SAMPLE_RATE, read_audio, stft, istft, write_audio


TOLERANCE = 1e-4


def compare_with_torch(samples, n_fft, hop, pad_mode):
    """Trả về sai số lớn nhất của phổ, của iSTFT sau mask và của phép tái tạo."""
    window = torch.hann_window(n_fft, periodic=True)
    signal = torch.from_numpy(samples.T.copy())
    if pad_mode == "reflect" and signal.shape[-1] <= n_fft // 2:
        signal = torch.nn.functional.pad(signal, (0, n_fft // 2 + 1 - signal.shape[-1]))

    spectrum = stft(samples, n_fft=n_fft, hop=hop, pad_mode=pad_mode)
    expected = torch.stft(signal, n_fft, hop, window=window, center=True,
                          pad_mode=pad_mode, return_complex=True)
    if spectrum.shape != expected.shape:
        raise AssertionError(f"Sai kích thước phổ: {spectrum.shape} khác {expected.shape}")
    spectrum_error = (spectrum - expected).abs().max().item()

    # Mask ngẫu nhiên để iSTFT phải xử lý một phổ đã bị sửa, không chỉ tái tạo.
    masked = expected * torch.rand(expected.shape, generator=torch.Generator().manual_seed(0))
    output = istft(masked, len(samples), n_fft=n_fft, hop=hop)
    reference = torch.istft(masked, n_fft, hop, window=window, center=True, length=len(samples))
    inverse_error = np.max(np.abs(output - reference.numpy().T))

    rebuilt = istft(spectrum, len(samples), n_fft=n_fft, hop=hop)
    if rebuilt.shape != samples.shape:
        raise AssertionError(f"Sai kích thước đầu ra: {rebuilt.shape} khác {samples.shape}")
    rebuild_error = np.max(np.abs(rebuilt - samples))
    return spectrum_error, float(inverse_error), float(rebuild_error)


def check():
    generator = np.random.default_rng(0)
    configs = [(FFT_SIZE, HOP_SIZE, "reflect"), (4096, 1024, "constant")]
    failed = False
    for n_fft, hop, pad_mode in configs:
        for channels in (1, 2):
            for length in (100, n_fft // 2 + 1, 5000, SAMPLE_RATE + 37):
                samples = generator.uniform(-0.5, 0.5, (length, channels)).astype(np.float32)
                errors = compare_with_torch(samples, n_fft, hop, pad_mode)
                passed = max(errors) <= TOLERANCE
                failed = failed or not passed
                print(f"{'DAT ' if passed else 'LOI '} n_fft={n_fft} hop={hop} {pad_mode:8} "
                      f"kenh={channels} mau={length:6}: pho {errors[0]:.2e}, "
                      f"istft {errors[1]:.2e}, tai tao {errors[2]:.2e}")
    if failed:
        raise SystemExit("STFT/iSTFT tu viet co sai so vuot nguong")
    print("Tat ca truong hop deu dat")


def plot(path, output_dir):
    """Vẽ phổ và ghi âm thanh tái tạo từ một file thật."""
    import matplotlib.pyplot as plt

    output_dir.mkdir(exist_ok=True)
    samples, sample_rate = read_audio(path)
    spectrum = stft(samples)
    reconstructed = istft(spectrum, len(samples))

    print("Tan so lay mau:", sample_rate, "Hz")
    print("Am thanh goc:", samples.shape, "(so mau, so kenh)")
    print("Pho STFT:", tuple(spectrum.shape), "(kenh, tan so, khung)")
    print("Am thanh tai tao:", reconstructed.shape)
    print("Sai so lon nhat:", np.max(np.abs(samples - reconstructed)))

    write_audio(output_dir / "istft_reconstructed.wav", reconstructed)

    magnitude = spectrum[0].abs().numpy()
    db = 20 * np.log10(np.maximum(magnitude, 1e-10) / max(magnitude.max(), 1e-10))
    time_end = (spectrum.shape[-1] - 1) * HOP_SIZE / sample_rate
    plt.figure(figsize=(10, 5))
    plt.imshow(db, origin="lower", aspect="auto", extent=[0, time_end, 0, sample_rate / 2],
               cmap="magma", vmin=-80, vmax=0)
    plt.ylim(0, 8000)
    plt.colorbar(label="Độ lớn tương đối (dB)")
    plt.xlabel("Thời gian (giây)")
    plt.ylabel("Tần số (Hz)")
    plt.title("Phổ STFT - kênh trái")
    plt.tight_layout()
    plt.savefig(output_dir / "stft_spectrogram.png", dpi=150)
    plt.close()

    print(f"Da luu anh va am thanh vao thu muc {output_dir}/")


if __name__ == "__main__":
    check()
    demo = Path("data/crowd/199277__kentvideoproduction__applause.wav")
    if demo.is_file():
        plot(demo, Path("results"))
    else:
        print(f"Khong co {demo}, bo qua phan ve pho")
