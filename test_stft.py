from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from audio import HOP_SIZE, read_audio, stft, istft, write_audio


path = "data/crowd/199277__kentvideoproduction__applause.wav"
output_dir = Path("results")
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

print("Da luu anh va am thanh vao thu muc results/")
