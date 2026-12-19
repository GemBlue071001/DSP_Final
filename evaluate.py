"""Chạy thí nghiệm trên đoạn mô phỏng có tham chiếu và lưu số liệu cho báo cáo.

Bốn phần:
1. Kiểm tra STFT/iSTFT với mask bằng 1 (chồng lấp, độ dài, sai số).
2. Pha bản trộn so với pha nguồn, khi giữ nguyên biên độ của nguồn.
3. Ma trận: mô hình × SNR khán giả × (trước, sau spectral gate), chấm bằng SI-SDR.
4. Tùy chọn --prefilters: lọc khán giả khỏi bản trộn trước khi tách, bằng một mẫu chỉ có
   khán giả. "oracle" trừ đúng tín hiệu khán giả đã trộn (mức trần, chỉ có trong mô phỏng);
   "wiener" và "nmf" dùng mẫu từ phần khác của cùng bản thu ("cung"), và nếu có
   --other-profile thì cả một bản thu khác ("khac"). Kết quả lọc → prefilter.csv.

Chọn tham số trên --split validation, sau đó mới chạy một lần với --split test.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import check_NOLA
import torch

from audio import (hann_window, istft, mix_crowd, nmf_crowd, prepare_music, read_audio,
                   reduce_crowd, si_sdr, stft, wiener_crowd, write_audio)
from model import BSRoformerSeparator, SpleeterSeparator


# Bài nhạc và bản thu khán giả tách riêng giữa validation và test.
SPLITS = {
    "validation": ("train/Young Griffo - Pennies", "199277__kentvideoproduction__applause.wav"),
    "test": ("test/Zeno - Signs", "365132__soundsexciting__crowd-cheering.wav"),
}
SNRS = (None, -5, 0, 5)  # None là không có khán giả
BS_NAME = "model_bs_roformer_ep_317_sdr_12.9755"
SEED = 17


def check_reconstruction(samples):
    """Đặt mask bằng 1 cho hai cấu hình STFT và đo sai số tái tạo."""
    samples = np.asarray(samples, dtype=np.float32)
    results = []
    for n_fft, hop, pad_mode in ((2048, 512, "reflect"), (4096, 1024, "constant")):
        spectrum = stft(samples, n_fft=n_fft, hop=hop, pad_mode=pad_mode)
        mask = torch.ones_like(spectrum.real)
        rebuilt = istft(spectrum * mask, len(samples), n_fft=n_fft, hop=hop)
        error = rebuilt.astype(np.float64) - samples.astype(np.float64)
        # Đối chiếu phổ tự viết với torch.stft để biết FFT theo khung có đúng không.
        expected = torch.stft(torch.from_numpy(samples.T.copy()), n_fft, hop,
                              window=torch.hann_window(n_fft), center=True,
                              pad_mode=pad_mode, return_complex=True)
        results.append({
            "n_fft": n_fft, "hop": hop, "dem_bien": pad_mode,
            "nola": bool(check_NOLA(hann_window(n_fft), n_fft, n_fft - hop)),
            "so_mau_vao": len(samples), "so_mau_ra": len(rebuilt),
            "sai_so_rms": float(np.sqrt(np.mean(error ** 2))),
            "sai_so_lon_nhat": float(np.max(np.abs(error))),
            "lech_pho_so_voi_torch": float((spectrum - expected).abs().max()),
        })
    return results


def phase_experiment(mixture, reference):
    """Giữ biên độ của nguồn, tái tạo với pha bản trộn rồi với pha của chính nguồn."""
    source_spectrum = stft(reference)
    mixture_phase = torch.angle(stft(mixture))
    with_mixture_phase = torch.polar(source_spectrum.abs(), mixture_phase)
    return (si_sdr(reference, istft(with_mixture_phase, len(reference))),
            si_sdr(reference, istft(source_spectrum, len(reference))))


def load_separator(name, args, device):
    checkpoints = Path(args.checkpoints)
    if name == "bsroformer":
        return BSRoformerSeparator(checkpoints / f"{BS_NAME}.ckpt",
                                   checkpoints / f"{BS_NAME}.yaml", device=device)
    checkpoint = checkpoints / "spleeter_2stems_v1_4_0.pt"
    if name == "unet_finetuned":
        checkpoint = Path(args.finetuned)
    freq_bins = 1536 if name == "unet16k" else 1024
    return SpleeterSeparator(checkpoint, args.backend_dir, device=device, freq_bins=freq_bins)


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def difference(after, before):
    return None if after is None or before is None else after - before


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Thí nghiệm tách nguồn trên đoạn mô phỏng")
    parser.add_argument("--data", default="data", help="Thư mục chứa MUSDB18-7-WAV/ và crowd/")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--backend-dir", help="Thư mục backend pt-spleeter cho U-Net")
    parser.add_argument("--models", nargs="+", default=["unet11k", "unet16k", "bsroformer"],
                        choices=("unet11k", "unet16k", "unet_finetuned", "bsroformer"))
    parser.add_argument("--finetuned", help="Checkpoint do train.py tạo, cho unet_finetuned")
    parser.add_argument("--split", choices=tuple(SPLITS), default="validation")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.3, 0.6],
                        help="Các mức spectral gate cần thử")
    parser.add_argument("--prefilters", nargs="+", default=["none"],
                        choices=("none", "oracle", "wiener", "nmf"),
                        help="Lọc khán giả khỏi bản trộn trước khi tách")
    parser.add_argument("--other-profile",
                        help="Bản thu khán giả khác (vd. từ CrowdioSet) dùng làm mẫu cho wiener/nmf")
    parser.add_argument("--output", required=True, help="Thư mục kết quả mới")
    args = parser.parse_args()

    if any(name.startswith("unet") for name in args.models) and not args.backend_dir:
        parser.error("U-Net cần --backend-dir")
    if "unet_finetuned" in args.models and not args.finetuned:
        parser.error("unet_finetuned cần --finetuned")
    output = Path(args.output)
    if output.exists():
        parser.error(f"Thư mục kết quả đã tồn tại: {output}")

    song, crowd_file = SPLITS[args.split]
    song_dir = Path(args.data) / "MUSDB18-7-WAV" / song
    crowd_path = Path(args.data) / "crowd" / crowd_file
    stems = [read_audio(song_dir / f"{name}.wav")[0] for name in ("vocals", "drums", "bass", "other")]
    # Một tiếng phản xạ sau 80 ms. Tham chiếu mang cùng tiếng vang với nhạc trong bản trộn.
    rir = np.zeros((int(0.08 * 44100) + 1, 1), dtype=np.float32)
    rir[0, 0], rir[-1, 0] = 1.0, 0.3
    _, vocals_base, instrumental_base, _ = prepare_music(*stems, rir=rir)
    crowd = read_audio(crowd_path)[0]

    conditions = {}
    crowd_start = None
    for snr in SNRS:
        mixture, vocals, instrumental, info = mix_crowd(
            vocals_base, instrumental_base, crowd=None if snr is None else crowd, snr_db=snr,
            seed=SEED, split=args.split, crowd_source=None if snr is None else crowd_path)
        label = "khong_crowd" if snr is None else f"snr_{snr}"
        conditions[label] = (mixture, {"vocals": vocals, "instrumental": instrumental})
        if snr is not None:
            # Cùng seed và độ dài nên mọi mức SNR dùng cùng một đoạn khán giả.
            crowd_start = info["crowd_start_sample"]

    # Mẫu khán giả cho bộ lọc: phần dài hơn trong hai phần KHÔNG trùng với đoạn đã trộn vào,
    # giống việc thu riêng tiếng khán giả lúc khác trong cùng buổi diễn.
    length = len(vocals_base)
    before, after = crowd[:crowd_start], crowd[crowd_start + length:]
    profiles = {"cung": before if len(before) >= len(after) else after}
    if len(profiles["cung"]) < 44100:
        parser.error("Bản thu khán giả quá ngắn để lấy mẫu không trùng đoạn đã trộn")
    if args.other_profile:
        profiles["khac"] = read_audio(args.other_profile)[0][:30 * 44100]

    output.mkdir(parents=True)
    checks = check_reconstruction(conditions["khong_crowd"][0])
    (output / "stft_check.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    for check in checks:
        print(f"STFT {check['n_fft']}/{check['hop']}: NOLA {check['nola']}, "
              f"sai số lớn nhất {check['sai_so_lon_nhat']:.2e}, "
              f"lệch phổ so với torch {check['lech_pho_so_voi_torch']:.2e}")

    phase_rows = []
    for label, (mixture, references) in conditions.items():
        for source, reference in references.items():
            mixture_phase, source_phase = phase_experiment(mixture, reference)
            phase_rows.append({"dieu_kien": label, "nguon": source,
                               "si_sdr_pha_ban_tron": mixture_phase,
                               "si_sdr_pha_nguon": source_phase})
        # Cặp tệp và tham chiếu để nghe lại.
        audio_dir = output / label
        audio_dir.mkdir()
        write_audio(audio_dir / "mixture.wav", mixture)
        for source, reference in references.items():
            write_audio(audio_dir / f"ref_{source}.wav", reference)
    write_csv(output / "phase.csv", phase_rows)

    # Bản trộn đưa vào model, theo từng cách lọc trước. Chấm luôn bản đã lọc so với nhạc sạch.
    inputs = {}
    prefilter_rows = []
    for label, (mixture, references) in conditions.items():
        music = references["vocals"] + references["instrumental"]
        candidates = {"none": lambda m=mixture: m}
        if "oracle" in args.prefilters and label != "khong_crowd":
            candidates["oracle"] = lambda m=music: m
        for method, function in (("wiener", wiener_crowd), ("nmf", nmf_crowd)):
            if method in args.prefilters:
                for profile, sample in profiles.items():
                    candidates[f"{method}_{profile}"] = (
                        lambda f=function, m=mixture, s=sample: f(m, s))
        for prefilter, make in candidates.items():
            started = time.perf_counter()
            filtered = make()
            seconds = time.perf_counter() - started
            inputs[label, prefilter] = filtered
            if prefilter != "none":
                write_audio(output / label / f"mixture_{prefilter}.wav", filtered)
            prefilter_rows.append({"split": args.split, "dieu_kien": label, "loc_truoc": prefilter,
                                   "si_sdr_nhac": si_sdr(music, filtered),
                                   "giay_loc": round(seconds, 3)})
    write_csv(output / "prefilter.csv", prefilter_rows)
    print(f"\n{'điều kiện':12} {'lọc trước':14} {'SI-SDR nhạc':>12}")
    for row in prefilter_rows:
        score = "-" if row["si_sdr_nhac"] is None else f"{row['si_sdr_nhac']:.2f}"
        print(f"{row['dieu_kien']:12} {row['loc_truoc']:14} {score:>12}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    rows = []
    for name in args.models:
        separator = load_separator(name, args, device)
        try:
            # Lượt chạy nháp để lần đo đầu không tính cả thời gian khởi động GPU.
            separator.separate(conditions["khong_crowd"][0])
            for (label, prefilter), mixture in inputs.items():
                references = conditions[label][1]
                synchronize(device)
                started = time.perf_counter()
                vocals, instrumental = separator.separate(mixture)
                synchronize(device)
                seconds = time.perf_counter() - started
                estimates = {"vocals": vocals, "instrumental": instrumental}
                for source, estimate in estimates.items():
                    reference = references[source]
                    suffix = "raw" if prefilter == "none" else prefilter
                    write_audio(output / label / f"{name}_{source}_{suffix}.wav", estimate)
                    raw = si_sdr(reference, estimate)
                    base = {"split": args.split, "mo_hinh": name, "dieu_kien": label,
                            "loc_truoc": prefilter, "nguon": source, "thiet_bi": device_name,
                            "giay_tach": round(seconds, 3)}
                    rows.append({**base, "strength": 0.0, "si_sdr": raw, "delta": 0.0,
                                 "giay_gate": 0.0})
                    # Gate sau khi tách chỉ thử trên bản trộn chưa lọc, để so hai cách.
                    for strength in (args.strengths if prefilter == "none" else ()):
                        # Gate tự ước lượng nhiễu từ đầu ra, không nhìn crowd tham chiếu.
                        gate_start = time.perf_counter()
                        cleaned = reduce_crowd(estimate, strength=strength)
                        gate_seconds = time.perf_counter() - gate_start
                        score = si_sdr(reference, cleaned)
                        write_audio(output / label / f"{name}_{source}_gate{strength}.wav", cleaned)
                        rows.append({**base, "strength": strength, "si_sdr": score,
                                     "delta": difference(score, raw),
                                     "giay_gate": round(gate_seconds, 3)})
        finally:
            separator.close()
        print(f"Xong {name}")
    write_csv(output / "matrix.csv", rows)

    print(f"\n{'mô hình':15} {'điều kiện':12} {'lọc trước':14} {'nguồn':13} {'strength':>8} "
          f"{'SI-SDR':>8} {'Δ':>7}")
    for row in rows:
        score = "-" if row["si_sdr"] is None else f"{row['si_sdr']:.2f}"
        delta = "-" if row["delta"] is None else f"{row['delta']:+.2f}"
        print(f"{row['mo_hinh']:15} {row['dieu_kien']:12} {row['loc_truoc']:14} {row['nguon']:13} "
              f"{row['strength']:8.1f} {score:>8} {delta:>7}")
    print(f"\nĐã lưu vào {output}: matrix.csv, prefilter.csv, phase.csv, stft_check.json "
          "và các file WAV")


if __name__ == "__main__":
    sys.exit(main())
