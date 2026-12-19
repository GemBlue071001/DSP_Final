"""Fine-tune thử hai U-Net của Spleeter trên MUSDB18 bản 7 giây.

Mục đích là chạy được và hiểu quy trình train. Vài đoạn 7 giây không đủ để khẳng định
mô hình tốt hơn: loss trên bài train giảm chưa chắc điểm trên bài test tăng.

Với --crowd-dir, mỗi mẫu train được trộn thêm tiếng khán giả (xem crowd_example). Loss và
SI-SDR trước/sau in ở cuối vẫn đo trên bài test không có khán giả; muốn xem theo SNR thì
chạy evaluate.py với checkpoint mới.
"""

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from audio import mix_crowd, prepare_music, read_audio, si_sdr, stft
from model import SpleeterSeparator


# Kích thước mạng đã học: 512 khung (khoảng 12 giây) × 1024 bin (tới khoảng 11 kHz).
FRAMES = 512
BINS = 1024
# Bài dùng làm validation trong evaluate.py, không được đưa vào train.
RESERVED = {"Young Griffo - Pennies", "Zeno - Signs"}


def load_track(folder):
    """Đọc một bài MUSDB18, trả (bản trộn, giọng, nhạc nền) dạng sóng stereo."""
    stems = [read_audio(folder / f"{name}.wav")[0] for name in ("vocals", "drums", "bass", "other")]
    mixture, vocals, instrumental, _ = prepare_music(*stems)
    return mixture, vocals, instrumental


def magnitude(samples):
    """Sóng âm -> biên độ STFT dạng (2 kênh, số khung, 1024 bin).

    Chỉ lấy biên độ vì U-Net chỉ ước lượng biên độ; lúc tách, pha được lấy từ bản trộn.
    """
    if samples.shape[1] == 1:
        samples = np.repeat(samples, 2, axis=1)
    spectrum = stft(samples, n_fft=4096, hop=1024, pad_mode="constant")
    return spectrum[:, :BINS, :].abs().transpose(1, 2)


def crop(tensors, randomly):
    """Cắt cùng một đoạn 512 khung ở cả ba phổ, đệm 0 nếu bài ngắn hơn.

    Đầu ra của mạng là mask × đầu vào, nên chỗ đệm 0 cho ra 0 và không tạo sai số.
    """
    length = tensors[0].shape[1]
    start = random.randint(0, length - FRAMES) if randomly and length > FRAMES else 0
    pieces = [tensor[:, start:start + FRAMES, :] for tensor in tensors]
    return [F.pad(piece, (0, 0, 0, FRAMES - piece.shape[1])) for piece in pieces]


def loss_of(model, mixture, vocals, instrumental):
    """L1 giữa biên độ ước lượng và biên độ gốc của hai nguồn, như loss của Spleeter."""
    return (F.l1_loss(model.stems["vocals"](mixture), vocals)
            + F.l1_loss(model.stems["accompaniment"](mixture), instrumental))


def average_loss(model, spectra, device):
    model.eval()
    with torch.no_grad():
        losses = [loss_of(model, *(part.unsqueeze(0).to(device) for part in crop(item, False))).item()
                  for item in spectra]
    return sum(losses) / len(losses)


def average_si_sdr(separator, tracks):
    separator.model.eval()
    vocal_scores, instrumental_scores = [], []
    for mixture, vocals, instrumental in tracks:
        estimated_vocals, estimated_instrumental = separator.separate(mixture)
        vocal_scores.append(si_sdr(vocals, estimated_vocals))
        instrumental_scores.append(si_sdr(instrumental, estimated_instrumental))
    return tuple(np.mean([score for score in scores if score is not None])
                 for scores in (vocal_scores, instrumental_scores))


def load_crowds(folder):
    """Đọc các bản thu khán giả dùng để train, bỏ bản ngắn hơn một đoạn nhạc 7 giây."""
    crowds = []
    for path in sorted(Path(folder).glob("*.wav")):
        samples = read_audio(path)[0]
        if len(samples) >= 8 * 44100:
            crowds.append((path, samples))
    if not crowds:
        raise FileNotFoundError(f"Không có bản thu khán giả đủ dài trong {folder}")
    return crowds


def crowd_example(track, crowds):
    """Trộn ngẫu nhiên tiếng khán giả vào một bài, trả ba phổ biên độ đã cắt.

    Một phần tư số mẫu giữ nguyên không có khán giả, phần còn lại có SNR −5, 0 hoặc 5 dB
    như evaluate.py. Mục tiêu của nhạc nền là bản trộn − giọng, tức là gồm cả khán giả:
    lúc tách, mask giọng + mask nhạc nền = 1 nên khán giả buộc phải vào một bên, và ta
    dạy U-Net đẩy nó sang nhạc nền để giọng sạch hơn.
    """
    mixture, vocals, instrumental = track
    snr = random.choice((None, -5, 0, 5))
    if snr is not None:
        path, crowd = random.choice(crowds)
        mixture, vocals, instrumental, _ = mix_crowd(
            vocals, instrumental, crowd, snr, seed=random.randrange(2 ** 31),
            split="train", crowd_source=path)
    return crop([magnitude(signal) for signal in (mixture, vocals, mixture - vocals)], True)


def pick_tracks(folder, count):
    tracks = sorted(path for path in folder.iterdir() if path.is_dir() and path.name not in RESERVED)
    if not tracks:
        raise FileNotFoundError(f"Không có bài nào trong {folder}")
    return tracks[:count]


def main():
    parser = argparse.ArgumentParser(description="Fine-tune thử Spleeter 2-stems")
    parser.add_argument("--data", default="data/MUSDB18-7-WAV")
    parser.add_argument("--checkpoint", required=True, help="Trọng số Spleeter .pt ban đầu")
    parser.add_argument("--backend-dir", required=True)
    parser.add_argument("--output", required=True, help="File .pt mới, không ghi đè")
    parser.add_argument("--tracks", type=int, default=8, help="Số bài train")
    parser.add_argument("--eval-tracks", type=int, default=3, help="Số bài test để chấm")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    # Learning rate nhỏ: trọng số đã biết tách, bước lớn dễ phá phần đã học.
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--crowd-dir", help="Thư mục WAV khán giả để trộn khi train; "
                                            "không được chứa bản thu dùng cho validation/test")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        parser.error(f"File đầu ra đã tồn tại: {output}")
    if output.suffix != ".pt":
        parser.error("--output phải là file .pt")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = Path(args.data)
    train_tracks = [load_track(path) for path in pick_tracks(data / "train", args.tracks)]
    test_tracks = [load_track(path) for path in pick_tracks(data / "test", args.eval_tracks)]
    train_spectra = [[magnitude(signal) for signal in track] for track in train_tracks]
    test_spectra = [[magnitude(signal) for signal in track] for track in test_tracks]
    crowds = load_crowds(args.crowd_dir) if args.crowd_dir else None

    # Bắt đầu từ trọng số Spleeter thay vì ngẫu nhiên: cần ít dữ liệu hơn nhiều.
    separator = SpleeterSeparator(args.checkpoint, args.backend_dir, device=device)
    model = separator.model
    optimizer = torch.optim.Adam(model.stems.parameters(), lr=args.lr)

    before_loss = (average_loss(model, train_spectra, device), average_loss(model, test_spectra, device))
    before_score = average_si_sdr(separator, test_tracks)

    losses = []
    for step in range(1, args.steps + 1):
        model.train()
        # Batch nhỏ cho thống kê BatchNorm rất nhiễu, nên giữ thống kê đã học.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        if crowds:
            batch = [crowd_example(random.choice(train_tracks), crowds) for _ in range(args.batch_size)]
        else:
            batch = [crop(random.choice(train_spectra), True) for _ in range(args.batch_size)]
        mixture, vocals, instrumental = (torch.stack(parts).to(device) for parts in zip(*batch))
        loss = loss_of(model, mixture, vocals, instrumental)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step == 1 or step % 10 == 0:
            print(f"bước {step:4}/{args.steps}: loss {loss.item():.4f}", flush=True)

    after_loss = (average_loss(model, train_spectra, device), average_loss(model, test_spectra, device))
    after_score = average_si_sdr(separator, test_tracks)

    output.parent.mkdir(parents=True, exist_ok=True)
    separator.save_checkpoint(output)

    rows = (("loss bài train", before_loss[0], after_loss[0]),
            ("loss bài test", before_loss[1], after_loss[1]),
            ("SI-SDR giọng (test)", before_score[0], after_score[0]),
            ("SI-SDR nhạc nền (test)", before_score[1], after_score[1]))
    print(f"\n{'':24}{'trước':>10}{'sau':>10}")
    for label, before, after in rows:
        print(f"{label:24}{before:10.4f}{after:10.4f}")
    # Ghi số liệu cạnh checkpoint để biết checkpoint này được train thế nào.
    summary = {
        "cau_hinh": vars(args),
        "thiet_bi": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "bai_train": [path.name for path in pick_tracks(data / "train", args.tracks)],
        "bai_test": [path.name for path in pick_tracks(data / "test", args.eval_tracks)],
        "khan_gia_train": [path.name for path, _ in crowds] if crowds else None,
        "loss_theo_buoc": losses,
        "truoc_sau": {label: {"truoc": float(before), "sau": float(after)}
                      for label, before, after in rows},
    }
    output.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"Đã lưu: {output} và {output.with_suffix('.json')}")


if __name__ == "__main__":
    sys.exit(main())
