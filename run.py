"""Tách giọng hát, nhạc nền và tiếng khán giả bằng cascade (bỏ crowd trước, tách giọng sau)."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

from audio import read_audio, write_audio
from model import CascadeSeparator


def main():
    parser = argparse.ArgumentParser(description="Tách giọng hát, nhạc nền và tiếng khán giả")
    commands = parser.add_subparsers(dest="command", required=True)
    separate = commands.add_parser("separate")
    separate.add_argument("--input", required=True)
    separate.add_argument("--checkpoint", required=True, help="Checkpoint BS-RoFormer")
    separate.add_argument("--model-config", required=True, help="YAML BS-RoFormer")
    separate.add_argument("--crowd-checkpoint", required=True, help="Checkpoint model crowd")
    separate.add_argument("--crowd-config", required=True, help="YAML model crowd")
    separate.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    try:
        output = Path(args.output_dir)
        names = ["vocals_raw.wav", "instrumental_raw.wav", "run_metadata.json"]
        paths = [output / name for name in names]
        crowd_path = output / "crowd_raw.wav"
        if any(path.exists() for path in paths + [crowd_path]):
            raise FileExistsError(f"Đầu ra đã tồn tại trong {output}; hãy chọn thư mục khác")
        samples, _ = read_audio(args.input)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
        print(f"Đang chạy trên {device}...")
        started = time.perf_counter()
        separator = CascadeSeparator(args.checkpoint, args.model_config,
                                     args.crowd_checkpoint, args.crowd_config, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        loaded = time.perf_counter()
        try:
            vocals, instrumental, crowd_estimate = separator.separate(samples)
            if device == "cuda":
                torch.cuda.synchronize()
            separated = time.perf_counter()
        finally:
            separator.close()
        output.mkdir(parents=True, exist_ok=True)
        write_audio(paths[0], vocals)
        write_audio(paths[1], instrumental)
        print(f"Đã lưu: {paths[0]} và {paths[1]}")
        write_audio(crowd_path, crowd_estimate)
        print(f"Đã lưu tiếng khán giả: {crowd_path}")
        # Giữ nguyên các khóa của bản có nhiều luồng để tệp metadata không đổi.
        info = {
            "input": str(Path(args.input).resolve()), "model": "bsroformer",
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "model_config": str(Path(args.model_config).resolve()),
            "device": device_name, "sample_rate": 44100, "channels": samples.shape[1],
            "duration_seconds": len(samples) / 44100,
            "model_load_seconds": loaded - started, "separation_seconds": separated - loaded,
            "crowd_reduction_seconds": None, "reduce_crowd": False,
            "crowd_sample": None,
            "pipeline": "cascade",
            "crowd_checkpoint": str(Path(args.crowd_checkpoint).resolve()),
            "crowd_config": str(Path(args.crowd_config).resolve()),
            "instrumental_method": "mixture_minus_crowd_minus_vocals",
        }
        paths[2].write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Thiết bị: {device_name}; tách: {info['separation_seconds']:.2f} giây")
        print("Cascade: model crowd có thể lấy nhầm một phần giọng hát vào crowd_raw.wav.")
    except Exception as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
