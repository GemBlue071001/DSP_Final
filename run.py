"""Chạy tách nguồn bằng Spleeter, BS-RoFormer hoặc cascade (bỏ crowd rồi tách giọng)."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

from audio import read_audio, reduce_crowd, write_audio
from model import BSRoformerSeparator, CascadeSeparator, SpleeterSeparator


def main():
    parser = argparse.ArgumentParser(description="Tách giọng hát và nhạc nền")
    commands = parser.add_subparsers(dest="command", required=True)
    separate = commands.add_parser("separate")
    separate.add_argument("--input", required=True)
    separate.add_argument("--model", choices=("unet", "bsroformer"), required=True)
    separate.add_argument("--checkpoint", required=True)
    separate.add_argument("--output-dir", required=True)
    separate.add_argument("--model-config")
    separate.add_argument("--backend-dir", help="Thư mục backend pt-spleeter cho model unet")
    separate.add_argument("--pipeline", choices=("direct", "cascade"), default="direct",
                          help="direct: tách giọng thẳng từ bản trộn; "
                               "cascade: bỏ crowd trước rồi tách giọng")
    separate.add_argument("--freq-bins", type=int, choices=(1024, 1536), default=1024,
                          help="Chỉ cho unet: 1024 tới 11 kHz, 1536 tới 16,5 kHz")
    separate.add_argument("--crowd-checkpoint", help="Checkpoint model crowd cho cascade")
    separate.add_argument("--crowd-config", help="YAML model crowd cho cascade")
    separate.add_argument("--reduce-crowd", action="store_true")
    separate.add_argument("--crowd-sample", help="File chỉ chứa tiếng khán giả (tùy chọn)")
    args = parser.parse_args()

    try:
        if args.crowd_sample and not args.reduce_crowd:
            raise ValueError("--crowd-sample chỉ dùng cùng --reduce-crowd")
        if args.model == "bsroformer" and not args.model_config:
            raise ValueError("BS-RoFormer cần --model-config trỏ tới file YAML")
        if args.model == "unet" and not args.backend_dir:
            raise ValueError("Spleeter cần --backend-dir trỏ tới thư mục pt-spleeter")
        if args.model != "unet" and args.freq_bins != 1024:
            raise ValueError("--freq-bins chỉ dùng với --model unet")
        cascade = args.pipeline == "cascade"
        if cascade:
            if not (args.crowd_checkpoint and args.crowd_config):
                raise ValueError("cascade cần --crowd-checkpoint và --crowd-config")
            if args.reduce_crowd:
                raise ValueError("cascade đã tách crowd; không dùng cùng --reduce-crowd")
        elif args.crowd_checkpoint or args.crowd_config:
            raise ValueError("--crowd-checkpoint và --crowd-config chỉ dùng cùng --pipeline cascade")
        output = Path(args.output_dir)
        names = ["vocals_raw.wav", "instrumental_raw.wav", "run_metadata.json"]
        if args.reduce_crowd:
            names += ["vocals_clean.wav", "instrumental_clean.wav", "crowd_reduction.json"]
        paths = [output / name for name in names]
        crowd_path = output / "crowd_raw.wav"
        if any(path.exists() for path in paths + ([crowd_path] if cascade else [])):
            raise FileExistsError(f"Đầu ra đã tồn tại trong {output}; hãy chọn thư mục khác")
        samples, _ = read_audio(args.input)
        crowd = read_audio(args.crowd_sample)[0] if args.crowd_sample else None
        if crowd is not None and not crowd.any():
            raise ValueError("Mẫu crowd im lặng, không thể ước lượng nhiễu")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
        print(f"Đang chạy trên {device}...")
        started = time.perf_counter()
        if cascade:
            separator = CascadeSeparator(args.checkpoint, args.model_config,
                                         args.crowd_checkpoint, args.crowd_config, device=device,
                                         backend_dir=args.backend_dir if args.model == "unet" else None,
                                         freq_bins=args.freq_bins)
        elif args.model == "unet":
            separator = SpleeterSeparator(args.checkpoint, args.backend_dir, device=device,
                                          freq_bins=args.freq_bins)
        else:
            separator = BSRoformerSeparator(args.checkpoint, args.model_config, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        loaded = time.perf_counter()
        try:
            if cascade:
                vocals, instrumental, crowd_estimate = separator.separate(samples)
            else:
                vocals, instrumental = separator.separate(samples)
            if device == "cuda":
                torch.cuda.synchronize()
            separated = time.perf_counter()
        finally:
            separator.close()
        output.mkdir(parents=True, exist_ok=True)
        write_audio(paths[0], vocals)
        write_audio(paths[1], instrumental)
        print(f"Đã lưu: {paths[0]} và {paths[1]}")
        if cascade:
            write_audio(crowd_path, crowd_estimate)
            print(f"Đã lưu tiếng khán giả: {crowd_path}")
        gate_seconds = None
        if args.reduce_crowd:
            gate_start = time.perf_counter()
            clean_vocals = reduce_crowd(vocals, crowd)
            clean_instrumental = reduce_crowd(instrumental, crowd)
            gate_seconds = time.perf_counter() - gate_start
            write_audio(paths[3], clean_vocals)
            write_audio(paths[4], clean_instrumental)
            metadata = {"crowd_sample": str(args.crowd_sample) if args.crowd_sample else None,
                        "noise_estimate": "crowd_sample" if crowd is not None else "output_percentile_20",
                        "strength": 0.3, "floor": 0.5}
            paths[5].write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Đã lưu sau giảm crowd: {paths[3]} và {paths[4]}")
        info = {
            "input": str(Path(args.input).resolve()), "model": args.model,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "model_config": str(Path(args.model_config).resolve()) if args.model_config else None,
            "device": device_name, "sample_rate": 44100, "channels": samples.shape[1],
            "duration_seconds": len(samples) / 44100,
            "model_load_seconds": loaded - started, "separation_seconds": separated - loaded,
            "crowd_reduction_seconds": gate_seconds, "reduce_crowd": args.reduce_crowd,
            "crowd_sample": str(Path(args.crowd_sample).resolve()) if args.crowd_sample else None,
            "pipeline": args.pipeline,
            "crowd_checkpoint": str(Path(args.crowd_checkpoint).resolve()) if cascade else None,
            "crowd_config": str(Path(args.crowd_config).resolve()) if cascade else None,
            "freq_bins": args.freq_bins if args.model == "unet" else None,
            "instrumental_method": ("model_accompaniment" if args.model == "unet"
                                    else "mixture_minus_crowd_minus_vocals" if cascade
                                    else "mixture_minus_vocals"),
        }
        paths[2].write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Thiết bị: {device_name}; tách: {info['separation_seconds']:.2f} giây")
        if cascade:
            print("Cascade: model crowd có thể lấy nhầm một phần giọng hát vào crowd_raw.wav.")
        else:
            print("Nhạc nền vẫn có thể chứa giọng hát hoặc tiếng khán giả.")
    except Exception as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
