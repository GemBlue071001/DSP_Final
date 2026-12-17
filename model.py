"""Suy luận Spleeter, BS-RoFormer và cascade (bỏ crowd trước, tách giọng sau)."""

import importlib
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from audio import istft, stft


class SpleeterSeparator:
    """Nạp trọng số Spleeter và tách vocals/accompaniment ở 44,1 kHz."""

    def __init__(self, checkpoint, backend_dir, device="cpu", freq_bins=1024):
        # freq_bins là số bin tần số thấp đưa vào U-Net: 1024 (tới khoảng 11 kHz) như bản
        # gốc, hoặc 1536 (tới khoảng 16,5 kHz) như cấu hình 2stems-16kHz của Spleeter.
        # U-Net chỉ gồm phép chập nên cùng một bộ trọng số chạy được cả hai.
        if freq_bins not in (1024, 1536):
            raise ValueError("freq_bins phải là 1024 hoặc 1536")
        self.freq_bins = freq_bins
        backend_dir = Path(backend_dir).resolve()
        if not (backend_dir / "splitter.py").is_file() or not (backend_dir / "unet.py").is_file():
            raise FileNotFoundError("backend_dir phải chứa splitter.py và unet.py của pt-spleeter")
        sys.path.insert(0, str(backend_dir))
        try:
            splitter = importlib.import_module("splitter")
            if Path(splitter.__file__).resolve().parent != backend_dir:
                raise ImportError("Đã nạp splitter từ thư mục khác; hãy khởi động lại phiên Python")
            checkpoint = Path(checkpoint)
            if checkpoint.suffix == ".pt":
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint}")
                model = splitter.Splitter(stem_names=["vocals", "accompaniment"])
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(state, strict=True)
            else:
                if not Path(str(checkpoint) + ".index").is_file():
                    raise FileNotFoundError(f"Không tìm thấy checkpoint TensorFlow: {checkpoint}.index")
                converter = importlib.import_module("tf2pytorch")
                weights = converter.tf2pytorch(str(checkpoint))
                model = splitter.Splitter(stem_names=["vocals", "accompaniment"])
                state = model.state_dict()
                expected = {key for key in state if key != "win" and not key.endswith("num_batches_tracked")}
                if set(weights) != expected:
                    raise ValueError("Checkpoint không khớp đầy đủ với Spleeter 2-stems")
                state.update({key: torch.from_numpy(value) for key, value in weights.items()})
                model.load_state_dict(state, strict=True)
        finally:
            sys.path.remove(str(backend_dir))
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    def save_checkpoint(self, path):
        """Lưu trọng số đã chuyển để dùng lại mà không cần TensorFlow."""
        torch.save(self.model.cpu().state_dict(), path)
        self.model.to(self.device)

    def close(self):
        """Không giữ tài nguyên ngoài; có để dùng chung cách gọi với các bộ tách khác."""

    def separate(self, samples):
        """Nhận mảng (mẫu, kênh), trả vocals và nhạc nền cùng độ dài."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] not in (1, 2):
            raise ValueError("Âm thanh phải có dạng (số mẫu, 1 hoặc 2 kênh)")
        if not np.isfinite(samples).all():
            raise ValueError("Âm thanh chứa giá trị không hợp lệ")
        channels = samples.shape[1]
        stereo = np.repeat(samples, 2, axis=1) if channels == 1 else samples

        with torch.inference_mode():
            # STFT/iSTFT tự viết trong audio.py, theo đúng cấu hình Spleeter: Hann 4096,
            # hop 1024, đệm 0. Phép biến đổi chạy trên CPU, U-Net chạy trên self.device.
            spectrum = stft(stereo, n_fft=4096, hop=1024, pad_mode="constant").to(self.device)
            low = spectrum[:, :self.freq_bins, :]
            outputs = {"vocals": [], "accompaniment": []}
            for start in range(0, low.shape[-1], 512):
                chunk = low[:, :, start:start + 512]
                frames = chunk.shape[-1]
                magnitude = F.pad(chunk.abs(), (0, 512 - frames)).transpose(1, 2).unsqueeze(0)
                estimates = {name: net(magnitude) for name, net in self.model.stems.items()}
                total = sum(value.square() for value in estimates.values()) + 1e-10
                for name, estimate in estimates.items():
                    mask = ((estimate.square() + 0.5e-10) / total)[0].transpose(1, 2)[:, :, :frames]
                    outputs[name].append(chunk * mask)

            result = {}
            for name, parts in outputs.items():
                low_source = torch.cat(parts, dim=-1)
                # Phần tần số U-Net không xử lý được đặt bằng 0 ở cả hai nguồn.
                full_source = F.pad(low_source, (0, 0, 0, 2049 - self.freq_bins))
                waveform = istft(full_source, len(samples), n_fft=4096, hop=1024)
                if channels == 1:
                    waveform = waveform.mean(axis=1, keepdims=True)
                result[name] = waveform
        return result["vocals"], result["accompaniment"]


class BSRoformerSeparator:
    """Tách vocals bằng MSST và tạo nhạc nền từ phần còn lại."""

    def __init__(self, checkpoint, config, device="cpu"):
        for path in (checkpoint, config):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Không tìm thấy checkpoint hoặc cấu hình: {path}")
        try:
            import msst
        except ImportError as error:
            raise ImportError("Hãy cài thư viện bằng pip install -r requirements.txt") from error
        self.separator = msst.Separator(
            model_type="bs_roformer", config_path=str(config),
            checkpoint_path=str(checkpoint), force_cpu=device == "cpu",
            detailed_progress=False,
        )
        if self.separator.sample_rate != 44100 or "vocals" not in self.separator.instruments:
            self.separator.close()
            raise ValueError("YAML phải cấu hình model vocals ở 44.100 Hz")

    def separate(self, samples):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or not len(samples) or samples.shape[1] not in (1, 2):
            raise ValueError("Âm thanh phải có dạng (số mẫu, 1 hoặc 2 kênh)")
        if not np.isfinite(samples).all():
            raise ValueError("Âm thanh chứa giá trị không hợp lệ")
        stereo = np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples
        vocals = np.asarray(self.separator.separate(stereo, channels_first=False)["vocals"]).T
        if vocals.shape != stereo.shape or not np.isfinite(vocals).all():
            raise ValueError("Đầu ra vocals không hợp lệ hoặc không khớp độ dài")
        if samples.shape[1] == 1:
            vocals = vocals.mean(axis=1, keepdims=True)
        return vocals, samples - vocals

    def close(self):
        self.separator.close()


class CrowdSeparator:
    """Tách tiếng khán giả bằng Mel-Band RoFormer (aufr33/viperx) qua MSST."""

    def __init__(self, checkpoint, config, device="cpu"):
        for path in (checkpoint, config):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Không tìm thấy checkpoint hoặc cấu hình crowd: {path}")
        try:
            import msst
        except ImportError as error:
            raise ImportError("Hãy cài thư viện bằng pip install -r requirements.txt") from error
        self.separator = msst.Separator(
            model_type="mel_band_roformer", config_path=str(config),
            checkpoint_path=str(checkpoint), force_cpu=device == "cpu",
            detailed_progress=False,
        )
        if self.separator.sample_rate != 44100 or "crowd" not in self.separator.instruments:
            self.separator.close()
            raise ValueError("YAML phải cấu hình model crowd ở 44.100 Hz")

    def separate(self, samples):
        """Trả về ước lượng tiếng khán giả, cùng kích thước với đầu vào."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or not len(samples) or samples.shape[1] not in (1, 2):
            raise ValueError("Âm thanh phải có dạng (số mẫu, 1 hoặc 2 kênh)")
        if not np.isfinite(samples).all():
            raise ValueError("Âm thanh chứa giá trị không hợp lệ")
        stereo = np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples
        crowd = np.asarray(self.separator.separate(stereo, channels_first=False)["crowd"]).T
        if crowd.shape != stereo.shape or not np.isfinite(crowd).all():
            raise ValueError("Đầu ra crowd không hợp lệ hoặc không khớp độ dài")
        return crowd.mean(axis=1, keepdims=True) if samples.shape[1] == 1 else crowd

    def close(self):
        self.separator.close()


class CascadeSeparator:
    """Bỏ tiếng khán giả trước, rồi tách giọng từ phần còn lại.

    crowd = model crowd(mix); rest = mix - crowd;
    vocals = BS-RoFormer(rest); instrumental = rest - vocals.
    BS-RoFormer chưa gặp tiếng khán giả khi huấn luyện nên dễ nhận nhầm tiếng
    hò hét là giọng hát; bỏ crowd trước giúp tránh lỗi này. Model crowd có thể
    lấy nhầm một phần giọng hát vào crowd.

    Khi có backend_dir, bộ tách sau model crowd là U-Net Spleeter. Lúc đó nhạc nền
    là đầu ra của U-Net, nên ba nguồn không còn cộng lại đúng bằng bản trộn.
    """

    def __init__(self, checkpoint, config, crowd_checkpoint, crowd_config, device="cpu",
                 backend_dir=None, freq_bins=1024):
        self.crowd_model = CrowdSeparator(crowd_checkpoint, crowd_config, device=device)
        try:
            if backend_dir:
                self.vocal_model = SpleeterSeparator(checkpoint, backend_dir, device=device,
                                                     freq_bins=freq_bins)
            else:
                self.vocal_model = BSRoformerSeparator(checkpoint, config, device=device)
        except Exception:
            self.crowd_model.close()
            raise

    def separate(self, samples):
        """Trả về (vocals, instrumental, crowd)."""
        samples = np.asarray(samples, dtype=np.float32)
        crowd = self.crowd_model.separate(samples)
        vocals, instrumental = self.vocal_model.separate(samples - crowd)
        return vocals, instrumental, crowd

    def close(self):
        self.crowd_model.close()
        self.vocal_model.close()
