"""Suy luận cascade: bỏ tiếng khán giả trước, rồi tách giọng hát."""

from pathlib import Path

import numpy as np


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
    """

    def __init__(self, checkpoint, config, crowd_checkpoint, crowd_config, device="cpu"):
        self.crowd_model = CrowdSeparator(crowd_checkpoint, crowd_config, device=device)
        try:
            self.vocal_model = BSRoformerSeparator(checkpoint, config, device=device)
        except Exception:
            self.crowd_model.close()
            raise

    def separate(self, samples):
        """Trả về (vocals, instrumental, crowd); ba nguồn cộng lại bằng bản trộn."""
        samples = np.asarray(samples, dtype=np.float32)
        crowd = self.crowd_model.separate(samples)
        vocals, instrumental = self.vocal_model.separate(samples - crowd)
        return vocals, instrumental, crowd

    def close(self):
        self.crowd_model.close()
        self.vocal_model.close()
