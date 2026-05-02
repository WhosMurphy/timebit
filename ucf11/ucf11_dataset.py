"""
UCF11 (YouTube Action) Dataset loader for V2 video tests.

数据来源：用户已手动准备好放在 `data/UCF11/`。
11 类 × 25 group × 多 clip = 1600 个 .mpg 文件。
RGB 320×240 @ 30fps，每段 70-700 帧（avg ~200）。

目录结构：
    data/UCF11/
    ├── basketball/
    │   ├── Annotation/                 ← .xgtf 标注（忽略）
    │   ├── v_shooting_01/              ← group 01
    │   │   ├── v_shooting_01_01.mpg    ← clip 01 of group 01
    │   │   └── ...
    │   └── ...
    └── (10 other classes)

用法：
    from ucf11_dataset import UCF11ActionDataset, UCF11_CLASSES

    train_ds = UCF11ActionDataset("./data/UCF11", split="train",
                                  T=128, resolution=64, in_channels=3)

split 按 group 切分（**同 group 的 clip 共享强度，必须 group-level split 防泄漏**）：
- train = groups 1-20，test = groups 21+

缓存：每段视频在目标分辨率下整段缓存到 `<root>/cache/full_R{res}_{ch}ch/{stem}.pt`，
后续 epoch 直读。grayscale 缓存 shape `[N, H, W]`，RGB shape `[N, 3, H, W]`。
"""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


UCF11_CLASSES = (
    "basketball",
    "biking",
    "diving",
    "golf_swing",
    "horse_riding",
    "soccer_juggling",
    "swing",
    "tennis_swing",
    "trampoline_jumping",
    "volleyball_spiking",
    "walking",
)


# ============================================================
# Decode helpers
# ============================================================
def _parse_group(mpg_path: str) -> int:
    """从 'data/UCF11/basketball/v_shooting_01/v_shooting_01_05.mpg' 提取 group id 1。
    parent dir name 末尾的两位数字就是 group。
    """
    parent = Path(mpg_path).parent.name      # 'v_shooting_01'
    last = parent.split("_")[-1]
    return int(last)


def _read_full_video(path: str, resolution: int, in_channels: int = 3) -> torch.Tensor:
    """整段读 mpg → resize → 归一到 [0,1] float32。

    返回：
      grayscale (in_channels=1)  → [N_total, H, W]
      RGB       (in_channels=3)  → [N_total, 3, H, W]    (channel-first 标准)
    """
    if in_channels not in (1, 3):
        raise ValueError(f"in_channels must be 1 or 3, got {in_channels}")

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if in_channels == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        else:
            # cv2 默认 BGR → 转 RGB 保持视觉直觉
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else \
                    cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        small = cv2.resize(frame, (resolution, resolution),
                           interpolation=cv2.INTER_AREA)
        frames.append(small)
    cap.release()

    if not frames:
        raise RuntimeError(f"empty / unreadable video: {path}")

    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    if in_channels == 3:
        # [N, H, W, 3] → [N, 3, H, W]
        arr = np.transpose(arr, (0, 3, 1, 2)).copy()
    return torch.from_numpy(arr)


# ============================================================
# Dataset
# ============================================================
class UCF11ActionDataset(Dataset):
    """UCF11 11-class action recognition dataset。

    返回：
      x: torch.float32 [T, F]
         F = in_channels * resolution * resolution
         （RGB 64×64 → F = 12288；下游模型在 forward 里 reshape 成 [B, T, C, H, W]）
      y: int   类别标签 ∈ [0, 11)

    group-based split（避免同源视频泄漏）：
      train = groups 1..20
      test  = groups 21+（实际 max 取决于 class，通常 22-25）

    缓存策略：
      整段视频在目标分辨率 + 目标 channels 下缓存到
      `<root>/cache/full_R{res}_{ch}ch/{stem}.pt`。
      __getitem__ 从缓存读全长 → 按 temporal_jitter 决定 deterministic / random 采 T 帧。
    """

    DEFAULT_TRAIN_GROUPS: Tuple[int, ...] = tuple(range(1, 21))     # 1..20
    DEFAULT_TEST_GROUPS:  Tuple[int, ...] = tuple(range(21, 30))    # 21..29 (实际数据 max ~25)

    def __init__(self,
                 root: str = "./data/UCF11",
                 split: str = "train",
                 T: int = 128,
                 resolution: int = 64,
                 in_channels: int = 3,
                 temporal_jitter: "bool | None" = None,
                 use_cache: bool = True,
                 train_groups: Tuple[int, ...] = DEFAULT_TRAIN_GROUPS,
                 test_groups:  Tuple[int, ...] = DEFAULT_TEST_GROUPS):
        self.root = Path(root)
        self.split = split
        self.T = T
        self.resolution = resolution
        self.in_channels = in_channels
        self.temporal_jitter = (split == "train") if temporal_jitter is None else temporal_jitter

        self.use_cache = use_cache
        ch_tag = "RGB" if in_channels == 3 else "gray"
        self.cache_dir = (self.root / "cache" / f"full_R{resolution}_{ch_tag}"
                          if use_cache else None)

        if split == "train":
            groups = set(train_groups)
        elif split == "test":
            groups = set(test_groups)
        else:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        # walk: data/UCF11/<class>/v_*/v_*.mpg  (跳过 Annotation/)
        self.entries = []
        for label, cls in enumerate(UCF11_CLASSES):
            cls_dir = self.root / cls
            if not cls_dir.exists():
                raise RuntimeError(
                    f"missing class dir: {cls_dir}. UCF11 数据是否解压到 {root}?"
                )
            # 每类下面有多个 v_* group 子目录（外加一个 Annotation/）
            for group_dir in sorted(cls_dir.iterdir()):
                if not group_dir.is_dir():
                    continue
                if group_dir.name == "Annotation" or not group_dir.name.startswith("v_"):
                    continue
                # 当前 group 的 id
                try:
                    gid = int(group_dir.name.split("_")[-1])
                except ValueError:
                    continue
                if gid not in groups:
                    continue
                for mpg in sorted(group_dir.glob("*.mpg")):
                    self.entries.append((str(mpg), label))

        if not self.entries:
            raise RuntimeError(f"no clips found for split={split}")

        per_class = [0] * len(UCF11_CLASSES)
        for _, lbl in self.entries:
            per_class[lbl] += 1
        print(f"  UCF11 {split}: {len(self.entries)} clips  "
              f"jitter={self.temporal_jitter}  channels={in_channels}  "
              f"per-class={dict(zip(UCF11_CLASSES, per_class))}")

    def __len__(self):
        return len(self.entries)

    def _cache_path(self, mpg_path: str) -> Path:
        return self.cache_dir / f"{Path(mpg_path).stem}.pt"

    def _load_full(self, mpg_path: str) -> torch.Tensor:
        """加载/缓存整段视频。grayscale [N,H,W] / RGB [N,3,H,W] float32。"""
        if self.cache_dir is not None:
            cp = self._cache_path(mpg_path)
            if cp.exists():
                return torch.load(cp, weights_only=True)
            full = _read_full_video(mpg_path, self.resolution, self.in_channels)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            torch.save(full, tmp)
            tmp.replace(cp)
            return full
        return _read_full_video(mpg_path, self.resolution, self.in_channels)

    def _sample_indices(self, n_total: int):
        """决定要从全片中取哪 T 个 frame index。"""
        if n_total < self.T:
            # 短 clip：先取所有，末尾复读补齐
            return list(range(n_total)) + [n_total - 1] * (self.T - n_total)
        if self.temporal_jitter:
            stride = n_total / self.T
            start  = float(np.random.uniform(0, stride))
            idxs   = (np.arange(self.T) * stride + start).round().astype(int)
            return idxs.clip(0, n_total - 1).tolist()
        return np.linspace(0, n_total - 1, self.T).round().astype(int).tolist()

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        full = self._load_full(path)                              # gray [N,H,W] / RGB [N,3,H,W]
        idxs = self._sample_indices(full.shape[0])
        clip = full[idxs]                                         # gray [T,H,W] / RGB [T,3,H,W]
        # flatten 到 [T, F]，统一接口
        clip = clip.reshape(self.T, -1).contiguous()
        return clip, label


# ============================================================
# Smoke test
# ============================================================
if __name__ == "__main__":
    train_ds = UCF11ActionDataset("./data/UCF11", split="train",
                                  T=128, resolution=64, in_channels=3)
    test_ds  = UCF11ActionDataset("./data/UCF11", split="test",
                                  T=128, resolution=64, in_channels=3)

    print(f"\ntrain size: {len(train_ds)}")
    print(f"test  size: {len(test_ds)}")

    # 采样一致性检查
    print("\nReproducibility check:")
    np.random.seed(0); x1, _ = train_ds[0]
    np.random.seed(1); x2, _ = train_ds[0]
    print(f"  train[0] (seed=0) frame[0] mean = {x1[0].mean():.5f}")
    print(f"  train[0] (seed=1) frame[0] mean = {x2[0].mean():.5f}  (should differ - jitter)")
    xt1, _ = test_ds[0]
    xt2, _ = test_ds[0]
    print(f"  test[0]  twice    frame[0] mean = {xt1[0].mean():.5f} / {xt2[0].mean():.5f}  (should match)")

    x, y = train_ds[0]
    print(f"\nfirst sample:")
    print(f"  x.shape = {tuple(x.shape)}  (T={train_ds.T}, F={train_ds.in_channels}*{train_ds.resolution}*{train_ds.resolution} = {train_ds.in_channels*train_ds.resolution*train_ds.resolution})")
    print(f"  x.dtype = {x.dtype}")
    print(f"  x range = [{x.min():.3f}, {x.max():.3f}]")
    print(f"  y = {y} ({UCF11_CLASSES[y]})")
