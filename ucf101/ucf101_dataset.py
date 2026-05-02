"""
UCF101 Dataset loader for V2 video tests.

数据来源：用户已手动准备好放在 `data/UCF-101/`（注意：连字符）。
101 类 × 25 group × 多 clip = **13,320 个 .avi 文件**（vs UCF11 1600）。
RGB 320×240，混合 fps（25 / 30），每段 ~100-300 帧。

目录结构：
    data/UCF-101/
    ├── ApplyEyeMakeup/
    │   ├── v_ApplyEyeMakeup_g01_c01.avi
    │   ├── v_ApplyEyeMakeup_g01_c02.avi
    │   └── ...
    ├── ApplyLipstick/
    └── ... (101 classes total)

split 按 group 切分（同 UCF11 防泄漏原则）：
- train = groups 1-20  (~80%, ~10,656 clips)
- test  = groups 21-25 (~20%,  ~2,664 clips)

**缓存策略与 UCF11 不同**：
- UCF11 用 float32 缓存（8GB），可接受
- UCF101 13,320 clips × float32 RGB 64×64 ≈ 65GB → **磁盘吃不消**
- 改用 **torch.uint8 缓存（4× 缩）≈ 16-20GB**
- 加载时 `clip.float() / 255.0` 还原到 [0, 1]

缓存按 class 分子目录避免单目录 13K 文件 I/O 慢：
    data/UCF-101/cache/full_R64_RGB_uint8/<class>/<stem>.pt
"""

import re
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# 动态扫描类别（按字母序，下标稳定）。排除 cache/ 和 hidden dir 等非类目录。
_NON_CLASS_DIRS = {"cache", "__pycache__"}

def _scan_classes(root: Path) -> Tuple[str, ...]:
    if not root.exists():
        return ()
    return tuple(sorted([
        d.name for d in root.iterdir()
        if d.is_dir() and d.name not in _NON_CLASS_DIRS
        and not d.name.startswith(".")
    ]))


UCF101_ROOT = Path("./data/UCF-101")
UCF101_CLASSES = _scan_classes(UCF101_ROOT)

_GROUP_RE = re.compile(r"_g(\d{2})_")


# ============================================================
# Decode helpers
# ============================================================
def _parse_group(avi_path: str) -> int:
    """从 'v_ApplyEyeMakeup_g05_c02.avi' 提取 group id 5。"""
    name = Path(avi_path).name
    m = _GROUP_RE.search(name)
    if not m:
        raise ValueError(f"unexpected filename (no _g<NN>_): {avi_path}")
    return int(m.group(1))


def _read_full_video_uint8(path: str, resolution: int, in_channels: int = 3) -> torch.Tensor:
    """整段读 avi → resize → uint8（不做 [0,1] 归一化，留给 __getitem__）。

    返回：
      grayscale (in_channels=1)  → [N_total, H, W]   uint8
      RGB       (in_channels=3)  → [N_total, 3, H, W] uint8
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
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else \
                    cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        small = cv2.resize(frame, (resolution, resolution),
                           interpolation=cv2.INTER_AREA)
        frames.append(small)
    cap.release()

    if not frames:
        raise RuntimeError(f"empty / unreadable video: {path}")

    arr = np.stack(frames, axis=0)                              # uint8
    if in_channels == 3:
        arr = np.transpose(arr, (0, 3, 1, 2)).copy()            # [N, 3, H, W]
    return torch.from_numpy(arr)                                # uint8


# ============================================================
# Dataset
# ============================================================
class UCF101ActionDataset(Dataset):
    """UCF101 101-class action recognition dataset.

    返回：
      x: torch.float32 [T, F]   F = in_channels * resolution * resolution
                                RGB 64×64 → F = 12288；下游模型自行 reshape
      y: int                     类别标签 ∈ [0, 101)

    group-based split:
      train_groups = (1..20)
      test_groups  = (21..25)

    缓存：uint8 整段视频，<root>/cache/full_R{res}_{ch}_uint8/<class>/<stem>.pt
    __getitem__ 把 uint8 → float32 / 255 还原到 [0, 1]。
    """

    DEFAULT_TRAIN_GROUPS: Tuple[int, ...] = tuple(range(1, 21))    # 1..20
    DEFAULT_TEST_GROUPS:  Tuple[int, ...] = tuple(range(21, 26))   # 21..25

    def __init__(self,
                 root: str = "./data/UCF-101",
                 split: str = "train",
                 T: int = 64,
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
        self.cache_dir = (self.root / "cache" / f"full_R{resolution}_{ch_tag}_uint8"
                          if use_cache else None)

        # 动态拿类列表（避免硬编码 typo）
        self.classes = _scan_classes(self.root)
        if len(self.classes) != 101:
            print(f"  [warn] UCF101 expects 101 classes, found {len(self.classes)}")
        self.class_to_label = {c: i for i, c in enumerate(self.classes)}

        if split == "train":
            groups = set(train_groups)
        elif split == "test":
            groups = set(test_groups)
        else:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        # walk: data/UCF-101/<class>/v_<class>_g<NN>_c<NN>.avi
        self.entries = []
        for cls in self.classes:
            label = self.class_to_label[cls]
            cls_dir = self.root / cls
            for avi in sorted(cls_dir.glob("*.avi")):
                try:
                    gid = _parse_group(avi.name)
                except ValueError:
                    continue
                if gid in groups:
                    self.entries.append((str(avi), label))

        if not self.entries:
            raise RuntimeError(f"no clips found for split={split}")

        print(f"  UCF101 {split}: {len(self.entries)} clips  "
              f"jitter={self.temporal_jitter}  channels={in_channels}  "
              f"classes={len(self.classes)}")

    def __len__(self):
        return len(self.entries)

    def _cache_path(self, avi_path: str) -> Path:
        # 按 class 分子目录避免一目录 13K 文件
        p = Path(avi_path)
        cls = p.parent.name             # e.g. 'ApplyEyeMakeup'
        return self.cache_dir / cls / f"{p.stem}.pt"

    def _load_full(self, avi_path: str) -> torch.Tensor:
        """加载/缓存整段视频。返回 uint8 [N, 3, H, W] 或 [N, H, W]。"""
        if self.cache_dir is not None:
            cp = self._cache_path(avi_path)
            if cp.exists():
                return torch.load(cp, weights_only=True)
            full = _read_full_video_uint8(avi_path, self.resolution, self.in_channels)
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            torch.save(full, tmp)
            tmp.replace(cp)
            return full
        return _read_full_video_uint8(avi_path, self.resolution, self.in_channels)

    def _sample_indices(self, n_total: int):
        """决定要从全片中取哪 T 个 frame index。"""
        if n_total < self.T:
            return list(range(n_total)) + [n_total - 1] * (self.T - n_total)
        if self.temporal_jitter:
            stride = n_total / self.T
            start  = float(np.random.uniform(0, stride))
            idxs   = (np.arange(self.T) * stride + start).round().astype(int)
            return idxs.clip(0, n_total - 1).tolist()
        return np.linspace(0, n_total - 1, self.T).round().astype(int).tolist()

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        full_uint8 = self._load_full(path)                       # uint8 [N, 3, H, W]
        idxs = self._sample_indices(full_uint8.shape[0])
        clip_uint8 = full_uint8[idxs]                            # uint8 [T, 3, H, W]
        # uint8 → float32 [0, 1]
        clip = clip_uint8.float().div_(255.0)                    # [T, 3, H, W] float32
        clip = clip.reshape(self.T, -1).contiguous()             # [T, F]
        return clip, label


# ============================================================
# Smoke test
# ============================================================
if __name__ == "__main__":
    print(f"Found {len(UCF101_CLASSES)} classes")
    print(f"First 3: {UCF101_CLASSES[:3]}")
    print(f"Last 3:  {UCF101_CLASSES[-3:]}")
    print()

    train_ds = UCF101ActionDataset("./data/UCF-101", split="train",
                                   T=64, resolution=64, in_channels=3)
    test_ds  = UCF101ActionDataset("./data/UCF-101", split="test",
                                   T=64, resolution=64, in_channels=3)

    print(f"\ntrain size: {len(train_ds)}")
    print(f"test  size: {len(test_ds)}")
    print(f"sum:        {len(train_ds) + len(test_ds)}  (max ~13,320)")

    print("\nReproducibility check:")
    np.random.seed(0); x1, _ = train_ds[0]
    np.random.seed(1); x2, _ = train_ds[0]
    print(f"  train[0] (seed=0) frame[0] mean = {x1[0].mean():.5f}")
    print(f"  train[0] (seed=1) frame[0] mean = {x2[0].mean():.5f}  (should differ - jitter)")
    xt1, _ = test_ds[0]; xt2, _ = test_ds[0]
    print(f"  test[0]  twice    frame[0] mean = {xt1[0].mean():.5f} / {xt2[0].mean():.5f}  (should match)")

    x, y = train_ds[0]
    print(f"\nfirst sample:")
    print(f"  x.shape = {tuple(x.shape)}")
    print(f"  x.dtype = {x.dtype}  range [{x.min():.3f}, {x.max():.3f}]")
    print(f"  y = {y} ({UCF101_CLASSES[y]})")

    # 缓存大小评估
    cache_dir = Path("./data/UCF-101/cache/full_R64_RGB_uint8")
    if cache_dir.exists():
        n_cached = sum(1 for _ in cache_dir.rglob("*.pt"))
        if n_cached > 0:
            sample = next(cache_dir.rglob("*.pt"))
            avg_kb = sample.stat().st_size / 1024
            print(f"\ncache so far: {n_cached} files, sample {avg_kb:.0f} KB each")
            print(f"estimated full cache: {avg_kb * 13320 / 1024 / 1024:.1f} GB")
