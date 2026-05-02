"""
HMDB51 Dataset loader for V2 video tests.

数据来源：用户已手动准备好放在 `data/HMDB51/`。
51 类 × 平均 ~130 clips ≈ **6,766 个 clip 文件夹**（每 clip = 一组 .jpg 帧）。
每帧 320×240 RGB，~70-100 帧 / clip @ ~30fps。

目录结构（与 UCF11/UCF101 不同，HMDB51 是 *frame folders* 不是 .avi）：
    data/HMDB51/
    ├── brush_hair/
    │   ├── April_09_brush_hair_u_nm_np1_ba_goo_0/
    │   │   ├── 10000.jpg
    │   │   ├── 10001.jpg
    │   │   └── ...
    │   ├── Aussie_Brunette_Brushing_Hair_II_brush_hair_u_nm_np1_ba_goo_4/
    │   └── ...
    ├── cartwheel/
    └── ... (51 classes total)

split 按 source video 切分（同 UCF11 / UCF101 防泄漏原则）：
- 一个 source video（命名前缀）可能切出多个 clip，必须**整 source 进同一 split**
- 70% sources → train, 30% sources → test (per class, 排序后取前 N)
- 不使用官方 3-fold split 文件（用户未下载 testTrainMulti_7030_splits/）

source 提取规则：
  对一 clip 名 'April_09_brush_hair_u_nm_np1_ba_goo_0'，
  class = 'brush_hair'，
  source = clip_name.split(f'_{class}_')[0] = 'April_09'

缓存策略：参考 UCF101 (uint8 缓存):
- 每 clip 整段读 → resize → uint8 stack → torch.save
- ~6,766 clips × 64×64×3×80 ≈ 7-8 GB on disk (合理)
- 加载时 .float() / 255.0 → [0, 1]

缓存路径：data/HMDB51/cache/full_R{res}_{ch}_uint8/<class>/<clip_dirname>.pt
"""

from pathlib import Path
from typing import Tuple, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


_NON_CLASS_DIRS = {"cache", "__pycache__", "splits", "testTrainMulti_7030_splits"}


def _scan_classes(root: Path) -> Tuple[str, ...]:
    if not root.exists():
        return ()
    return tuple(sorted([
        d.name for d in root.iterdir()
        if d.is_dir() and d.name not in _NON_CLASS_DIRS
        and not d.name.startswith(".")
    ]))


HMDB51_ROOT = Path("./data/HMDB51")
HMDB51_CLASSES = _scan_classes(HMDB51_ROOT)


# ============================================================
# Helpers
# ============================================================
def _parse_source(clip_dirname: str, class_name: str) -> str:
    """从 clip 文件夹名提取 source 视频前缀（用于 source-independent split）。

    例: clip='April_09_brush_hair_u_nm_np1_ba_goo_0', class='brush_hair'
        → source='April_09'
    回退：如果 class 名不在 clip 名中，整个 clipname 作为独立 source（保守）。
    """
    sep = f"_{class_name}_"
    if sep in clip_dirname:
        return clip_dirname.split(sep, 1)[0]
    return clip_dirname


def _read_clip_frames_uint8(clip_dir: Path, resolution: int,
                            in_channels: int = 3) -> torch.Tensor:
    """读 clip 文件夹内所有 jpg → resize → uint8 stack。

    返回：
      grayscale (in_channels=1)  → [N_total, H, W]   uint8
      RGB       (in_channels=3)  → [N_total, 3, H, W] uint8
    """
    if in_channels not in (1, 3):
        raise ValueError(f"in_channels must be 1 or 3, got {in_channels}")

    jpgs = sorted(clip_dir.glob("*.jpg"))
    if not jpgs:
        raise RuntimeError(f"no jpg frames in {clip_dir}")

    frames = []
    for jp in jpgs:
        frame = cv2.imread(str(jp), cv2.IMREAD_COLOR)  # BGR
        if frame is None:
            continue
        if in_channels == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small = cv2.resize(frame, (resolution, resolution),
                           interpolation=cv2.INTER_AREA)
        frames.append(small)

    if not frames:
        raise RuntimeError(f"all frames unreadable in {clip_dir}")

    arr = np.stack(frames, axis=0)
    if in_channels == 3:
        arr = np.transpose(arr, (0, 3, 1, 2)).copy()
    return torch.from_numpy(arr)


# ============================================================
# Dataset
# ============================================================
class HMDB51ActionDataset(Dataset):
    """HMDB51 51-class action recognition dataset (frame folder format).

    返回：
      x: torch.float32 [T, F]   F = in_channels * resolution * resolution
                                RGB 64×64 → F = 12288；下游模型自行 reshape
      y: int                     类别标签 ∈ [0, 51)

    source-based split:
      train 占 70% sources / class，test 30%（按 source 名排序后切）
      同一 source 的所有 clip 进同一 split → 防泄漏
    """

    DEFAULT_TRAIN_FRAC: float = 0.7

    def __init__(self,
                 root: str = "./data/HMDB51",
                 split: str = "train",
                 T: int = 64,
                 resolution: int = 64,
                 in_channels: int = 3,
                 temporal_jitter: "bool | None" = None,
                 use_cache: bool = True,
                 train_frac: float = DEFAULT_TRAIN_FRAC,
                 split_seed: int = 0):
        self.root = Path(root)
        self.split = split
        self.T = T
        self.resolution = resolution
        self.in_channels = in_channels
        self.temporal_jitter = (split == "train") if temporal_jitter is None else temporal_jitter
        self.train_frac = train_frac
        self.split_seed = split_seed

        self.use_cache = use_cache
        ch_tag = "RGB" if in_channels == 3 else "gray"
        self.cache_dir = (self.root / "cache" / f"full_R{resolution}_{ch_tag}_uint8"
                          if use_cache else None)

        self.classes = _scan_classes(self.root)
        if len(self.classes) != 51:
            print(f"  [warn] HMDB51 expects 51 classes, found {len(self.classes)}")
        self.class_to_label = {c: i for i, c in enumerate(self.classes)}

        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        # walk: data/HMDB51/<class>/<clip_dir>/*.jpg
        # group clips by source per class, sort sources, take first 70% → train
        self.entries: List[Tuple[str, int]] = []
        rng = np.random.RandomState(split_seed)
        for cls in self.classes:
            label = self.class_to_label[cls]
            cls_dir = self.root / cls
            clip_dirs = [d for d in cls_dir.iterdir() if d.is_dir()]
            if not clip_dirs:
                continue

            # source-based grouping
            source_to_clips: dict = {}
            for cd in clip_dirs:
                src = _parse_source(cd.name, cls)
                source_to_clips.setdefault(src, []).append(cd)

            sources_sorted = sorted(source_to_clips.keys())
            # deterministic shuffle so train/test mix isn't alphabetical bias
            rng2 = np.random.RandomState(split_seed + label)
            rng2.shuffle(sources_sorted)

            n_train = max(1, int(len(sources_sorted) * train_frac))
            train_sources = set(sources_sorted[:n_train])
            test_sources  = set(sources_sorted[n_train:])
            chosen = train_sources if split == "train" else test_sources

            for src in chosen:
                for cd in source_to_clips[src]:
                    self.entries.append((str(cd), label))

        if not self.entries:
            raise RuntimeError(f"no clips found for split={split}")

        print(f"  HMDB51 {split}: {len(self.entries)} clips  "
              f"jitter={self.temporal_jitter}  channels={in_channels}  "
              f"classes={len(self.classes)}  train_frac={train_frac}")

    def __len__(self):
        return len(self.entries)

    def _cache_path(self, clip_dir: str) -> Path:
        p = Path(clip_dir)
        cls = p.parent.name
        return self.cache_dir / cls / f"{p.name}.pt"

    def _load_full(self, clip_dir: str) -> torch.Tensor:
        if self.cache_dir is not None:
            cp = self._cache_path(clip_dir)
            if cp.exists():
                return torch.load(cp, weights_only=True)
            full = _read_clip_frames_uint8(Path(clip_dir), self.resolution, self.in_channels)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(full, cp)
            return full
        return _read_clip_frames_uint8(Path(clip_dir), self.resolution, self.in_channels)

    def _sample_indices(self, n_total: int) -> torch.Tensor:
        """采样 T 个帧索引。短 clip 复读最后一帧补齐；长 clip 等距 + 可选 jitter。"""
        T = self.T
        if n_total <= T:
            idxs = list(range(n_total)) + [n_total - 1] * (T - n_total)
            return torch.tensor(idxs, dtype=torch.long)

        if self.temporal_jitter:
            max_start = n_total - T
            start = int(np.random.randint(0, max_start + 1))
            idxs = torch.linspace(start, start + T - 1, T).round().long()
            return idxs.clamp(0, n_total - 1)
        else:
            idxs = torch.linspace(0, n_total - 1, T).round().long()
            return idxs

    def __getitem__(self, i: int):
        clip_dir, label = self.entries[i]
        full = self._load_full(clip_dir)            # uint8, [N, 3, H, W] or [N, H, W]
        N = full.shape[0]
        idxs = self._sample_indices(N)
        clip = full[idxs].float() / 255.0           # → float32 [0, 1]
        # flatten to [T, F]
        if self.in_channels == 1:
            clip = clip.unsqueeze(1)                # [T, 1, H, W]
        # clip is [T, C, H, W], flatten last 3 dims
        T, C, H, W = clip.shape
        return clip.reshape(T, C * H * W), label
