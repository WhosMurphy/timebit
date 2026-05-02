"""
KTH Action Dataset loader for V2 video tests.

数据来源：https://www.csc.kth.se/cvap/actions/
6 类（walking/jogging/running/boxing/handwaving/handclapping） × 25 subjects × 4 scenarios = 600 AVI clips。

用法：
    from kth_dataset import download_kth, KTHActionDataset, KTH_CLASSES

    download_kth("./data/kth")    # 一次性下载（如果失败按 docstring 手动下）
    train_ds = KTHActionDataset("./data/kth", split="train", T=32, resolution=32)
    test_ds  = KTHActionDataset("./data/kth", split="test",  T=32, resolution=32)

split 按 subject 划分：1-20 训练 / 21-25 测试（标准做法，避免 subject 过拟合）。
首次访问每段 clip 会自动缓存解码结果到 <root>/cache/T{T}_R{res}/ 下，后续 epoch 直读。

如果自动下载失败：
    每个类的 zip 在 https://www.csc.kth.se/cvap/actions/<class>.zip
    手动放到 <root>/<class>.zip 即可，本脚本会跳过下载直接解压。
"""

import ssl
import sys
import urllib.error
import zipfile
from pathlib import Path
from typing import Tuple
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


KTH_CLASSES = ("walking", "jogging", "running",
               "boxing", "handwaving", "handclapping")
KTH_BASE_URL = "https://www.csc.kth.se/cvap/actions"


# ============================================================
# Download
# ============================================================
def _download_with_progress(url: str, dest: Path, timeout: int = 30):
    """下载 url -> dest，自带进度条；遇到 SSL 证书错误自动 fallback 到 unverified context。
    KTH 服务器的证书在某些 Windows Python 环境下不被信任，所以需要这条 fallback。
    """
    def open_url(ctx):
        return urlopen(url, context=ctx, timeout=timeout)

    try:
        response = open_url(ssl.create_default_context())
    except (urllib.error.URLError, ssl.SSLError) as e:
        if "CERTIFICATE_VERIFY_FAILED" in str(e):
            print(f"    [warn] SSL 证书验证失败，fallback 到 unverified context")
            response = open_url(ssl._create_unverified_context())
        else:
            raise

    with response:
        total = int(response.headers.get("Content-Length", 0))
        chunk_size = 1024 * 64
        downloaded = 0
        with open(dest, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100 / total
                    sys.stdout.write(
                        f"\r    {pct:5.1f}%  ({downloaded/1e6:.1f}/{total/1e6:.1f} MB)"
                    )
                    sys.stdout.flush()
        if total > 0:
            sys.stdout.write("\n")


def download_kth(root: str = "./data/kth"):
    """下载 + 解压全部 6 个类。已存在的跳过。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    for cls in KTH_CLASSES:
        cls_dir = root / cls
        if cls_dir.exists() and any(cls_dir.glob("*.avi")):
            print(f"  [skip] {cls}/  (已有 avi 文件)")
            continue

        zip_path = root / f"{cls}.zip"
        if not zip_path.exists():
            url = f"{KTH_BASE_URL}/{cls}.zip"
            print(f"  Downloading {url}")
            try:
                _download_with_progress(url, zip_path)
            except Exception as e:
                raise RuntimeError(
                    f"下载失败 {url}: {e}\n"
                    f"请手动下载该 zip 到 {zip_path}，然后重跑本脚本。"
                ) from e

        cls_dir.mkdir(exist_ok=True)
        print(f"  Extracting {zip_path.name} -> {cls_dir}/")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cls_dir)

    print(f"  All KTH classes ready under {root}")


# ============================================================
# Decode helpers
# ============================================================
def _parse_subject(filename: str) -> int:
    """从 'person12_walking_d1_uncomp.avi' 提取 subject id 12."""
    name = Path(filename).stem
    if not name.startswith("person"):
        raise ValueError(f"unexpected filename: {filename}")
    return int(name[6:8])


def _read_full_video(path: str, resolution: int) -> torch.Tensor:
    """整段读 avi → 灰度 → resize → [0,1] float32。
    返回 [N_total, H, W] torch tensor。
    """
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (resolution, resolution),
                           interpolation=cv2.INTER_AREA)
        frames.append(small)
    cap.release()
    if not frames:
        raise RuntimeError(f"empty / unreadable video: {path}")
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr)                                # [N_total, H, W]


# ============================================================
# Dataset
# ============================================================
class KTHActionDataset(Dataset):
    """KTH 6-class action recognition dataset.

    返回：
      x: torch.float32 [T, F]   F = resolution * resolution，flatten 灰度帧
      y: int                    标签 ∈ [0, 6)

    subject-based split:
      train = subjects 1..20
      test  = subjects 21..25

    缓存策略：
      把整段视频在目标分辨率下缓存到 <root>/cache/full_R{res}/{stem}.pt（[N_total,H,W] float32），
      __getitem__ 每次从缓存读全长 → 按 self.temporal_jitter 决定确定/随机采 T 帧。
      训练时 jitter=True 实现时间增强；测试时 jitter=False 保持评估可复现。
    """

    DEFAULT_TRAIN_SUBJECTS: Tuple[int, ...] = tuple(range(1, 21))
    DEFAULT_TEST_SUBJECTS:  Tuple[int, ...] = tuple(range(21, 26))

    def __init__(self,
                 root: str = "./data/kth",
                 split: str = "train",
                 T: int = 32,
                 resolution: int = 32,
                 temporal_jitter: "bool | None" = None,
                 use_cache: bool = True,
                 train_subjects: Tuple[int, ...] = DEFAULT_TRAIN_SUBJECTS,
                 test_subjects: Tuple[int, ...]  = DEFAULT_TEST_SUBJECTS):
        self.root = Path(root)
        self.split = split
        self.T = T
        self.resolution = resolution
        # 默认行为：训练 jitter，测试 deterministic
        self.temporal_jitter = (split == "train") if temporal_jitter is None else temporal_jitter

        self.use_cache = use_cache
        # 全片缓存（与 T 解耦，跨不同 T 的实验可复用）
        self.cache_dir = (self.root / "cache" / f"full_R{resolution}"
                          if use_cache else None)

        if split == "train":
            subjects = set(train_subjects)
        elif split == "test":
            subjects = set(test_subjects)
        else:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        self.entries = []   # list of (avi_path, label_int)
        for label, cls in enumerate(KTH_CLASSES):
            cls_dir = self.root / cls
            if not cls_dir.exists():
                raise RuntimeError(
                    f"missing class dir: {cls_dir}. 先调用 download_kth({root!r})."
                )
            for avi in sorted(cls_dir.glob("*.avi")):
                try:
                    sid = _parse_subject(avi.name)
                except ValueError:
                    continue
                if sid in subjects:
                    self.entries.append((str(avi), label))

        if not self.entries:
            raise RuntimeError(f"no clips found for split={split}")

        per_class = [0] * len(KTH_CLASSES)
        for _, lbl in self.entries:
            per_class[lbl] += 1
        print(f"  KTH {split}: {len(self.entries)} clips  "
              f"jitter={self.temporal_jitter}  "
              f"per-class={dict(zip(KTH_CLASSES, per_class))}")

    def __len__(self):
        return len(self.entries)

    def _cache_path(self, avi_path: str) -> Path:
        return self.cache_dir / f"{Path(avi_path).stem}.pt"

    def _load_full(self, avi_path: str) -> torch.Tensor:
        """加载/缓存整段视频，[N_total, H, W] float32。"""
        if self.cache_dir is not None:
            cp = self._cache_path(avi_path)
            if cp.exists():
                return torch.load(cp, weights_only=True)
            full = _read_full_video(avi_path, self.resolution)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            torch.save(full, tmp)
            tmp.replace(cp)
            return full
        return _read_full_video(avi_path, self.resolution)

    def _sample_indices(self, n_total: int):
        """决定要从全片中取哪 T 个 frame index。"""
        if n_total < self.T:
            # 短视频：先取所有，末尾复读补齐
            return list(range(n_total)) + [n_total - 1] * (self.T - n_total)
        if self.temporal_jitter:
            # 随机起始 + 等间距：保留时序结构，给训练加增强
            stride = n_total / self.T
            start  = float(np.random.uniform(0, stride))
            idxs   = (np.arange(self.T) * stride + start).round().astype(int)
            return idxs.clip(0, n_total - 1).tolist()
        # 测试：确定性 linspace
        return np.linspace(0, n_total - 1, self.T).round().astype(int).tolist()

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        full = self._load_full(path)                          # [N_total, H, W]
        idxs = self._sample_indices(full.shape[0])
        clip = full[idxs]                                     # [T, H, W]
        clip = clip.reshape(self.T, -1).contiguous()          # [T, F]
        return clip, label


# ============================================================
# Smoke test
# ============================================================
if __name__ == "__main__":
    download_kth("./data/kth")

    train_ds = KTHActionDataset("./data/kth", split="train", T=32, resolution=32)
    test_ds  = KTHActionDataset("./data/kth", split="test",  T=32, resolution=32)

    print(f"\ntrain size: {len(train_ds)}")
    print(f"test  size: {len(test_ds)}")

    # 同一个 idx 取两次：训练集应给出不同帧（jitter），测试集相同
    print("\nReproducibility check:")
    np.random.seed(0); x1, _ = train_ds[0]
    np.random.seed(1); x2, _ = train_ds[0]
    print(f"  train[0] (seed=0) frame[0] mean = {x1[0].mean():.5f}")
    print(f"  train[0] (seed=1) frame[0] mean = {x2[0].mean():.5f}  (should differ — jitter)")

    xt1, _ = test_ds[0]
    xt2, _ = test_ds[0]
    print(f"  test[0]  twice    frame[0] mean = {xt1[0].mean():.5f} / {xt2[0].mean():.5f}  (should match)")

    x, y = train_ds[0]
    print(f"\nfirst sample:")
    print(f"  x.shape = {x.shape}  (T={train_ds.T}, F={train_ds.resolution**2})")
    print(f"  x.dtype = {x.dtype}")
    print(f"  x range = [{x.min():.3f}, {x.max():.3f}]")
    print(f"  y = {y} ({KTH_CLASSES[y]})")
