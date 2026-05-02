"""
V2 Video-ready building block: TimeBitConfig + TriggeredTimeBitLinear
=====================================================================
冻结的视频任务接口。只含 building block，不含训练循环——把模型/数据集留给
上层调用方决定。

两个预设（在文件顶部，调试时直接改 / 调用时直接传）：
  - CONFIG_STAGE1       : Sequential MNIST sanity，dur=(1,5,15) refr=(0,2,5)
  - CONFIG_VIDEO_30FPS  : 视频任务默认，30fps，dur=(1,6,30) refr=(0,3,10)

用法：
    from timebit_model_video import TimeBitConfig, CONFIG_VIDEO_30FPS, TriggeredTimeBitLinear

    layer = TriggeredTimeBitLinear(in_features=64, out_features=128,
                                   time_config=CONFIG_VIDEO_30FPS)
    state = layer.init_state(batch_size=8, device='cpu')
    out, state = layer(x, state, collect_stats=True)

如果 fps 不是 30，用 from_ms 自动按毫秒换算：
    cfg = TimeBitConfig.from_ms(fps=60)
"""

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# TimeBitConfig
# ============================================================
@dataclass(frozen=True)
class TimeBitConfig:
    """frame-based time constants. ms 等价值由 summary() 派生。

    durations / refractories 都按 (instant, short, long) 顺序排列。
    """
    fps: int = 30
    durations:    Tuple[int, int, int] = (1, 6, 30)
    refractories: Tuple[int, int, int] = (0, 3, 10)
    trigger_threshold: float = 0.1
    ste_k: float = 1.0

    def __post_init__(self):
        if len(self.durations) != 3:
            raise ValueError("durations must have 3 entries (instant/short/long)")
        if len(self.refractories) != 3:
            raise ValueError("refractories must have 3 entries (instant/short/long)")
        if any(d < 1 for d in self.durations):
            raise ValueError("durations must be >= 1 frame")
        if any(r < 0 for r in self.refractories):
            raise ValueError("refractories must be >= 0 frames")

    @classmethod
    def from_ms(cls,
                fps: int = 30,
                durations_ms:    Tuple[int, int, int] = (33, 200, 1000),
                refractories_ms: Tuple[int, int, int] = (0, 100, 333),
                trigger_threshold: float = 0.1,
                ste_k: float = 1.0) -> "TimeBitConfig":
        """按毫秒指定时间常数，自动按 fps 换算成帧。
        改 fps 不改物理时间——这是把 30fps 配置移植到 60fps 的标准做法。
        """
        durations    = tuple(max(1, round(d * fps / 1000)) for d in durations_ms)
        refractories = tuple(round(r * fps / 1000) for r in refractories_ms)
        return cls(
            fps=fps,
            durations=durations,
            refractories=refractories,
            trigger_threshold=trigger_threshold,
            ste_k=ste_k,
        )

    def summary(self) -> str:
        names = ('instant', 'short', 'long')
        lines = [f"TimeBitConfig @ {self.fps} fps:"]
        for i, name in enumerate(names):
            d_f, r_f = self.durations[i], self.refractories[i]
            d_ms = d_f * 1000 // self.fps
            r_ms = r_f * 1000 // self.fps
            cycle = d_f + r_f
            duty = d_f / cycle * 100 if cycle > 0 else 100.0
            lines.append(
                f"  {name:>7}: dur={d_f:>3}f ({d_ms:>5}ms)  "
                f"refr={r_f:>3}f ({r_ms:>5}ms)  "
                f"cycle={cycle:>3}f  duty={duty:.0f}%"
            )
        lines.append(
            f"  trigger_threshold={self.trigger_threshold}  ste_k={self.ste_k}"
        )
        return "\n".join(lines)


# ============================================================
# Presets
# ============================================================
CONFIG_STAGE1 = TimeBitConfig(
    fps=28,
    durations=(1, 5, 15),
    refractories=(0, 2, 5),
    trigger_threshold=0.1,
    ste_k=1.0,
)

CONFIG_VIDEO_30FPS = TimeBitConfig(
    fps=30,
    durations=(1, 6, 30),
    refractories=(0, 3, 10),
    trigger_threshold=0.1,
    ste_k=1.0,
)

# KTH 25fps 专用：long_cycle=20f < T=32f，让 long 档能完整进出 refractory。
CONFIG_KTH_25FPS = TimeBitConfig(
    fps=25,
    durations=(1, 5, 15),
    refractories=(0, 2, 5),
    trigger_threshold=0.1,
    ste_k=1.0,
)


# ============================================================
# Binarize STE (1.58-bit weight quantization)
# ============================================================
class BinarizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        scale = x.abs().mean()
        return torch.round(x / (scale + 1e-8)).clamp(-1, 1) * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


# ============================================================
# 1.58-bit primitives — Linear & Conv2d
# ============================================================
class BitLinear(nn.Module):
    """nn.Linear with 1.58-bit weight quantization via BinarizeSTE."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias   = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        w_q = BinarizeSTE.apply(self.weight)
        return F.linear(x, w_q, self.bias)


class BitConv2d(nn.Module):
    """nn.Conv2d with 1.58-bit weight quantization via BinarizeSTE.
    Bias 仍 FP32（参数量小可忽略），forward 用量化权重做卷积。
    """
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, padding: int = 1, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.padding = padding

    def forward(self, x):
        w_q = BinarizeSTE.apply(self.weight)
        return F.conv2d(x, w_q, self.bias, padding=self.padding)


# ============================================================
# TriggeredTimeBitLinear (per-weight learnable time_bit)
# ============================================================
class TriggeredTimeBitLinear(nn.Module):
    """time_bit ∈ {instant, short, long}（argmax + STE 学）。

    state ∈ [-refractory_per_w, +duration_per_w]：
      state > 0 : active   （effective_w = w_quantized * active_mask 起作用）
      state == 0: idle / can trigger
      state <  0: refractory（不应期，期内 trigger 被忽略）

    Sharing scheme：
      'per_weight' (默认)：每个权重 W[i,j] 独立选档，time_logits [out, in, 3]
      'per_neuron'       ：每个 output neuron 选档（同一 neuron 所有突触同档），
                           time_logits [out, 3]——对应"细胞类型身份"，参数量 ↓ 100×

    Learnable trigger threshold：
      learnable_threshold=False (默认)：用 time_config.trigger_threshold 标量
      learnable_threshold=True ：per-output-neuron 可学阈值（postsynaptic 阈值），
                                 通过 STE 反向，clamp [0.01, 0.5] 防失效

    每次 forward 用上层传入的 state，返回更新后的 state。每个 batch 开始
    用 init_state() 拿一份零初值。
    """
    TIER_NAMES = ('instant', 'short', 'long')

    def __init__(self, in_features: int, out_features: int,
                 time_config: TimeBitConfig,
                 share_scheme: str = "per_weight",
                 learnable_threshold: bool = False):
        super().__init__()
        if share_scheme not in ("per_weight", "per_neuron"):
            raise ValueError(f"share_scheme must be 'per_weight' or 'per_neuron', got {share_scheme}")
        self.in_features = in_features
        self.out_features = out_features
        self.time_config = time_config
        self.share_scheme = share_scheme
        self.learnable_threshold = learnable_threshold
        self.ste_k = time_config.ste_k

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias   = nn.Parameter(torch.zeros(out_features))

        if share_scheme == "per_weight":
            self.time_logits = nn.Parameter(
                torch.randn(out_features, in_features, 3) * 0.1
            )
        else:  # per_neuron
            self.time_logits = nn.Parameter(
                torch.randn(out_features, 3) * 0.1
            )

        # Trigger threshold：scalar 或 per-output-neuron 可学
        if learnable_threshold:
            init_val = float(time_config.trigger_threshold)
            self.trigger_threshold = nn.Parameter(
                torch.full((out_features,), init_val)
            )
        else:
            self.trigger_threshold = time_config.trigger_threshold  # plain scalar

        self.register_buffer(
            'duration_options',
            torch.tensor(time_config.durations, dtype=torch.float32)
        )
        self.register_buffer(
            'refractory_options',
            torch.tensor(time_config.refractories, dtype=torch.float32)
        )

        # Stats accumulators as GPU buffer tensors (no .item() inside forward).
        # See `.reset_stats()` and `get_tier_active_fractions()` for usage.
        self.register_buffer('_total_triggers_buf', torch.tensor(0.0))
        self.register_buffer('_total_active_buf',   torch.tensor(0.0))
        self.register_buffer('_total_calls_buf',    torch.tensor(0.0))
        self.register_buffer('_tier_active_buf',    torch.zeros(3))
        self.register_buffer('_tier_call_buf',      torch.zeros(3))

    # ---- stats ----
    def reset_stats(self):
        # Use .zero_() so buffers stay on their current device (GPU after .cuda()).
        self._total_triggers_buf.zero_()
        self._total_active_buf.zero_()
        self._total_calls_buf.zero_()
        self._tier_active_buf.zero_()
        self._tier_call_buf.zero_()

    # Backward-compat: external code that reads layer.total_triggers /
    # .total_active_count / .total_calls keeps working. Reads .item() — only
    # called outside compiled forward.
    @property
    def total_triggers(self) -> float:
        return self._total_triggers_buf.item()
    @property
    def total_active_count(self) -> float:
        return self._total_active_buf.item()
    @property
    def total_calls(self) -> int:
        return int(self._total_calls_buf.item())

    def init_state(self, batch_size: int, device) -> torch.Tensor:
        return torch.zeros(
            batch_size, self.out_features, self.in_features, device=device
        )

    # ---- STE on time_logits ----
    def get_time_mask(self) -> torch.Tensor:
        soft = F.softmax(self.time_logits, dim=-1)
        idx  = self.time_logits.argmax(dim=-1)
        hard = F.one_hot(idx, num_classes=3).float()
        return hard + soft - soft.detach()

    def forward(self, x: torch.Tensor, state: torch.Tensor,
                trigger_signal: "torch.Tensor | None" = None,
                collect_stats: bool = False,
                w_cache: "torch.Tensor | None" = None,
                dur_cache: "torch.Tensor | None" = None,
                refr_cache: "torch.Tensor | None" = None):
        """
        x:              [B, in]   — 实际参与 matmul 的内容（像素值或上层激活）
        state:          [B, out, in]
        trigger_signal: [B, in]   — 用来判定 trigger 的信号（默认 None = 用 x 本身）
                                    视频任务可传入帧差 (x_t - x_{t-1}) 作为 event signal
        w_cache, dur_cache, refr_cache: 可选缓存（Tier 1 提速）。caller 在 T-loop
                                    外预算后传入，每个 timestep 不必重新 binarize /
                                    重算 duration / refractory。
                                    None 时退回旧路径，数值与旧实现一致。
        """
        # (0) 1.58-bit quantize（缓存时跳过 T 次重复）
        w_quantized = w_cache if w_cache is not None else BinarizeSTE.apply(self.weight)

        # (1) duration / refractory（前向硬选，反向 softmax 梯度）
        # per_weight: time_mask [out, in, 3] → duration_per_w [out, in]
        # per_neuron: time_mask [out, 3]     → duration_per_n [out]
        if dur_cache is not None and refr_cache is not None:
            duration_   = dur_cache
            refractory_ = refr_cache
        else:
            time_mask   = self.get_time_mask()
            duration_   = (time_mask * self.duration_options).sum(-1)
            refractory_ = (time_mask * self.refractory_options).sum(-1)

        # 准备 broadcast 到 [B, out, in] 形状
        if self.share_scheme == "per_weight":
            dur_bcast = duration_.unsqueeze(0).expand_as(state)               # [B, out, in]
            refr_bcast = refractory_.unsqueeze(0).expand_as(state)
        else:  # per_neuron: shape [out] → [1, out, 1] → broadcast
            dur_bcast = duration_.unsqueeze(0).unsqueeze(-1).expand_as(state)
            refr_bcast = refractory_.unsqueeze(0).unsqueeze(-1).expand_as(state)

        # (2) trigger + 不应期
        trig_src = x if trigger_signal is None else trigger_signal            # [B, in]

        if self.learnable_threshold:
            # per-neuron 可学阈值，clamp 到 [0.01, 0.5] 防失效
            thresh = self.trigger_threshold.clamp(0.01, 0.5)                  # [out]
            # 直接计算 [B, out, in] 形状的 triggered，让阈值参与 broadcast
            diff = trig_src.abs().unsqueeze(1) - thresh.unsqueeze(0).unsqueeze(-1)  # [B, out, in]
            hard_trig = (diff > 0).float()
            soft_trig = torch.sigmoid(10.0 * diff)
            triggered = hard_trig + soft_trig - soft_trig.detach()           # STE
        else:
            triggered = (trig_src.abs() > self.trigger_threshold).float()    # [B, in]
            triggered = triggered.unsqueeze(1).expand(-1, self.out_features, -1)

        can_trigger = (state == 0).float()                                   # [B, out, in]
        new_trigger = triggered * can_trigger

        # (3) state machine（dur_bcast / refr_bcast 已 broadcast 到 [B, out, in]）
        next_state = torch.where(
            state > 1, state - 1.0,
            torch.where(
                state == 1,
                -refr_bcast,
                torch.where(state < 0, state + 1.0, state)
            )
        )
        # 用乘法形式代替 torch.where，让 new_trigger 作为可微 mask 直接进入值。
        # 当 new_trigger ∈ {0, 1} 时与 torch.where 等价，但 backward 梯度能流到 threshold。
        new_state = new_trigger * dur_bcast + (1.0 - new_trigger) * next_state

        # (4) STE-softened active_mask（让 time_logits 拿到梯度）
        hard = (new_state > 0).float()
        soft = torch.sigmoid(self.ste_k * new_state)
        active_mask = hard + soft - soft.detach()

        # (5) 输出
        effective_w = w_quantized.unsqueeze(0) * active_mask                   # [B, out, in]
        output = torch.bmm(effective_w, x.unsqueeze(-1)).squeeze(-1) + self.bias

        # (6) stats（用硬门计数）— 全 tensor 累积到 GPU buffer，无 .item() 调用
        # 这让 forward 在 torch.compile 任意 mode 下都数值正确
        # （旧实现的 .item() 在 mode=default 触发 cl.exe，在 reduce-overhead 被 CUDA graph 冻结）
        if collect_stats:
            with torch.no_grad():
                self._total_triggers_buf += new_trigger.sum()
                self._total_active_buf   += hard.sum()
                # numel is constant per batch — convert to tensor for buffer accumulation
                self._total_calls_buf    += float(hard.numel())
                idx = self.time_logits.argmax(dim=-1)                          # [out, in] or [out]
                B = hard.shape[0]
                for t in range(3):
                    tier_mask = (idx == t).float()
                    if self.share_scheme == "per_weight":
                        # tier_mask [out, in] → [1, out, in]
                        tier_mask_bc = tier_mask.unsqueeze(0)
                        n_weights = tier_mask.sum()                            # tensor, no .item()
                    else:  # per_neuron
                        # tier_mask [out] → [1, out, 1]，broadcast 到 [B, out, in]
                        tier_mask_bc = tier_mask.unsqueeze(0).unsqueeze(-1)
                        n_weights = tier_mask.sum() * self.in_features         # tensor
                    self._tier_active_buf[t] += (hard * tier_mask_bc).sum()
                    self._tier_call_buf[t]   += n_weights * B

        return output, new_state

    def get_tier_distribution(self):
        """当前 argmax 下三档比例（per_weight 是按 weights 数；per_neuron 是按 neurons 数）。"""
        with torch.no_grad():
            idx = self.time_logits.argmax(dim=-1)             # [out, in] or [out]
            counts = [(idx == t).float().mean().item() for t in range(3)]
        return dict(zip(self.TIER_NAMES, counts))

    def get_tier_active_fractions(self):
        """每档的 avg active fraction（需要先 collect_stats=True）。

        .item() 在这里调用是安全的——这个方法在 forward 之外被调用
        （在 evaluate 循环结束后，由 get_layer_stats 调用），不会进入
        compile graph，所以不触发 cl.exe / CUDA graph freeze。
        """
        out = {}
        for t, name in enumerate(self.TIER_NAMES):
            n = self._tier_call_buf[t].item()
            a = self._tier_active_buf[t].item()
            out[name] = (a / n) if n > 0 else 0.0
        return out


# ============================================================
# TriggeredTimeBitMLP — 通用时序 MLP wrapper（基于 Step 3 已验证架构）
# ============================================================
class TriggeredTimeBitMLP(nn.Module):
    """Step 3 验证过的两层 TriggeredTimeBitLinear + 平均池化 + 线性输出。

    输入约定：x.shape = [B, T, F]
      B = batch, T = 时间步数, F = 每步的特征维度（已 flatten）

    Sequential MNIST 用法：x.view(B, 28, 28) 后 input_dim=28
    Moving MNIST    用法：x.view(B, T, 64*64) 后 input_dim=4096
    """

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 num_classes: int,
                 time_config: TimeBitConfig = CONFIG_VIDEO_30FPS,
                 use_delta_trigger: bool = False,
                 share_scheme: str = "per_weight",
                 learnable_threshold: bool = False):
        super().__init__()
        self.input_dim   = input_dim
        self.hidden_dim  = hidden_dim
        self.num_classes = num_classes
        self.time_config = time_config
        # delta-trigger: 视频任务用，trigger 看帧间变化而不是绝对像素值
        # （natural images 大部分像素永远 > 0.1，绝对触发会让事件机制空转）
        self.use_delta_trigger = use_delta_trigger
        self.share_scheme = share_scheme
        self.learnable_threshold = learnable_threshold

        self.input_layer  = TriggeredTimeBitLinear(
            input_dim,  hidden_dim, time_config,
            share_scheme=share_scheme, learnable_threshold=learnable_threshold,
        )
        self.hidden_layer = TriggeredTimeBitLinear(
            hidden_dim, hidden_dim, time_config,
            share_scheme=share_scheme, learnable_threshold=learnable_threshold,
        )
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def reset_all_stats(self):
        self.input_layer.reset_stats()
        self.hidden_layer.reset_stats()

    def get_layer_stats(self):
        """每层 avg_active / 按档 active fraction / 当前档分布。"""
        stats = {}
        for name, layer in [('input', self.input_layer),
                            ('hidden', self.hidden_layer)]:
            avg_active = layer.total_active_count / max(1, layer.total_calls)
            stats[name] = {
                'avg_active':  avg_active,
                'tier_active': layer.get_tier_active_fractions(),
                'tier_dist':   layer.get_tier_distribution(),
            }
        return stats

    def get_time_distribution(self):
        return {
            'input':  self.input_layer.get_tier_distribution(),
            'hidden': self.hidden_layer.get_tier_distribution(),
        }

    def forward(self, x: torch.Tensor, collect_stats: bool = False):
        if x.dim() != 3:
            raise ValueError(f"expected x of shape [B, T, F], got {tuple(x.shape)}")
        B, T, F_dim = x.shape
        if F_dim != self.input_dim:
            raise ValueError(
                f"input feature dim {F_dim} != configured input_dim {self.input_dim}"
            )
        device = x.device

        s_in  = self.input_layer.init_state(B, device)
        s_hid = self.hidden_layer.init_state(B, device)
        h_total = torch.zeros(B, self.hidden_dim, device=device)

        prev_frame = None
        prev_a1    = None

        # —— Tier 1 提速：T-independent 的常量在循环外算一次 ——
        # 旧实现：每个 timestep 重算 BinarizeSTE + get_time_mask × 2 layers = 2T 次
        # 新实现：循环外算一次，传缓存给 layer.forward
        in_w_q   = BinarizeSTE.apply(self.input_layer.weight)
        in_tm    = self.input_layer.get_time_mask()
        in_dur   = (in_tm * self.input_layer.duration_options).sum(-1)
        in_refr  = (in_tm * self.input_layer.refractory_options).sum(-1)
        hi_w_q   = BinarizeSTE.apply(self.hidden_layer.weight)
        hi_tm    = self.hidden_layer.get_time_mask()
        hi_dur   = (hi_tm * self.hidden_layer.duration_options).sum(-1)
        hi_refr  = (hi_tm * self.hidden_layer.refractory_options).sum(-1)

        for t in range(T):
            frame = x[:, t]                                                     # [B, F]

            # trigger 信号
            if self.use_delta_trigger:
                # t=0 用绝对值（"启动"），t>=1 用帧差（event signal）
                trig_in = frame if prev_frame is None else (frame - prev_frame)
            else:
                trig_in = None        # 层内默认 = x

            a1, s_in = self.input_layer(frame, s_in,
                                        trigger_signal=trig_in,
                                        collect_stats=collect_stats,
                                        w_cache=in_w_q,
                                        dur_cache=in_dur,
                                        refr_cache=in_refr)
            a1 = F.relu(a1)

            if self.use_delta_trigger:
                trig_hid = a1 if prev_a1 is None else (a1 - prev_a1)
            else:
                trig_hid = None

            a2, s_hid = self.hidden_layer(a1, s_hid,
                                          trigger_signal=trig_hid,
                                          collect_stats=collect_stats,
                                          w_cache=hi_w_q,
                                          dur_cache=hi_dur,
                                          refr_cache=hi_refr)
            a2 = F.relu(a2)
            h_total = h_total + a2

            if self.use_delta_trigger:
                prev_frame = frame
                prev_a1    = a1

        return self.output_layer(h_total / T)


# ============================================================
# ConvFrontend — 小型 CNN 抽 spatial 特征，给 V2 / BitNet 当 frontend 用
# ============================================================
class ConvFrontend(nn.Module):
    """1 → 16 → 32 + 2× MaxPool + BN + Linear projection 到 out_dim。

    输入：[B*T, in_channels, H, W]
    输出：[B*T, out_dim]

    设计意图：保留 spatial inductive bias（Conv + 邻近相关性），
    同时把每帧压到固定低维向量，方便后续 V2 时序处理。
    BatchNorm 让输出分布稳定，trigger threshold 可继续用 0.1。
    """

    def __init__(self, out_dim: int = 128,
                 in_channels: int = 1,
                 input_h: int = 32, input_w: int = 32,
                 ch1: int = 16, ch2: int = 32,
                 quantize: bool = False):
        """quantize=True → 把 conv1/conv2/proj 全换成 1.58-bit 版本（BN 保留 FP32）。
        参数量基本不变，但权重存储大幅缩小（FP32 4B → 1.58-bit 0.198B / 权重）。
        """
        super().__init__()
        self.in_channels = in_channels
        self.input_h = input_h
        self.input_w = input_w
        self.quantize = quantize

        if quantize:
            self.conv1 = BitConv2d(in_channels, ch1, kernel_size=3, padding=1)
            self.conv2 = BitConv2d(ch1,         ch2, kernel_size=3, padding=1)
        else:
            self.conv1 = nn.Conv2d(in_channels, ch1, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(ch1,         ch2, kernel_size=3, padding=1)

        # BN 保持 FP32（参数量 = 2 * channels，~100 个 float，可忽略）
        self.bn1   = nn.BatchNorm2d(ch1)
        self.bn2   = nn.BatchNorm2d(ch2)

        # 2 次 2×2 pool: H × W → H/4 × W/4
        flat_dim = ch2 * (input_h // 4) * (input_w // 4)
        self.proj = BitLinear(flat_dim, out_dim) if quantize else nn.Linear(flat_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T, in_channels, H, W]
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.max_pool2d(h, 2)
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.max_pool2d(h, 2)
        h = h.flatten(1)
        return self.proj(h)


# ============================================================
# 视频通用诊断：static / blank 变体
# ============================================================
def make_static_clip(x: torch.Tensor, source_idx: int = 0) -> torch.Tensor:
    """把 x[:, source_idx] 复制 T 次。x: [B, T, F]"""
    if x.dim() != 3:
        raise ValueError(f"expected [B, T, F], got {tuple(x.shape)}")
    return x[:, source_idx:source_idx + 1].expand_as(x).contiguous()


def make_blank_clip(x: torch.Tensor) -> torch.Tensor:
    """全零输入。x: [B, T, F]"""
    return torch.zeros_like(x)


def video_augment_train(x: torch.Tensor, h: int, w: int, c: int = 3,
                        p_flip: float = 0.5,
                        brightness: float = 0.2,
                        contrast: float = 0.2) -> torch.Tensor:
    """训练时数据增强：Random Horizontal Flip + ColorJitter (brightness + contrast)。

    输入：x.shape = [B, T, c*h*w]（flatten 形状，和 V2/BitNet 模型接口一致）
    返回：augmented x，同形状

    关键：**per-clip 一致**——每段 clip 内的所有 T 帧用同一个 flip / brightness 参数，
    否则会破坏运动连续性，让 trigger 信号变成噪声。

    HFlip 用 batch-level（一个 batch 同时 flip 或同时不 flip），简化实现。
    ColorJitter 用 per-batch 一致 sample（同样简化），仍能让 30 epoch × 158 batch 看到大量变化。
    """
    B, T, F = x.shape
    x = x.view(B, T, c, h, w)

    # HFlip（整个 batch 一起）
    if torch.rand(1).item() < p_flip:
        x = torch.flip(x, dims=[-1])      # 翻 W 维

    # ColorJitter (brightness + contrast)
    b_factor = 1.0 + (torch.rand(1).item() - 0.5) * 2 * brightness   # ±brightness
    c_factor = 1.0 + (torch.rand(1).item() - 0.5) * 2 * contrast     # ±contrast
    x = x * b_factor
    mean_ = x.mean(dim=(-3, -2, -1), keepdim=True)
    x = (x - mean_) * c_factor + mean_
    x = x.clamp(0.0, 1.0)

    return x.view(B, T, F)


# ============================================================
# Sanity check（也用作 building block 的烟雾测试）
# ============================================================
def gradient_sanity_check(time_config: TimeBitConfig,
                          in_features: int = 64,
                          out_features: int = 128,
                          batch_size: int = 4):
    print(time_config.summary())
    print("--- Gradient sanity check ---")
    torch.manual_seed(0)
    layer = TriggeredTimeBitLinear(in_features, out_features, time_config)
    x = torch.randn(batch_size, in_features).abs()
    state = layer.init_state(batch_size, x.device)
    y, _ = layer(x, state)
    y.sum().backward()
    g_time = layer.time_logits.grad.abs().mean().item()
    g_w    = layer.weight.grad.abs().mean().item()
    print(f"  time_logits.grad.abs().mean() = {g_time:.6e}")
    print(f"  weight.grad.abs().mean()      = {g_w:.6e}")
    assert g_time > 0, "time_logits no gradient (STE broken)"
    assert g_w    > 0, "weight no gradient (forward issue)"
    print("  [OK] gradient check passed\n")


def mlp_sanity_check(time_config: TimeBitConfig,
                     input_dim: int = 64, hidden_dim: int = 128,
                     num_classes: int = 10, T: int = 20, batch_size: int = 4):
    """端到端 forward + backward + stats，确认 MLP wrapper 通畅。"""
    print(f"--- MLP sanity check (input_dim={input_dim}, T={T}, classes={num_classes}) ---")
    torch.manual_seed(0)
    model = TriggeredTimeBitMLP(input_dim, hidden_dim, num_classes, time_config)
    x = torch.randn(batch_size, T, input_dim).abs()
    y = torch.randint(0, num_classes, (batch_size,))

    logits = model(x, collect_stats=True)
    loss = F.cross_entropy(logits, y)
    loss.backward()

    g_t_in  = model.input_layer.time_logits.grad.abs().mean().item()
    g_t_hid = model.hidden_layer.time_logits.grad.abs().mean().item()
    print(f"  loss={loss.item():.4f}")
    print(f"  input  time_logits.grad = {g_t_in:.4e}")
    print(f"  hidden time_logits.grad = {g_t_hid:.4e}")
    assert g_t_in  > 0 and g_t_hid > 0, "MLP wrapper 梯度断了"
    stats = model.get_layer_stats()
    print(f"  input  avg_active={stats['input']['avg_active']:.4f}  "
          f"tier={stats['input']['tier_active']}")
    print(f"  hidden avg_active={stats['hidden']['avg_active']:.4f}  "
          f"tier={stats['hidden']['tier_active']}")
    print("  [OK] MLP wrapper passed\n")


if __name__ == "__main__":
    print("=== Preset 1: Stage 1 (Sequential MNIST sanity) ===")
    gradient_sanity_check(CONFIG_STAGE1)
    mlp_sanity_check(CONFIG_STAGE1, input_dim=28, T=28)

    print("=== Preset 2: Video 30 fps (default for Moving MNIST / video) ===")
    gradient_sanity_check(CONFIG_VIDEO_30FPS)
    mlp_sanity_check(CONFIG_VIDEO_30FPS, input_dim=64, T=20)

    print("=== Custom: 60 fps via from_ms (auto-rescaled to keep ms) ===")
    cfg60 = TimeBitConfig.from_ms(fps=60)
    gradient_sanity_check(cfg60)
