from __future__ import annotations

import os
import math
import copy
import time
import subprocess
import urllib.request
from pathlib import Path
from itertools import chain
from collections import deque
from contextlib import nullcontext
from typing import Any, NamedTuple
from dataclasses import asdict, dataclass, field, replace
import xml.etree.ElementTree as ET

# templating

from jinja2 import Environment, PackageLoader

# pytorch

import torch
from torch import Tensor, arange, cat, eye, full, is_tensor, ones, stack, tensor, where, zeros
import torch.nn.functional as F
from torch.nn import Linear, Module, Parameter, RMSNorm, Tanh, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.distributions import Normal

# einops, einx & tensor utilities

import einx
from einops import einsum, rearrange, reduce, repeat
from torch_einops_utils import (
    batched_index_select,
    cast_item,
    cast_tensor,
    detach_tensor,
    format_table,
    frozen,
    masked_mean,
    maybe,
    pack_with_inverse,
    pad_left_at_dim,
    pad_right_ndim_to,
    shift_right,
    temp_eval,
    tree_map_detach,
    tree_map_tensor_to_device,
    uniform,
    uniform_like
)
from torch_einops_utils.shape import size

# rl & mlps

from x_mlps_pytorch import MLP, VisionSimba
from x_ppo import calc_gae, clipped_value_loss_fn, ppo_actor_loss
from supermimic_pytorch import (
    PopArt,
    WorldModel,
    WorldModelEnsemble,
    WorldModelTrainer,
    action_smoothness_penalty,
    median_clip_rollout_losses,
    project_conflicting_grads
)
from humanhand2sim.contact import (
    BipartiteContactHead,
    BipartiteContactSpec,
    build_bipartite_contact_targets,
    mean_bipartite_stats
)

# physics & vision

import cv2
import mujoco
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

try:
    import mlx.core as mx
    from mujoco_warp.mps.render import SUPPORTED_GEOM_TYPES
    from mujoco_warp.mps.robot import BatchedEngine as _MlxBatchedEngine
    HAS_MLX = True
except ImportError:
    mx = None
    SUPPORTED_GEOM_TYPES = ()
    _MlxBatchedEngine = None
    HAS_MLX = False

class CudaWarpBatchedEngine:
    """NVIDIA CUDA / Warp batched MuJoCo engine with identical API to MLX BatchedEngine."""

    def __init__(self, mjm, nworld: int = 256, nconmax: int = 32, njmax: int = 128, **_kwargs):
        import warp as wp
        import mujoco_warp as mjw

        self._wp = wp
        self._mjw = mjw
        wp.init()
        self.device = wp.get_device('cuda:0') if wp.is_cuda_available() else wp.get_device('cpu')
        self.mjm = mjm
        self.nworld = int(nworld)
        self.nq = int(mjm.nq)
        self.nv = int(mjm.nv)
        self.nu = int(mjm.nu)
        self._graphs: dict[int, Any] = dict()
        self._warmed = False

        batch_sizes = dict(
            body_pos = self.nworld,
            body_quat = self.nworld,
            jnt_stiffness = self.nworld,
            dof_damping = self.nworld,
            actuator_gainprm = self.nworld,
            actuator_biasprm = self.nworld
        )
        with wp.ScopedDevice(self.device):
            self.m = mjw.put_model(mjm, batch_sizes = batch_sizes)
            if hasattr(self.m.opt, 'warn_overflow'):
                self.m.opt.warn_overflow = 0
            self.d = mjw.make_data(mjm, nworld = self.nworld, nconmax = nconmax, njmax = njmax)
            self._gain_buf = np.broadcast_to(mjm.actuator_gainprm[None], (self.nworld, self.nu, 10)).astype(np.float32).copy()
            self._bias_buf = np.broadcast_to(mjm.actuator_biasprm[None], (self.nworld, self.nu, 10)).astype(np.float32).copy()

    def set_state(self, qpos, qvel):
        wp = self._wp
        q_arr = np.ascontiguousarray(qpos, dtype = np.float32)
        v_arr = np.ascontiguousarray(qvel, dtype = np.float32)
        with wp.ScopedDevice(self.device):
            wp.copy(self.d.qpos, wp.array(q_arr, dtype = wp.float32, device = self.device))
            wp.copy(self.d.qvel, wp.array(v_arr, dtype = wp.float32, device = self.device))
            self.d.qacc_warmstart.zero_()
            self.d.qacc.zero_()
            self.d.time.zero_()

    def get_state(self):
        return self.d.qpos.numpy(), self.d.qvel.numpy()

    def set_world_tables(
        self,
        world_ids,
        body_pos = None,
        body_quat = None,
        jnt_stiffness = None,
        dof_damping = None,
        act_gainprm = None,
        act_biasprm = None
    ):
        wp = self._wp
        with wp.ScopedDevice(self.device):
            if exists(body_pos):
                arr = np.ascontiguousarray(body_pos, dtype = np.float32)
                wp.copy(self.m.body_pos, wp.array(arr, dtype = self.m.body_pos.dtype, device = self.device))
            if exists(body_quat):
                arr = np.ascontiguousarray(body_quat, dtype = np.float32)
                wp.copy(self.m.body_quat, wp.array(arr, dtype = self.m.body_quat.dtype, device = self.device))
            if exists(jnt_stiffness):
                arr = np.ascontiguousarray(jnt_stiffness, dtype = np.float32)
                wp.copy(self.m.jnt_stiffness, wp.array(arr, dtype = wp.float32, device = self.device))
            if exists(dof_damping):
                arr = np.ascontiguousarray(dof_damping, dtype = np.float32)
                wp.copy(self.m.dof_damping, wp.array(arr, dtype = wp.float32, device = self.device))
            if exists(act_gainprm):
                arr = np.asarray(act_gainprm, dtype = np.float32)
                self._gain_buf[:, :, :arr.shape[-1]] = arr
                wp.copy(self.m.actuator_gainprm, wp.array(self._gain_buf, dtype = self.m.actuator_gainprm.dtype, device = self.device))
            if exists(act_biasprm):
                arr = np.asarray(act_biasprm, dtype = np.float32)
                self._bias_buf[:, :, :arr.shape[-1]] = arr
                wp.copy(self.m.actuator_biasprm, wp.array(self._bias_buf, dtype = self.m.actuator_biasprm.dtype, device = self.device))

    def flush_world_tables(self):
        self._wp.synchronize_device(self.device)

    def step(self, ctrl = None, substeps: int = 1, **_kwargs):
        wp = self._wp
        mjw = self._mjw
        with wp.ScopedDevice(self.device):
            if exists(ctrl):
                c_arr = np.ascontiguousarray(np.asarray(ctrl), dtype = np.float32)
                wp.copy(self.d.ctrl, wp.array(c_arr, dtype = wp.float32, device = self.device))
            if self.device.is_cuda:
                if not self._warmed:
                    # JIT compile all Warp kernels before CUDA graph capture
                    for _ in range(substeps):
                        mjw.step(self.m, self.d)
                    wp.synchronize_device(self.device)
                    self._warmed = True
                    return
                graph = self._graphs.get(substeps)
                if not exists(graph):
                    with wp.ScopedCapture(device = self.device) as cap:
                        for _ in range(substeps):
                            mjw.step(self.m, self.d)
                    graph = cap.graph
                    self._graphs[substeps] = graph
                wp.capture_launch(graph)
            else:
                for _ in range(substeps):
                    mjw.step(self.m, self.d)

def _use_mlx_backend():
    env = os.environ.get('HUMANHAND2SIM_BACKEND', '').lower()
    if env == 'cuda':
        return False
    if env == 'mlx':
        return HAS_MLX
    return HAS_MLX and not torch.cuda.is_available()

BatchedEngine = _MlxBatchedEngine if _use_mlx_backend() else CudaWarpBatchedEngine

def to_engine_ctrl(ctrl):
    arr = to_numpy(ctrl)
    return mx.array(arr) if _use_mlx_backend() else arr

# real-to-sim agent

os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel

# domain structure: bimanual Shadow Hands (77 DOFs) & 37-key piano (E2..E5)

N_HANDS = 2
N_FINGERS = 5
N_FINGERS_TOTAL = N_HANDS * N_FINGERS

MIDI_START = 40
MIDI_END = 76
N_KEYS = MIDI_END - MIDI_START + 1
MIDDLE_C_KEY_IDX = 20

PITCH_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
WHITE_PCS = {0, 2, 4, 5, 7, 9, 11}
NOTE_NAMES = tuple(f'{PITCH_NAMES[m % 12]}{(m // 12) - 1}' for m in range(MIDI_START, MIDI_END + 1))
NOTE_TO_IDX = {name: idx for idx, name in enumerate(NOTE_NAMES)}
IS_BLACK = tensor([(m % 12) not in WHITE_PCS for m in range(MIDI_START, MIDI_END + 1)], dtype = torch.bool)
KEY_PRESS_THRESH = 0.050

SIM_DT = 0.004
SUBSTEPS = 5
CTRL_DT = SIM_DT * SUBSTEPS

HAND_JNT_SUFFIXES = (
    'tx', 'ty', 'tz', 'WRJ2', 'WRJ1',
    'FFJ4', 'FFJ3', 'FFJ2', 'MFJ4', 'MFJ3', 'MFJ2',
    'RFJ4', 'RFJ3', 'RFJ2', 'LFJ4', 'LFJ3', 'LFJ2',
    'THJ5', 'THJ4', 'THJ2'
)
N_DOFS_1H = len(HAND_JNT_SUFFIXES)
N_HAND_DOFS = N_HANDS * N_DOFS_1H
HAND_DOF_START = N_KEYS

# 14-D per-hand synergy: [0:3] slide | [3] WRJ2 | [4] THJ5 | [5:9] abduct | [9] THJ4 | [10:14] press

N_ACT_1H = 14
N_ACT = N_HANDS * N_ACT_1H

ACT_LOW_1H = tensor([-0.22, -0.10, -0.055, -0.35, -0.65, -0.32, -0.32, -0.32, -0.32, 0., -0.25, -0.25, -0.25, -0.25])
ACT_HIGH_1H = tensor([0.22, 0.10, 0.065, 0.17, 0.85, 0.32, 0.32, 0.32, 0.32, 1.18, 1.05, 1.05, 1.05, 1.05])
NEUTRAL_ACT_1H = tensor([0., 0., 0.008, 0., 0.10, 0., 0., 0., 0., 0.10, -0.22, -0.22, -0.22, -0.22])

ACT_LOW = repeat(ACT_LOW_1H, 'a -> (h a)', h = N_HANDS)
ACT_HIGH = repeat(ACT_HIGH_1H, 'a -> (h a)', h = N_HANDS)
ACT_MID = 0.5 * (ACT_LOW + ACT_HIGH)
ACT_HALF = 0.5 * (ACT_HIGH - ACT_LOW)

HAND_BASE_POS = ((-0.125, -0.325, 0.153), (0.125, -0.325, 0.153))
PRESS_DOFS_10 = tensor([18, 6, 9, 12, 15, 38, 26, 29, 32, 35], dtype = torch.long)
WRIST_ACT_IDXS = tensor([0, 1, 2, 3, 4, 20, 21, 22, 23, 24], dtype = torch.long)
FINGER_ACT_IDXS = tensor([*range(5, 20), *range(25, 40)], dtype = torch.long)

DIM_STATE = N_HAND_DOFS * 2 + N_KEYS
DIM_SIM_CONTEXT = 10 + N_FINGERS_TOTAL
OBS_DIM = DIM_STATE + N_ACT + N_HANDS * 10 + N_ACT * 3
PIANO_PRIV_DIM = DIM_SIM_CONTEXT + N_HANDS * 6
PIANO_CRITIC_OBS_DIM = OBS_DIM + PIANO_PRIV_DIM

DEFAULT_VISION_CAMERAS = ('cam_top', 'cam_hero')
DEFAULT_VISION_SIZE = (24, 32)
PIANO_VISION_FOVY = (44., 42.)
PIANO_KEY_OFFSETS = (-2, -1, 0, 1, 2)
PIANO_GRAZE_THRESH = 0.025
PIANO_CONTACT_SPEC = BipartiteContactSpec(
    num_emb = N_FINGERS_TOTAL,
    num_env = 12,
    env_dim = 8,
    competitive_groups = ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))
)

PARAM_BOUNDS = (
    ('piano_dx', -0.025, 0.025),
    ('piano_dy', -0.025, 0.025),
    ('piano_dz', -0.015, 0.015),
    ('piano_yaw', -0.08, 0.08),
    ('key_stiffness_scale', 0.35, 3.0),
    ('key_damping_scale', 0.35, 3.0),
    ('wrist_kp_scale', 0.35, 2.0),
    ('finger_kp_scale', 0.35, 2.0),
    ('hand_damping_scale', 0.35, 2.5)
)
GLOBAL_KEYS = tuple(key for key, _, _ in PARAM_BOUNDS)
MP_TIP_IDS = (4, 8, 12, 16, 20)

ASSETS_DIR = (Path(__file__).resolve().parent.parent / 'assets' / 'shadow_hand').resolve()
TEMPLATE_ENV = Environment(loader = PackageLoader('humanhand2sim', 'templates'), trim_blocks = True, lstrip_blocks = True)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def apply_overrides(obj, overrides):
    for key, val in overrides.items():
        assert hasattr(obj, key), f'unknown option `{key}` for {type(obj).__name__}'
        setattr(obj, key, val)

def to_numpy(x):
    return x.detach().cpu().numpy() if is_tensor(x) else np.asarray(x)

def to_tensor(x, dtype = torch.float32):
    return cast_tensor(x, dtype = dtype)

def make_generator(seed):
    return torch.Generator().manual_seed(int(seed))

def cosine_anneal(start, end, frac):
    return end + (start - end) * 0.5 * (1. + math.cos(math.pi * frac))

def yaw_to_quat(yaw):
    half = 0.5 * yaw
    zero = torch.zeros_like(half)
    return stack((half.cos(), zero, zero, half.sin()), dim = -1)

def run_quiet(cmd):
    subprocess.run(cmd, check = True, stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)

def iter_minibatches(num_samples, batch_size, gen = None):
    perm = torch.randperm(num_samples, generator = gen) if exists(gen) else torch.randperm(num_samples)
    for start in range(0, num_samples, batch_size):
        yield perm[start : start + batch_size]

def step_optimizer(opt, loss, params, max_norm = None, clip_value = None):
    opt.zero_grad(set_to_none = True)
    loss.backward()
    if exists(max_norm):
        clip_grad_norm_(params, max_norm)
    if exists(clip_value):
        clip_grad_value_(params, clip_value)
    opt.step()

def soft_relu(x, beta, differentiable):
    return F.softplus(x * beta) / beta if differentiable else x.clamp(min = 0.)

def soft_step(x, beta, differentiable):
    return torch.sigmoid(x * beta) if differentiable else (x >= 0.).float()

def safe_norm(diff, eps = 1e-8):
    return torch.sqrt(diff.square().sum(dim = -1) + eps)

def frame_cosine(ref, test, active_mask, dim = 0, norm_thresh = 1e-4, eps = 1e-6):
    if not active_mask.any().item():
        return 0.

    sim = F.cosine_similarity(ref, test, dim = dim, eps = eps)
    cos = where(test.norm(dim = dim) > norm_thresh, sim, torch.zeros_like(sim))
    return masked_mean(cos, mask = active_mask).item()

def gaussian_smooth_1d(x, sigma, dim = 0, truncate = 4.):
    radius = max(1, int(round(truncate * sigma)))
    grid = arange(-radius, radius + 1, dtype = x.dtype, device = x.device)
    kernel = torch.exp(-0.5 * (grid / sigma).square())
    kernel = kernel / kernel.sum()

    moved = x.movedim(dim, -1)
    flat = rearrange(moved.reshape(-1, moved.shape[-1]), 'n l -> n 1 l')
    padded = F.pad(flat, (radius, radius), mode = 'replicate')
    smoothed = F.conv1d(padded, rearrange(kernel, 'k -> 1 1 k'))
    return smoothed.reshape(moved.shape).movedim(-1, dim)

def median_filter_1d(x, win):
    pad = win // 2
    padded = F.pad(rearrange(x, 'l -> 1 1 l'), (pad, win - 1 - pad), mode = 'replicate')
    return rearrange(padded, '1 1 l -> l').unfold(0, win, 1).median(dim = -1).values

def interp_1d(query_x, xp, fp, eps = 1e-8):
    clamped = query_x.clamp(xp[0], xp[-1])
    hi = torch.searchsorted(xp, clamped).clamp(1, len(xp) - 1)
    lo = hi - 1
    weight = pad_right_ndim_to((clamped - xp[lo]) / (xp[hi] - xp[lo]).clamp(min = eps), fp.ndim)
    return torch.lerp(fp[lo], fp[hi], weight)

def find_local_peaks_1d(signal, threshold, lo = 1, hi = None, min_gap = 1, keep_strongest = False):
    hi = default(hi, len(signal) - 1)
    if hi <= lo:
        return []

    mid = signal[lo:hi]
    mask = (mid >= threshold) & (mid >= signal[lo - 1 : hi - 1]) & (mid > signal[lo + 1 : hi + 1])
    peaks = []

    for step in (mask.nonzero(as_tuple = True)[0] + lo).tolist():
        if not peaks or (step - peaks[-1]) >= min_gap:
            peaks.append(step)
        elif keep_strongest and signal[step].item() > signal[peaks[-1]].item():
            peaks[-1] = step

    return peaks

class ActionDelayBuffer:
    def __init__(self, init_action, latency, max_delay = 3):
        self.latency = latency
        self.history = deque((init_action.clone() for _ in range(max_delay)), maxlen = max_delay)

    def push(self, command):
        self.history.append(command)
        delayed_1 = einx.where('b, b a, b a -> b a', self.latency == 1, self.history[-2], self.history[-3])
        return einx.where('b, b a, b a -> b a', self.latency == 0, self.history[-1], delayed_1)

# multimodal signal abstractions (state, pose, tactile, vision & extensions like audio)

class SignalReport(BaseModel):
    modality: str
    error_count: int = 0
    similarity: float = 0.
    f1: float = 0.
    metrics: dict[str, float | int] = Field(default_factory = dict)

@dataclass
class SignalEval:
    modality: str
    error_count: int = 0
    similarity: float = 0.
    f1: float = 0.
    metrics: dict[str, float | int] = field(default_factory = dict)
    artifacts: dict[str, Any] = field(default_factory = dict)

    def to_report(self, ndigits = 4):
        rounded = {k: (round(v, ndigits) if isinstance(v, float) else v) for k, v in self.metrics.items()}
        return SignalReport(
            modality = self.modality,
            error_count = self.error_count,
            similarity = round(self.similarity, ndigits),
            f1 = round(self.f1, ndigits),
            metrics = rounded
        )

class SignalJudge:
    modality = 'generic'

    def evaluate(self, report, **kwargs):
        raise NotImplementedError

    def __call__(self, report, **kwargs):
        return self.evaluate(report, **kwargs)

class StateEventJudge(SignalJudge):
    modality = 'state'

    def evaluate(self, report, **_kwargs):
        score = report.score_eval
        return SignalEval(
            modality = self.modality,
            error_count = score.wrong_notes,
            similarity = score.f1_score,
            f1 = score.f1_score,
            metrics = dict(hit = score.hit_notes, missed = score.missed_notes, extra = score.extra_notes)
        )

class ObjectPoseJudge(SignalJudge):
    modality = 'pose'

    def __init__(self, ref_poses, goal_poses = None, goal_tol = 0.03, dist_scale = 0.05, signal_key = 'object_pos', eps = 1e-6):
        self.ref_poses = to_tensor(ref_poses)
        self.goal_poses = maybe(to_tensor)(goal_poses)
        self.goal_tol = goal_tol
        self.dist_scale = dist_scale
        self.signal_key = signal_key
        self.eps = eps

    def evaluate(self, report, **_kwargs):
        pred = to_tensor(report.signals[self.signal_key])
        steps = min(size(pred, '[t] ...'), size(self.ref_poses, '[t] ...'))
        mean_err = (pred[:steps] - self.ref_poses[:steps]).norm(dim = -1).mean().item()

        goals = default(self.goal_poses, self.ref_poses[-1])
        placed = int(((pred[steps - 1] - goals).norm(dim = -1) <= self.goal_tol).sum().item())
        num_objects = size(goals, '[n] ...')

        return SignalEval(
            modality = self.modality,
            error_count = num_objects - placed,
            similarity = math.exp(-mean_err / max(self.eps, self.dist_scale)),
            f1 = placed / max(1, num_objects),
            metrics = dict(pose_err_mm = mean_err * 1000., placed = placed, total_objects = num_objects)
        )

class TactileForceJudge(SignalJudge):
    modality = 'tactile'

    def __init__(self, ref_forces, max_safe_force = 8., active_force_thresh = 1e-3, signal_key = 'contact_force'):
        self.ref_forces = to_tensor(ref_forces)
        self.max_safe_force = max_safe_force
        self.active_force_thresh = active_force_thresh
        self.signal_key = signal_key

    def evaluate(self, report, **_kwargs):
        pred = to_tensor(report.signals[self.signal_key])
        steps = min(size(pred, '[t] ...'), size(self.ref_forces, '[t] ...'))
        ref = self.ref_forces[:steps]
        cur = pred[:steps]

        over = (cur > self.max_safe_force).any(dim = -1)
        violations = int((over & ~shift_right(over, 1, dim = 0, pad_value = False)).sum().item())
        active = ref.norm(dim = -1) > self.active_force_thresh

        return SignalEval(
            modality = self.modality,
            error_count = violations,
            similarity = frame_cosine(ref, cur, active, dim = -1),
            f1 = 1. if violations == 0 else max(0., 1. - violations / max(1, steps)),
            metrics = dict(peak_force_n = cur.max().item(), force_violations = violations)
        )

class VisionFeatureJudge(SignalJudge):
    modality = 'vision'

    def __init__(self, ref_features, min_frame_sim = 0.75, signal_key = 'vision_feat', eps = 1e-6):
        self.ref_features = to_tensor(ref_features)
        self.min_frame_sim = min_frame_sim
        self.signal_key = signal_key
        self.eps = eps

    def evaluate(self, report, **_kwargs):
        pred = to_tensor(report.signals[self.signal_key])
        steps = min(size(pred, '[t] ...'), size(self.ref_features, '[t] ...'))
        cos = F.cosine_similarity(self.ref_features[:steps], pred[:steps], dim = -1, eps = self.eps)
        drifts = int((cos < self.min_frame_sim).sum().item())

        return SignalEval(
            modality = self.modality,
            error_count = drifts,
            similarity = cos.clamp(min = 0.).mean().item(),
            f1 = 1. - drifts / max(1, steps),
            metrics = dict(drift_frames = drifts, total_frames = steps)
        )

class CompositeSignalJudge(SignalJudge):
    modality = 'composite'

    def __init__(self, *judges):
        self.judges = tuple(judges)

    def evaluate_all(self, report, **kwargs):
        return [judge(report, **kwargs) for judge in self.judges]

    def evaluate(self, report, **kwargs):
        evals = self.evaluate_all(report, **kwargs)
        n = max(1, len(evals))
        metrics = dict()

        for item in evals:
            metrics[f'{item.modality}_errors'] = item.error_count
            metrics[f'{item.modality}_sim'] = item.similarity

        return SignalEval(
            modality = self.modality,
            error_count = sum(item.error_count for item in evals),
            similarity = sum(item.similarity for item in evals) / n,
            f1 = sum(item.f1 for item in evals) / n,
            metrics = metrics,
            artifacts = {item.modality: item for item in evals}
        )

class SignalExtractor:
    modality = 'generic'

    def extract(self, frames_rgb, lh_tips_px, rh_tips_px, **raw_signals):
        raise NotImplementedError

    def __call__(self, frames_rgb, lh_tips_px, rh_tips_px, **raw_signals):
        return self.extract(frames_rgb, lh_tips_px, rh_tips_px, **raw_signals)

class ObjectPoseExtractor(SignalExtractor):
    modality = 'pose'
    move_thresh = 0.004
    min_hold_steps = 4
    post_pad_steps = 2
    finger_hint = 1

    def __init__(self, tracker_fn = None, object_names = None, **overrides):
        self.tracker_fn = tracker_fn
        self.object_names = object_names
        apply_overrides(self, overrides)

    def extract(self, frames_rgb, lh_tips_px, rh_tips_px, **raw_signals):
        poses = to_tensor(self.tracker_fn(frames_rgb) if exists(self.tracker_fn) else raw_signals['object_poses'])
        num_steps, num_objs = poses.shape[:2]
        names = default(self.object_names, tuple(f'obj_{idx}' for idx in range(num_objs)))
        moving = pad_left_at_dim(poses.diff(dim = 0).norm(dim = -1) >= self.move_thresh, 1, dim = 0, value = False)

        events = []
        for obj_idx in range(num_objs):
            active = moving[:, obj_idx].nonzero(as_tuple = True)[0]
            if active.numel() == 0:
                continue

            start = int(active[0].item())
            hold = max(self.min_hold_steps, int(active[-1].item()) + 1 - start)
            events.append(NoteEvent(
                hand = 0 if poses[start, obj_idx, 0].item() < 0. else 1,
                note_idx = obj_idx,
                note_name = names[obj_idx],
                finger_hint = self.finger_hint,
                start_step = start,
                hold_steps = hold,
                end_step = min(num_steps, start + hold + self.post_pad_steps)
            ))

        events.sort(key = lambda ev: (ev.start_step, ev.hand, ev.note_idx))
        goals = to_tensor(raw_signals['goal_poses']) if 'goal_poses' in raw_signals else poses[-1].clone()
        return dict(events = events, object_poses = poses, goal_poses = goals, target_positions = poses[0].clone())

# physics params, domain randomization & Metal GPU world tables

@dataclass
class PhysicsParams:
    piano_dx: float = 0.
    piano_dy: float = 0.
    piano_dz: float = 0.
    piano_yaw: float = 0.
    key_stiffness_scale: float = 1.
    key_damping_scale: float = 1.
    wrist_kp_scale: float = 1.
    finger_kp_scale: float = 1.
    hand_damping_scale: float = 1.
    action_latency: int = 0
    finger_bias: tuple[float, ...] = (0.,) * N_FINGERS_TOTAL
    obs_noise_std: float = 0.

    def to_dict(self):
        return asdict(self) | dict(finger_bias = list(self.finger_bias))

    @classmethod
    def from_dict(cls, data):
        return cls(**{key: tuple(val) if key == 'finger_bias' else val for key, val in data.items()})

    def copy(self, **updates):
        if 'finger_bias' in updates and not isinstance(updates['finger_bias'], tuple):
            updates['finger_bias'] = tuple(updates['finger_bias'])
        return replace(self, **updates)

@dataclass
class DomainRandRange:
    piano_dx: float = 0.0025
    piano_dy: float = 0.0025
    piano_dz: float = 0.0018
    piano_yaw: float = 0.008
    key_stiffness_scale: float = 0.25
    key_damping_scale: float = 0.20
    wrist_kp_scale: float = 0.20
    finger_kp_scale: float = 0.20
    hand_damping_scale: float = 0.20
    finger_bias_std: float = 0.015
    latency_choices: tuple[int, ...] = (0, 1)
    obs_noise_std: float = 0.0012

    @classmethod
    def zero(cls):
        return cls(**{key: 0. for key in GLOBAL_KEYS}, finger_bias_std = 0., latency_choices = (0,), obs_noise_std = 0.)

    def scaled(self, factor, latency_choices = None):
        updates = {key: getattr(self, key) * factor for key in GLOBAL_KEYS}
        return replace(
            self,
            **updates,
            finger_bias_std = self.finger_bias_std * factor,
            latency_choices = default(latency_choices, self.latency_choices)
        )

class SimEditConfig:
    def __init__(self, n_events, default_target_ang = 0.072):
        self.n_events = n_events
        self.event_hit_boost = ones(n_events)
        self.event_extra_boost = ones(n_events)
        self.event_target_ang = full((n_events,), default_target_ang)
        self.event_sample_weight = ones(n_events)
        self.event_xy_nudge = zeros((n_events, 2))
        self.event_z_nudge = zeros(n_events)

    def as_tensors(self, device = 'cpu'):
        keys = ('hit_boost', 'extra_boost', 'target_ang', 'xy_nudge', 'z_nudge')
        return tree_map_tensor_to_device({k: getattr(self, f'event_{k}') for k in keys}, torch.device(device))

def sample_world_params(center, dr, nworld, gen = None):
    batch = dict()
    for key, lo, hi in PARAM_BOUNDS:
        val = getattr(center, key)
        half = getattr(dr, key)
        raw = full((nworld,), val) if half <= 0. else uniform((nworld,), val - half, val + half, generator = gen)
        batch[key] = raw.clamp(lo, hi)

    finger_bias = repeat(tensor(center.finger_bias, dtype = torch.float32), 'f -> w f', w = nworld).clone()
    if dr.finger_bias_std > 0.:
        finger_bias = finger_bias + uniform_like(finger_bias, -dr.finger_bias_std, dr.finger_bias_std, generator = gen)

    choices = tensor(dr.latency_choices, dtype = torch.long)
    batch['finger_bias'] = finger_bias
    batch['latency'] = choices[torch.randint(0, len(choices), (nworld,), generator = gen)]
    return batch

def apply_body_world_params_to_engine(
    engine,
    model,
    params_batch,
    body_name = 'piano_frame',
    n_env_dofs = N_KEYS,
    n_hand_dofs = None,
    pose_keys = ('piano_dx', 'piano_dy', 'piano_dz', 'piano_yaw'),
    stiff_key = 'key_stiffness_scale',
    damp_key = 'key_damping_scale',
    wrist_act_idxs = WRIST_ACT_IDXS,
    finger_act_idxs = FINGER_ACT_IDXS,
    act_prm_width = 6
):
    """Apply batched per-world pose, stiffness, damping & PD gains for any bimanual instrument/task body."""
    w = engine.nworld
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name) if exists(body_name) else -1

    def tile(arr, pattern):
        return repeat(to_tensor(arr), pattern, w = w).clone()

    body_pos = tile(model.body_pos, 'n c -> w n c')
    body_quat = tile(model.body_quat, 'n c -> w n c')

    if body_id >= 0:
        for axis, key in enumerate(pose_keys[:3]):
            body_pos[:, body_id, axis] += params_batch[key]
        body_quat[:, body_id] = yaw_to_quat(params_batch[pose_keys[3]])

    jnt_stiffness = tile(model.jnt_stiffness, 'n -> w n')
    dof_damping = tile(model.dof_damping, 'n -> w n')
    if n_env_dofs > 0:
        jnt_stiffness[:, :n_env_dofs] = einx.multiply('w k, w -> w k', jnt_stiffness[:, :n_env_dofs], params_batch[stiff_key])
        dof_damping[:, :n_env_dofs] = einx.multiply('w k, w -> w k', dof_damping[:, :n_env_dofs], params_batch[damp_key])
    hand_end = n_env_dofs + n_hand_dofs if exists(n_hand_dofs) else model.nv
    dof_damping[:, n_env_dofs:hand_end] = einx.multiply(
        'w d, w -> w d', dof_damping[:, n_env_dofs:hand_end], params_batch['hand_damping_scale']
    )

    act_gain = tile(model.actuator_gainprm[:, :act_prm_width], 'u p -> w u p')
    act_bias = tile(model.actuator_biasprm[:, :act_prm_width], 'u p -> w u p')
    for idxs, key in ((wrist_act_idxs, 'wrist_kp_scale'), (finger_act_idxs, 'finger_kp_scale')):
        act_gain[:, idxs, 0] = einx.multiply('w u, w -> w u', act_gain[:, idxs, 0], params_batch[key])
        act_bias[:, idxs, 1] = einx.multiply('w u, w -> w u', act_bias[:, idxs, 1], params_batch[key])

    engine.set_world_tables(
        to_numpy(arange(w)),
        body_pos = to_numpy(body_pos),
        body_quat = to_numpy(body_quat),
        jnt_stiffness = to_numpy(jnt_stiffness),
        dof_damping = to_numpy(dof_damping),
        act_gainprm = to_numpy(act_gain),
        act_biasprm = to_numpy(act_bias)
    )
    engine.flush_world_tables()

def apply_world_params_to_engine(engine, model, params_batch, n_keys = N_KEYS, act_prm_width = 6):
    apply_body_world_params_to_engine(
        engine, model, params_batch,
        body_name = 'piano_frame', n_env_dofs = n_keys,
        pose_keys = ('piano_dx', 'piano_dy', 'piano_dz', 'piano_yaw'),
        stiff_key = 'key_stiffness_scale', damp_key = 'key_damping_scale',
        act_prm_width = act_prm_width
    )

# task events, piano layout, onset scoring & 14-D -> 20-D synergy mapping

@dataclass(frozen = True)
class NoteEvent:
    hand: int
    note_idx: int
    note_name: str
    finger_hint: int
    start_step: int
    hold_steps: int
    end_step: int

@dataclass
class ScoreEval:
    total_notes: int
    hit_notes: int
    missed_notes: int
    extra_notes: int
    wrong_notes: int
    f1_score: float
    missed_event_indices: list[int]
    extra_onsets: list[tuple[int, int]]

class RolloutTrace(NamedTuple):
    actions_sent: Tensor
    qpos: Tensor
    qvel: Tensor
    key_angles: Tensor

def piano_layout(
    white_pitch = 0.0235,
    white_body_yz = (0.060, 0.020),
    white_strike_yz = (0.030, 0.028),
    black_body_yz = (0.082, 0.032),
    black_strike_yz = (0.070, 0.040)
):
    n_white = int((~IS_BLACK).sum().item())
    x_left = -0.5 * (n_white - 1) * white_pitch
    body_pos = zeros((N_KEYS, 3))
    strike_pos = zeros((N_KEYS, 3))
    white_idx = 0

    for key_idx, midi in enumerate(range(MIDI_START, MIDI_END + 1)):
        if (midi % 12) in WHITE_PCS:
            x = x_left + white_idx * white_pitch
            white_idx += 1
            body_yz, strike_yz = white_body_yz, white_strike_yz
        else:
            x = x_left + (white_idx - 0.5) * white_pitch
            body_yz, strike_yz = black_body_yz, black_strike_yz

        body_pos[key_idx] = tensor([x, *body_yz])
        strike_pos[key_idx] = tensor([x, *strike_yz])

    return dict(body_pos = body_pos, strike_pos = strike_pos, is_black = IS_BLACK.clone())

def extract_key_presses(
    key_angles,
    press_thresh = KEY_PRESS_THRESH,
    release_thresh = 0.024,
    refractory = 3,
    min_strike_vel = 0.25,
    ctrl_dt = CTRL_DT
):
    """Extract piano key presses gated by hammer-escapement strike velocity."""
    angles = to_tensor(key_angles)
    num_steps = size(angles, '[t] k')
    presses = []

    def struck_fast_enough(step, key_idx):
        if min_strike_vel <= 0.:
            return True
        lo = max(0, step - 3)
        hi = min(num_steps - 1, step + 1)
        seg = angles[lo : hi + 1, key_idx]
        dq = (seg[1:] - seg[:-1]).max().item() / ctrl_dt if len(seg) > 1 else angles[step, key_idx].item() / ctrl_dt
        return dq >= min_strike_vel

    for key_idx in (angles >= press_thresh).any(dim = 0).nonzero(as_tuple = True)[0].tolist():
        col = angles[:, key_idx]
        high = (col >= press_thresh).tolist()
        low = (col <= release_thresh).tolist()
        start = None
        last_onset = -refractory - 1

        for step in range(num_steps):
            if not exists(start) and high[step] and (step - last_onset) >= refractory:
                if struck_fast_enough(step, key_idx):
                    start = step
                    last_onset = step
            elif exists(start) and low[step]:
                presses.append((start, step, key_idx, col[start : step + 1].max().item()))
                start = None

        if exists(start):
            presses.append((start, num_steps - 1, key_idx, col[start:].max().item()))

    return sorted(presses, key = lambda item: (item[0], item[2]))

def detect_key_onsets(key_angles, press_thresh = KEY_PRESS_THRESH, release_thresh = 0.024, refractory = 3):
    return [(onset, k) for onset, _, k, _ in extract_key_presses(key_angles, press_thresh, release_thresh, refractory)]

def match_onsets(onsets, events, onset_tol_steps = 5):
    used = [False] * len(onsets)
    missed_indices = []
    hit = 0

    for event_idx, ev in enumerate(events):
        lo = ev.start_step - onset_tol_steps
        hi = ev.start_step + ev.hold_steps + onset_tol_steps
        candidates = [
            (abs(step - ev.start_step), onset_idx)
            for onset_idx, (step, key_idx) in enumerate(onsets)
            if not used[onset_idx] and key_idx == ev.note_idx and lo <= step <= hi
        ]
        if candidates:
            used[min(candidates)[1]] = True
            hit += 1
        else:
            missed_indices.append(event_idx)

    extra_onsets = [onsets[idx] for idx, matched in enumerate(used) if not matched]
    missed = len(missed_indices)
    extra = len(extra_onsets)
    denom = 2 * hit + missed + extra

    return ScoreEval(
        total_notes = len(events),
        hit_notes = hit,
        missed_notes = missed,
        extra_notes = extra,
        wrong_notes = missed + extra,
        f1_score = (2. * hit / denom) if denom > 0 else 0.,
        missed_event_indices = missed_indices,
        extra_onsets = extra_onsets
    )

def evaluate_performance(key_angles, events, onset_tol_steps = 5):
    return match_onsets(detect_key_onsets(key_angles), events, onset_tol_steps = onset_tol_steps)

def act_to_norm(action):
    act = to_tensor(action)
    return ((act - ACT_MID.to(act.device)) / ACT_HALF.to(act.device)).clamp(-1., 1.)

def synergy_1h_to_ctrl_20(
    action_14,                                  # (... 14)
    wrist_pitch = 0.06,
    finger_flex_base = 0.14,
    finger_flex_slope = 0.52,
    finger_flex_offset = 0.15,
    finger_flex_bounds = (0., 1.35),
    thumb_flex_base = -0.08,
    thumb_flex_slope = 0.30,
    thumb_flex_bounds = (-0.65, 0.65)
):
    """map 14-D hand synergy ([0:4] arm+wrist, [4] th_base, [5:9] abduct, [9] th_press, [10:14] press) -> 20-D ctrl"""

    act = action_14 if is_tensor(action_14) else to_tensor(action_14)
    wrist = cat((act[..., :4], torch.full_like(act[..., :1], wrist_pitch)), dim = -1)

    press = act[..., 10:14]
    flex = (finger_flex_base + finger_flex_slope * (press + finger_flex_offset).clamp(min = 0.)).clamp(*finger_flex_bounds)
    fingers = rearrange(stack((act[..., 5:9], press, flex), dim = -1), '... f j -> ... (f j)')

    th_press = act[..., 9:10]
    th_flex = (thumb_flex_base + thumb_flex_slope * th_press).clamp(*thumb_flex_bounds)
    thumb = cat((act[..., 4:5], th_press, th_flex), dim = -1)
    return cat((wrist, fingers, thumb), dim = -1)

def synergy_2h_to_ctrl_40(action_28, finger_bias_10 = None):
    act = action_28 if is_tensor(action_28) else to_tensor(action_28)
    ctrl = cat((synergy_1h_to_ctrl_20(act[..., :N_ACT_1H]), synergy_1h_to_ctrl_20(act[..., N_ACT_1H:])), dim = -1)

    if exists(finger_bias_10):
        bias = finger_bias_10 if is_tensor(finger_bias_10) else to_tensor(finger_bias_10)
        ctrl = ctrl.clone()
        ctrl[..., PRESS_DOFS_10.to(ctrl.device)] += bias.to(dtype = ctrl.dtype, device = ctrl.device)

    return ctrl

# Menagerie Shadow Hands MJCF builder (Jinja2 templates)

class KeyGeom(NamedTuple):
    stiffness: float
    half_len: float
    half_width: float
    spring_ref: str

class ShadowHandSceneBuilder:
    forearm_tilt_deg = -6.
    arm_base_kp = 680.
    arm_base_damp = 24.
    default_joint_gain = (7.0, 0.20)
    thumb_weld_tilt = 0.22
    finger_weld_tilt = 0.26
    wrist_armature = 0.004
    finger_armature = 0.002
    key_base_damp = 0.018
    black_key = KeyGeom(0.42, 0.036, 0.0060, '-0.05')
    white_key = KeyGeom(0.45, 0.055, 0.0106, '-0.06')
    cam_top = ((0., -0.07, 0.56), (0., 0., 0.02))
    cam_hero = ((0., -0.49, 0.49), (0., 0.03, 0.02))
    slide_specs = (('tx', '1 0 0', '-0.22 0.22'), ('ty', '0 1 0', '-0.10 0.10'), ('tz', '0 0 1', '-0.055 0.065'))
    assets_dir = None
    menagerie_url = 'https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/shadow_hand/'
    joint_gains = dict(
        wrist_y = (24.0, 1.20),
        wrist_x = (24.0, 1.20),
        thbase = (7.0, 0.24),
        thproximal = (11.5, 0.30),
        thmiddle = (7.0, 0.22),
        knuckle = (6.5, 0.22),
        proximal = (11.5, 0.30),
        middle_distal = (7.5, 0.22)
    )

    def __init__(self, assets_dir = None, **overrides):
        if exists(assets_dir):
            self.assets_dir = assets_dir
        apply_overrides(self, overrides)

    def ensure_assets(self):
        if exists(self.assets_dir):
            root = Path(self.assets_dir).resolve()
        elif (ASSETS_DIR / 'left_hand.xml').exists() and (ASSETS_DIR / 'right_hand.xml').exists():
            return ASSETS_DIR
        else:
            root = Path.home() / '.cache' / 'humanhand2sim' / 'shadow_hand'

        mesh_dir = root / 'assets'
        mesh_dir.mkdir(parents = True, exist_ok = True)

        for xml_name in ('left_hand.xml', 'right_hand.xml'):
            xml_path = root / xml_name
            if not xml_path.exists():
                urllib.request.urlretrieve(self.menagerie_url + xml_name, xml_path)

            for mesh in ET.parse(xml_path).getroot().findall('.//mesh'):
                fname = mesh.attrib.get('file', '')
                if fname and not (mesh_dir / fname).exists():
                    urllib.request.urlretrieve(f'{self.menagerie_url}assets/{fname}', mesh_dir / fname)

        return root

    def _forearm_quat_str(self):
        rot_palm = tensor([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]], dtype = torch.float64)
        rot_wz = tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype = torch.float64)
        rad = math.radians(self.forearm_tilt_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_tilt = tensor([[1., 0., 0.], [0., c, -s], [0., s, c]], dtype = torch.float64)

        quat = np.zeros(4, dtype = np.float64)
        mujoco.mju_mat2Quat(quat, to_numpy(rot_tilt @ rot_palm @ rot_wz.T).reshape(-1))
        return ' '.join(f'{v:.6f}' for v in quat)

    @staticmethod
    def _extract_default_joints(root):
        defaults = dict()

        def walk(node, inherited):
            joint = node.find('joint')
            current = inherited | (joint.attrib if exists(joint) else dict())
            if 'class' in node.attrib:
                defaults[node.attrib['class']] = current
            for child in node.findall('default'):
                walk(child, current)

        default_root = root.find('default')
        if exists(default_root):
            walk(default_root, dict())
        return defaults

    @staticmethod
    def _weld_joint(body, joint, tilt):
        body.remove(joint)
        if not exists(tilt):
            return

        quat = np.array([math.cos(0.5 * tilt), math.sin(0.5 * tilt), 0., 0.], dtype = np.float64)
        if 'quat' in body.attrib:
            old = np.fromstring(body.attrib['quat'], sep = ' ')
            merged = np.zeros(4, dtype = np.float64)
            mujoco.mju_mulQuat(merged, old / np.linalg.norm(old), quat)
            quat = merged
        body.set('quat', ' '.join(f'{v:.6f}' for v in quat))

    @staticmethod
    def _lookat_xyaxes(pos, target):
        z = tensor(pos, dtype = torch.float64) - tensor(target, dtype = torch.float64)
        z = z / z.norm()
        x = torch.linalg.cross(tensor([0., 0., 1.], dtype = torch.float64), z)
        x = x / x.norm()
        return ' '.join(f'{v.item():.6f}' for v in cat((x, torch.linalg.cross(z, x))))

    @staticmethod
    def _collect_meshes(root, prefix):
        meshes = []
        rename = dict()
        for mesh in root.find('asset').findall('mesh'):
            fname = mesh.attrib['file']
            old_name = mesh.attrib.get('name', Path(fname).stem)
            new_name = f'{prefix}_{old_name}'
            rename[old_name] = new_name
            meshes.append(dict(name = new_name, file = fname, scale = mesh.attrib.get('scale', '0.001 0.001 0.001')))
        return meshes, rename

    def _patch_hand_bodies(self, mount, prefix, mesh_rename):
        weld_tilts = {
            f'{prefix}_LFJ5': None,
            f'{prefix}_THJ3': None,
            f'{prefix}_THJ1': self.thumb_weld_tilt,
            **{f'{prefix}_{f}J1': self.finger_weld_tilt for f in ('FF', 'MF', 'RF', 'LF')}
        }
        distal_specs = {
            f'{prefix}_thdistal': (0, '0 -0.003 0.024', '0.0058'),
            **{f'{prefix}_{f}distal': (i, '0 -0.002 0.022', '0.0054') for i, f in enumerate(('ff', 'mf', 'rf', 'lf'), 1)}
        }

        for body in mount.iter('body'):
            for joint in list(body.findall('joint')):
                jname = joint.attrib.get('name', '')
                if jname in weld_tilts:
                    self._weld_joint(body, joint, weld_tilts[jname])

            for geom in list(body.findall('geom')):
                cls = geom.attrib.get('class', '')
                if cls == 'plastic_visual':
                    geom.attrib.pop('class', None)
                    geom.attrib.update(
                        type = 'mesh', mesh = mesh_rename[geom.attrib['mesh']], contype = '0',
                        conaffinity = '0', group = '0', material = f"shadow_{geom.attrib.get('material', 'black')}"
                    )
                elif cls == 'plastic_collision':
                    body.remove(geom)

            bname = body.attrib.get('name', '')
            if bname in distal_specs:
                finger_idx, tip_pos, tip_rad = distal_specs[bname]
                ET.SubElement(body, 'geom', dict(
                    name = f'{prefix}_tip_col_{finger_idx}', type = 'sphere', pos = tip_pos, size = tip_rad,
                    rgba = '0.14 0.72 0.62 0.0', group = '3', contype = '1', conaffinity = '2',
                    mass = '0.002', friction = '1.0 0.04 0.04'
                ))
                ET.SubElement(body, 'site', dict(
                    name = f'{prefix}_tip_site_{finger_idx}', pos = tip_pos, size = '0.0035',
                    rgba = '0.14 0.72 0.62 0.0', group = '4'
                ))

    def _configure_joints_and_actuators(self, mount, prefix, joint_defaults, params, arm_kp):
        joint_meta = dict()
        for joint in mount.iter('joint'):
            cls = joint.attrib.pop('class', None)
            if not exists(cls):
                continue

            for key, val in joint_defaults.get(cls, dict()).items():
                if key not in joint.attrib and key not in ('damping', 'frictionloss', 'armature'):
                    joint.set(key, val)

            _, base_damp = self.joint_gains.get(cls, self.default_joint_gain)
            armature = self.wrist_armature if cls.startswith('wrist') else self.finger_armature
            damp = base_damp * params.hand_damping_scale
            joint.attrib.update(limited = 'true', damping = f'{damp:.5f}', armature = f'{armature:.3f}')
            joint.attrib.pop('frictionloss', None)
            joint_meta[joint.attrib['name']] = (cls, joint.attrib['range'])

        actuators = [
            dict(name = f'{prefix}_A_{axis_name}', joint = f'{prefix}_{axis_name}', kp = arm_kp, ctrlrange = rng)
            for axis_name, _, rng in self.slide_specs
        ]
        for suffix in HAND_JNT_SUFFIXES[len(self.slide_specs):]:
            cls, rng = joint_meta[f'{prefix}_{suffix}']
            kp_scale = params.wrist_kp_scale if cls.startswith('wrist') else params.finger_kp_scale
            actuators.append(dict(
                name = f'{prefix}_A_{suffix}', joint = f'{prefix}_{suffix}',
                kp = self.joint_gains[cls][0] * kp_scale, ctrlrange = rng
            ))
        return actuators

    def _build_hand_subtree(self, xml_path, side, base_pos, params):
        root = ET.parse(xml_path).getroot()
        prefix = 'rh' if side == 'right' else 'lh'
        joint_defaults = self._extract_default_joints(root)
        meshes, mesh_rename = self._collect_meshes(root, prefix)

        forearm = root.find('worldbody').find(f"body[@name='{prefix}_forearm']")
        forearm.attrib.update(pos = '0 0 0', quat = self._forearm_quat_str())
        forearm.attrib.pop('childclass', None)
        inertial = forearm.find('inertial')
        if exists(inertial):
            inertial.attrib.update(mass = '0.28', diaginertia = '0.0014 0.0014 0.0008')

        arm_kp = self.arm_base_kp * params.wrist_kp_scale
        arm_damp = self.arm_base_damp * params.hand_damping_scale
        mount_pos = ' '.join(f'{v:.5f}' for v in base_pos)
        mount = ET.Element('body', dict(name = f'{prefix}_mount', pos = mount_pos))
        for axis_name, vec, rng in self.slide_specs:
            ET.SubElement(mount, 'joint', dict(
                name = f'{prefix}_{axis_name}', type = 'slide', axis = vec, range = rng,
                limited = 'true', damping = f'{arm_damp:.4f}', armature = '0.04'
            ))
        mount.append(forearm)

        self._patch_hand_bodies(mount, prefix, mesh_rename)
        actuators = self._configure_joints_and_actuators(mount, prefix, joint_defaults, params, arm_kp)
        return meshes, ET.tostring(mount, encoding = 'unicode'), actuators

    def _piano_key_specs(self, key_pos, params):
        damping = self.key_base_damp * params.key_damping_scale
        specs = []
        for idx in range(N_KEYS):
            x, y, z = (v.item() for v in key_pos[idx])
            is_black = IS_BLACK[idx].item()
            geom = self.black_key if is_black else self.white_key
            specs.append(dict(
                idx = idx, x = x, y = y, z = z, is_black = is_black, damping = damping,
                stiffness = geom.stiffness * params.key_stiffness_scale, half_len = geom.half_len,
                half_width = geom.half_width, spring_ref = geom.spring_ref,
                material = 'ebony_key' if is_black else 'ivory_key'
            ))
        return specs

    def build_xml(
        self,
        params = None,
        key_positions_override = None,
        template_name = 'bimanual_shadow_piano.xml.j2',
        model_name = 'bimanual_shadow_piano',
        extra_context = None
    ):
        params = default(params, PhysicsParams())
        key_pos = to_tensor(default(key_positions_override, piano_layout()['body_pos']))
        assets_root = self.ensure_assets()

        lh_meshes, lh_body, lh_acts = self._build_hand_subtree(assets_root / 'left_hand.xml', 'left', HAND_BASE_POS[0], params)
        rh_meshes, rh_body, rh_acts = self._build_hand_subtree(assets_root / 'right_hand.xml', 'right', HAND_BASE_POS[1], params)
        quat_pf = yaw_to_quat(tensor([params.piano_yaw]))[0]

        context = dict(
            model_name = model_name,
            mesh_dir = assets_root / 'assets',
            sim_dt = SIM_DT,
            cam_top_pos = ' '.join(f'{v:.3f}' for v in self.cam_top[0]),
            cam_top_xyaxes = self._lookat_xyaxes(*self.cam_top),
            cam_hero_pos = ' '.join(f'{v:.3f}' for v in self.cam_hero[0]),
            cam_hero_xyaxes = self._lookat_xyaxes(*self.cam_hero),
            meshes = [*lh_meshes, *rh_meshes],
            actuators = [*lh_acts, *rh_acts],
            lh_body = lh_body,
            rh_body = rh_body,
            piano_pos = f'{params.piano_dx:.5f} {params.piano_dy:.5f} {params.piano_dz:.5f}',
            piano_quat = ' '.join(f'{v.item():.6f}' for v in quat_pf),
            keys = self._piano_key_specs(key_pos, params)
        ) | default(extra_context, dict())
        return TEMPLATE_ENV.get_template(template_name).render(**context)

def build_shadow_xml(
    params = None,
    key_positions_override = None,
    template_name = 'bimanual_shadow_piano.xml.j2',
    model_name = 'bimanual_shadow_piano',
    extra_context = None
):
    return ShadowHandSceneBuilder().build_xml(
        params = params,
        key_positions_override = key_positions_override,
        template_name = template_name,
        model_name = model_name,
        extra_context = extra_context
    )

def build_shadow_model(
    params = None,
    key_positions_override = None,
    template_name = 'bimanual_shadow_piano.xml.j2',
    model_name = 'bimanual_shadow_piano',
    extra_context = None
):
    xml = build_shadow_xml(params, key_positions_override, template_name, model_name, extra_context)
    return mujoco.MjModel.from_xml_string(xml)

def get_tip_geom_ids(model):
    ids = [
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{p}_tip_col_{f}') for f in range(N_FINGERS)]
        for p in ('lh', 'rh')
    ]
    return tensor(ids, dtype = torch.long)

# differentiable batched fingertip FK along the 10 ancestor chains

class JointStep(NamedTuple):
    jnt_type: int
    local_qpos: int
    axis_idx: int
    skew_idx: int
    skew_sq_idx: int

class ChainLink(NamedTuple):
    pos_idx: int | None
    rot_idx: int | None
    joints: list[JointStep]

def _skew(axis):
    z = torch.zeros_like(axis[0])
    return stack((stack((z, -axis[2], axis[1])), stack((axis[2], z, -axis[0])), stack((-axis[1], axis[0], z))))

class ShadowKinematics(Module):
    """Differentiable batched PyTorch FK for Shadow Hand fingertips and optional attached tool/instrument sites."""

    def __init__(self, model, hand_dof_start = None, site_names = (), axis_eps = 1e-12, rot_eps = 1e-6):
        super().__init__()
        self.tip_geom_ids = get_tip_geom_ids(model)
        lh_tx_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'lh_tx')
        dof_start = default(hand_dof_start, int(model.jnt_qposadr[lh_tx_id]))

        vecs = []
        mats = []

        def add(store, arr):
            store.append(to_tensor(arr))
            return len(store) - 1

        def build_chain(body_id, local_offset):
            chain = []
            while body_id != 0:
                jnt_adr = int(model.body_jntadr[body_id])
                jnt_num = int(model.body_jntnum[body_id])
                joints = []

                for jnt_id in range(jnt_adr, jnt_adr + jnt_num):
                    axis = to_tensor(model.jnt_axis[jnt_id])
                    axis = axis / (axis.norm() + axis_eps)
                    skew = _skew(axis)
                    joints.append(JointStep(
                        jnt_type = int(model.jnt_type[jnt_id]),
                        local_qpos = int(model.jnt_qposadr[jnt_id]) - dof_start,
                        axis_idx = add(vecs, axis),
                        skew_idx = add(mats, skew),
                        skew_sq_idx = add(mats, skew @ skew)
                    ))

                body_pos = to_tensor(model.body_pos[body_id])
                rot_buf = np.zeros(9, dtype = np.float64)
                mujoco.mju_quat2Mat(rot_buf, model.body_quat[body_id])
                rot_fix = to_tensor(rot_buf.reshape(3, 3))

                chain.append(ChainLink(
                    pos_idx = add(vecs, body_pos) if (body_pos != 0.).any().item() else None,
                    rot_idx = add(mats, rot_fix) if (rot_fix - eye(3)).abs().max().item() > rot_eps else None,
                    joints = joints
                ))
                body_id = int(model.body_parentid[body_id])

            chain.reverse()
            return chain, add(vecs, local_offset)

        self.chains = [
            build_chain(int(model.geom_bodyid[gid]), model.geom_pos[gid])
            for gid in self.tip_geom_ids.reshape(-1).tolist()
        ]
        self.site_ids = tensor(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in site_names],
            dtype = torch.long
        )
        self.site_chains = [
            build_chain(int(model.site_bodyid[sid]), model.site_pos[sid])
            for sid in self.site_ids.tolist()
        ]

        self.register_buffer('eye3', eye(3))
        self.register_buffer('vecs', stack(vecs))
        self.register_buffer('mats', stack(mats))

    def _eval_chains(self, q_flat, chains):
        batch = size(q_flat, '[b] d')
        eye_b = repeat(self.eye3, 'i j -> b i j', b = batch)
        slide_t = int(mujoco.mjtJoint.mjJNT_SLIDE)
        hinge_t = int(mujoco.mjtJoint.mjJNT_HINGE)
        pts = []

        for chain, offset_idx in chains:
            pos = zeros((batch, 3), dtype = q_flat.dtype, device = q_flat.device)
            rot = eye_b.clone()

            for link in chain:
                if exists(link.pos_idx):
                    pos = pos + rot @ self.vecs[link.pos_idx]
                if exists(link.rot_idx):
                    rot = rot @ self.mats[link.rot_idx]

                for joint in link.joints:
                    val = q_flat[:, joint.local_qpos]
                    if joint.jnt_type == slide_t:
                        pos = pos + einsum(rot, self.vecs[joint.axis_idx], val, 'b i j, j, b -> b i')
                    elif joint.jnt_type == hinge_t:
                        s = rearrange(val.sin(), 'b -> b 1 1')
                        c = rearrange(1. - val.cos(), 'b -> b 1 1')
                        rot = torch.bmm(rot, eye_b + s * self.mats[joint.skew_idx] + c * self.mats[joint.skew_sq_idx])

            pts.append(pos + rot @ self.vecs[offset_idx])

        return stack(pts, dim = 1)

    def eval_sites(self, q_hand):               # (* 40) -> (* s 3)
        q_flat, unpack = pack_with_inverse(q_hand, '* d')
        return unpack(self._eval_chains(q_flat, self.site_chains), '* s c')

    def forward(self, q_hand):                  # (* 40) -> (* 2 5 3)
        q_flat, unpack = pack_with_inverse(q_hand, '* d')
        tips = self._eval_chains(q_flat, self.chains)
        return unpack(rearrange(tips, 'b (h f) c -> b h f c', h = N_HANDS), '* h f c')

# damped least-squares fingertip IK, rollout & rendering

class ShadowHandIK:
    n_iters = 24
    finger_dx_offsets = (-0.055, -0.033, -0.011, 0.011, 0.033)
    white_z_thresh = 0.030
    wrist_y_offset = 0.045
    wrist_y_bounds = (-0.075, 0.075)
    white_ref_z = 0.004
    black_ref_z = 0.014
    white_init_z = -0.010
    black_init_z = 0.004
    thumb_ref_press = 0.85
    finger_ref_press = 0.72
    thumb_init_press = 0.75
    finger_init_press = 0.65
    thumb_idle_press = 0.05
    finger_idle_press = -0.24
    reg_weights = (0.05, 0.15, 4., 4., 1., 0.15)
    reg_scale = 1e-3
    damping_eps = 1e-5
    fd_eps = 1e-4
    tol_m = 4e-4
    step_clip = 0.18

    def __init__(self, n_iters = 24, **overrides):
        self.n_iters = n_iters
        apply_overrides(self, overrides)

    def solve(self, model, data, hand, active_finger, target_xyz, a_init = None, n_iters = None):
        prefix = 'lh' if hand == 0 else 'rh'
        dof_off = HAND_DOF_START + hand * N_DOFS_1H
        base_x = HAND_BASE_POS[hand][0]
        target = to_tensor(target_xyz, dtype = torch.float64)

        press_idx = 9 + active_finger
        abduct_idx = 4 if active_finger == 0 else 4 + active_finger
        free_dofs = tensor([0, 1, 2, 3, abduct_idx, press_idx], dtype = torch.long)
        low_64 = ACT_LOW_1H.double()
        high_64 = ACT_HIGH_1H.double()
        reg = tensor(self.reg_weights, dtype = torch.float64) * self.reg_scale
        is_white = target[2].item() < self.white_z_thresh
        hand_sign = 1 if hand == 1 else -1

        act_ref = NEUTRAL_ACT_1H.double().clone()
        act_ref[0] = (target[0] - base_x - self.finger_dx_offsets[active_finger] * hand_sign).clamp(low_64[0], high_64[0])
        act_ref[1] = (target[1] - self.wrist_y_offset).clamp(*self.wrist_y_bounds)
        act_ref[2] = self.white_ref_z if is_white else self.black_ref_z
        act_ref[press_idx] = self.thumb_ref_press if active_finger == 0 else self.finger_ref_press

        if exists(a_init):
            act = to_tensor(a_init, dtype = torch.float64).clone()
        else:
            act = act_ref.clone()
            act[2] = self.white_init_z if is_white else self.black_init_z
            act[press_idx] = self.thumb_init_press if active_finger == 0 else self.finger_init_press

        for finger in range(N_FINGERS):
            if finger != active_finger:
                act[9 + finger] = self.thumb_idle_press if finger == 0 else self.finger_idle_press

        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{prefix}_tip_site_{active_finger}')
        jac_buf = np.zeros((3, model.nv), dtype = np.float64)

        for _ in range(default(n_iters, self.n_iters)):
            ctrl_20 = synergy_1h_to_ctrl_20(act)
            data.qpos[dof_off : dof_off + N_DOFS_1H] = to_numpy(ctrl_20)
            mujoco.mj_fwdPosition(model, data)

            err = target - to_tensor(data.site_xpos[site_id], dtype = torch.float64)
            if err.norm().item() < self.tol_m:
                break

            mujoco.mj_jacSite(model, data, jac_buf, None, site_id)
            perturbed = repeat(act, 'a -> k a', k = len(free_dofs)).clone()
            perturbed[arange(len(free_dofs)), free_dofs] += self.fd_eps
            syn_jac = rearrange((synergy_1h_to_ctrl_20(perturbed) - ctrl_20) / self.fd_eps, 'k d -> d k')

            jac = to_tensor(jac_buf[:, dof_off : dof_off + N_DOFS_1H], dtype = torch.float64) @ syn_jac
            lhs = jac.T @ jac + torch.diag(reg + self.damping_eps)
            rhs = jac.T @ err + reg * (act_ref[free_dofs] - act[free_dofs])
            delta = torch.linalg.solve(lhs, rhs).clamp(-self.step_clip, self.step_clip)
            act[free_dofs] = (act[free_dofs] + delta).clamp(low_64[free_dofs], high_64[free_dofs])

        return act.float()

def solve_shadow_hand_ik(model, data, hand, active_finger, target_xyz, a_init = None, n_iters = 24):
    return ShadowHandIK(n_iters = n_iters).solve(model, data, hand, active_finger, target_xyz, a_init = a_init)

# batched Metal GPU multi-view camera rig (VisionSimba visual observations)

LH_TIP_VISION_RGB = (
    (0.10, 0.85, 0.95),
    (0.15, 0.65, 0.98),
    (0.18, 0.92, 0.68),
    (0.32, 0.50, 0.98),
    (0.55, 0.88, 0.98)
)
RH_TIP_VISION_RGB = (
    (0.98, 0.30, 0.25),
    (0.98, 0.58, 0.16),
    (0.98, 0.84, 0.18),
    (0.95, 0.34, 0.68),
    (0.98, 0.48, 0.45)
)
VISION_EXCLUDE_PREFIXES = (
    'gk_col', 'g_stop_col', 'g_bow_col', 'bow_stick_col', 'bow_frog_col', 'rh_bow_hair_col'
)

class ShadowVisionRig:
    """World-batched Metal/MLX multi-view camera renderer for VisionSimba observations."""

    def __init__(
        self,
        model,
        engine,
        *,
        cameras = DEFAULT_VISION_CAMERAS,
        image_size = DEFAULT_VISION_SIZE,
        fovy = PIANO_VISION_FOVY,
        exclude_prefixes = VISION_EXCLUDE_PREFIXES,
        ambient = 0.42,
        diffuse = 0.52,
        headlight = 0.16
    ):
        height, width = image_size if isinstance(image_size, (tuple, list)) else (image_size, image_size)
        self.cameras = tuple(cameras) if isinstance(cameras, (tuple, list)) else (cameras,)
        self.image_size = (int(height), int(width))
        self.num_views = len(self.cameras)
        self.fovy = fovy

        geom_ids = []
        rgba_rows = []
        for gid in range(model.ngeom):
            if int(model.geom_type[gid]) not in SUPPORTED_GEOM_TYPES:
                continue
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
            if any(gname.startswith(pref) for pref in exclude_prefixes):
                continue

            if gname.startswith('lh_tip_col_'):
                rgb = LH_TIP_VISION_RGB[int(gname.split('_')[-1]) % N_FINGERS]
                rgba = np.array([*rgb, 1.0], dtype = np.float32)
            elif gname.startswith('rh_tip_col_'):
                rgb = RH_TIP_VISION_RGB[int(gname.split('_')[-1]) % N_FINGERS]
                rgba = np.array([*rgb, 1.0], dtype = np.float32)
            else:
                mat_id = int(model.geom_matid[gid])
                rgba = (
                    np.asarray(model.mat_rgba[mat_id], dtype = np.float32)
                    if mat_id >= 0 else np.asarray(model.geom_rgba[gid], dtype = np.float32)
                )
                if rgba[3] <= 0.01:
                    continue

            geom_ids.append(gid)
            rgba_rows.append(rgba)

        geom_rgba = np.stack(rgba_rows, axis = 0) if rgba_rows else np.zeros((0, 4), dtype = np.float32)
        cam_arg = self.cameras if len(self.cameras) > 1 else self.cameras[0]
        fovy_arg = fovy
        if isinstance(fovy, (tuple, list)) and len(self.cameras) == 1:
            fovy_arg = fovy[0]

        self.renderer = engine.make_renderer(
            model,
            camera = cam_arg,
            width = self.image_size[1],
            height = self.image_size[0],
            fovy = fovy_arg,
            geom_ids = geom_ids,
            geom_rgba = geom_rgba,
            ambient = ambient,
            diffuse = diffuse,
            headlight = headlight,
            sky_horizon = (0.14, 0.16, 0.20),
            sky_zenith = (0.08, 0.10, 0.13)
        )

    def render_uint8(self, engine) -> Tensor:
        rgb = self.renderer.render(engine)
        u8 = mx.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(mx.uint8)
        mx.eval(u8)
        arr = np.asarray(u8)
        if self.num_views == 1:
            arr = arr[:, None]
        # (W, V, H, W_img, 3) -> (W, V, 3, H, W_img) contiguous uint8
        return torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (0, 1, 4, 2, 3))))

def rollout_bimanual(
    model,
    params,
    step_fn,
    a_init,
    total_steps,
    *,
    hand_dof_start = HAND_DOF_START,
    n_env_dofs = N_KEYS,
    act_low = ACT_LOW,
    act_high = ACT_HIGH,
    synergy_fn = synergy_2h_to_ctrl_40,
    gen = None,
    vel_noise_mult = 5.,
    vision_fovy = PIANO_VISION_FOVY
):
    init_action = to_tensor(a_init).clamp(act_low, act_high)
    ctrl0 = synergy_fn(init_action)
    data = mujoco.MjData(model)
    data.qpos[hand_dof_start : hand_dof_start + len(ctrl0)] = to_numpy(ctrl0)
    mujoco.mj_forward(model, data)

    vis_cfg = getattr(step_fn, 'vision_config', None)
    vis_eng = vis_rig = None
    if exists(vis_cfg):
        vis_eng = BatchedEngine(model, nworld = 1)
        vis_rig = ShadowVisionRig(
            model, vis_eng,
            cameras = vis_cfg.get('cameras', DEFAULT_VISION_CAMERAS),
            image_size = vis_cfg.get('image_size', DEFAULT_VISION_SIZE),
            fovy = default(vis_cfg.get('fovy'), vision_fovy)
        )

    latency = max(0, params.action_latency)
    finger_bias = tensor(params.finger_bias, dtype = torch.float32)
    delay_queue = deque((init_action.clone() for _ in range(latency + 1)), maxlen = latency + 1)
    prev_act = init_action.clone()
    rows = []

    for step in range(total_steps):
        q_hand = to_tensor(data.qpos[hand_dof_start:])
        dq_hand = to_tensor(data.qvel[hand_dof_start:])
        if exists(gen) and params.obs_noise_std > 0.:
            q_hand = q_hand + torch.randn(q_hand.shape, generator = gen) * params.obs_noise_std
            dq_hand = dq_hand + torch.randn(dq_hand.shape, generator = gen) * (params.obs_noise_std * vel_noise_mult)

        if exists(vis_rig):
            vis_eng.set_state(
                np.asarray(data.qpos, dtype = np.float32)[None],
                np.asarray(data.qvel, dtype = np.float32)[None]
            )
            vis_obs = vis_rig.render_uint8(vis_eng)
            action = to_tensor(step_fn(step, q_hand, dq_hand, to_tensor(data.qpos[:n_env_dofs]), prev_act, vis_obs)).clamp(act_low, act_high)
        else:
            action = to_tensor(step_fn(step, q_hand, dq_hand, to_tensor(data.qpos[:n_env_dofs]), prev_act)).clamp(act_low, act_high)

        prev_act = action
        delay_queue.append(action)

        data.ctrl[:] = to_numpy(synergy_fn(delay_queue[0], finger_bias_10 = finger_bias))
        mujoco.mj_step(model, data, nstep = SUBSTEPS)
        rows.append((action, to_tensor(data.qpos), to_tensor(data.qvel), to_tensor(data.qpos[:n_env_dofs])))

    return RolloutTrace(*(stack(col) for col in zip(*rows)))

def rollout_shadow(model, params, step_fn, a_init, total_steps, gen = None, vel_noise_mult = 5.):
    return rollout_bimanual(model, params, step_fn, a_init, total_steps, gen = gen, vel_noise_mult = vel_noise_mult)

def render_shadow_frames(model, qpos_seq, camera = 'cam_top', width = 384, height = 288, stride = 2, max_steps = None):
    qpos_np = to_numpy(qpos_seq)
    t_end = min(len(qpos_np), default(max_steps, len(qpos_np)))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height = height, width = width)
    frames = []

    for step in range(0, t_end, max(1, stride)):
        data.qpos[:] = qpos_np[step]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera = camera)
        frames.append(renderer.render().copy())

    renderer.close()
    return np.asarray(frames, dtype = np.uint8)

# isolated real-robot evaluator (hidden vanilla MuJoCo C)

DEFAULT_REAL_PARAMS = PhysicsParams(
    piano_dx = 0.0055,
    piano_dy = 0.0040,
    piano_dz = -0.0038,
    piano_yaw = 0.014,
    key_stiffness_scale = 1.75,
    key_damping_scale = 1.45,
    wrist_kp_scale = 0.72,
    finger_kp_scale = 0.65,
    hand_damping_scale = 1.35,
    action_latency = 1,
    finger_bias = (0.042, -0.052, 0.036, -0.048, 0.045, 0.038, -0.050, 0.032, -0.056, 0.044),
    obs_noise_std = 0.0010
)

@dataclass
class RealTestReport:
    test_name: str
    actions_sent: Tensor
    qpos_obs: Tensor
    qvel_obs: Tensor
    key_angles: Tensor
    score_eval: ScoreEval
    rgb_hero: np.ndarray | None = None
    signals: dict[str, Tensor] = field(default_factory = dict)

class ShadowRealRobotEnv:
    def __init__(self, target_events, total_steps, hidden_params = None, seed = 2026, eval_seed_stride = 100):
        self.__true_params = default(hidden_params, DEFAULT_REAL_PARAMS).copy()
        self._model = build_shadow_model(params = self.__true_params)
        self._gt_events = list(target_events)
        self._total_steps = total_steps
        self._seed = seed
        self._eval_seed_stride = eval_seed_stride
        self._eval_count = 0

    def get_hidden_params_for_audit_only(self):
        return self.__true_params.copy()

    def evaluate(
        self,
        policy_step_fn,
        a_init_28,
        test_name,
        render_hero = False,
        render_width = 384,
        render_height = 288,
        render_stride = 2,
        render_max_steps = 720
    ):
        self._eval_count += 1
        gen = make_generator(self._seed + self._eval_seed_stride * self._eval_count)
        trace = rollout_shadow(self._model, self.__true_params, policy_step_fn, a_init_28, self._total_steps, gen = gen)

        rgb_hero = None
        if render_hero:
            rgb_hero = render_shadow_frames(
                self._model, trace.qpos, camera = 'cam_hero',
                width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
            )

        return RealTestReport(
            test_name = test_name,
            actions_sent = trace.actions_sent,
            qpos_obs = trace.qpos,
            qvel_obs = trace.qvel,
            key_angles = trace.key_angles,
            score_eval = evaluate_performance(trace.key_angles, self._gt_events),
            rgb_hero = rgb_hero,
            signals = dict(key_angles = trace.key_angles)
        )

# video Human2Sim (MediaPipe 42-pt tracking -> SignalExtractor -> Shadow IK)

@dataclass
class HumanCapture:
    frames_rgb: np.ndarray
    lh_lm21_px: Tensor
    rh_lm21_px: Tensor
    lh_det_rate: float
    rh_det_rate: float
    extracted_events: list[NoteEvent]
    a_retarget: Tensor
    recon_body_pos: Tensor
    recon_strike_pos: Tensor
    signals: dict[str, Any] = field(default_factory = dict)

    @property
    def n_lh_notes(self):
        return sum(ev.hand == 0 for ev in self.extracted_events)

    @property
    def n_rh_notes(self):
        return sum(ev.hand == 1 for ev in self.extracted_events)

    @property
    def total_steps(self):
        return len(self.frames_rgb)

def load_video_frames(mp4_path):
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(frames, dtype = np.uint8)

class BimanualHandTracker:
    frame_stride = 2
    min_confidence = 0.25
    split_margin_px = 30.
    hand_x_ema = 0.8
    left_x_frac = 0.35
    right_x_frac = 0.65
    min_valid_frames = 5
    smooth_sigma = 0.80
    min_model_bytes = 1_000_000
    num_landmarks = 21
    model_url = (
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
        'hand_landmarker/float16/latest/hand_landmarker.task'
    )

    def __init__(self, data_dir = 'data', **overrides):
        self.data_dir = data_dir
        apply_overrides(self, overrides)

    def ensure_model(self):
        path = Path(self.data_dir) / 'hand_landmarker.task'
        path.parent.mkdir(parents = True, exist_ok = True)
        if not path.exists() or path.stat().st_size < self.min_model_bytes:
            run_quiet(['curl', '-sL', self.model_url, '-o', str(path)])
        return path

    def track(self, frames_rgb, split_x = None, init_hand_x = None):
        model_path = self.ensure_model()
        num_frames, height, width = frames_rgb.shape[:3]
        options = mp_vision.HandLandmarkerOptions(
            base_options = mp_python.BaseOptions(model_asset_path = str(model_path)),
            num_hands = N_HANDS,
            min_hand_detection_confidence = self.min_confidence,
            min_hand_presence_confidence = self.min_confidence,
            min_tracking_confidence = self.min_confidence
        )
        detector = mp_vision.HandLandmarker.create_from_options(options)

        lm_shape = (num_frames, self.num_landmarks, 3)
        lm_bufs = (full(lm_shape, float('nan')), full(lm_shape, float('nan')))
        det_bufs = (zeros(num_frames, dtype = torch.bool), zeros(num_frames, dtype = torch.bool))
        sampled = zeros(num_frames, dtype = torch.bool)
        mid_x = default(split_x, 0.5 * width)
        prev_x = list(default(init_hand_x, (self.left_x_frac * width, self.right_x_frac * width)))

        for frame_idx in range(0, num_frames, max(1, self.frame_stride)):
            sampled[frame_idx] = True
            mp_img = mp.Image(image_format = mp.ImageFormat.SRGB, data = np.ascontiguousarray(frames_rgb[frame_idx]))
            result = detector.detect(mp_img)
            if not result.hand_landmarks:
                continue

            candidates = sorted(((lms[0].x * width, lms) for lms in result.hand_landmarks), key = lambda item: item[0])
            if len(candidates) >= N_HANDS:
                chosen = (candidates[0], candidates[-1])
            else:
                x0 = candidates[0][0]
                is_right = abs(x0 - prev_x[1]) <= abs(x0 - prev_x[0]) or x0 >= mid_x - self.split_margin_px
                chosen = (None, candidates[0]) if is_right else (candidates[0], None)

            for side, pick in enumerate(chosen):
                if exists(pick):
                    prev_x[side] = self.hand_x_ema * prev_x[side] + (1. - self.hand_x_ema) * pick[0]
                    lm_bufs[side][frame_idx] = tensor([(pt.x * width, pt.y * height, pt.z) for pt in pick[1]])
                    det_bufs[side][frame_idx] = True

        detector.close()
        steps = arange(num_frames, dtype = torch.float32)

        def smooth(landmarks, detected):
            valid = detected.nonzero(as_tuple = True)[0]
            assert len(valid) >= self.min_valid_frames, 'MediaPipe hand tracking failed'
            return gaussian_smooth_1d(interp_1d(steps, valid.float(), landmarks[valid]), sigma = self.smooth_sigma, dim = 0)

        lh_smooth = smooth(lm_bufs[0], det_bufs[0])
        rh_smooth = smooth(lm_bufs[1], det_bufs[1])
        tips = list(MP_TIP_IDS)
        return dict(
            lh_lm21_px = lh_smooth,
            rh_lm21_px = rh_smooth,
            lh_tips_px = lh_smooth[:, tips, :2].clone(),
            rh_tips_px = rh_smooth[:, tips, :2].clone(),
            lh_det_rate = tensor([det_bufs[0][sampled].float().mean().item()]),
            rh_det_rate = tensor([det_bufs[1][sampled].float().mean().item()])
        )

class ROIBimanualHandTracker(BimanualHandTracker):
    """MediaPipe 42-pt bimanual tracker with axis split and zoomed per-hand ROI fallback."""
    min_confidence = 0.14
    roi_half_w = 115
    roi_half_h = 115
    roi_size = (448, 448)
    hand_ema = 0.80
    smooth_sigma = 0.85
    split_axis = 0
    first_is_lh = False
    sort_landmark = 9
    split_frac = None
    init_first_frac = (0.35, 0.65)
    init_second_frac = (0.75, 0.50)
    probe_max_frames = 160
    roi_margin_px = 30.
    failure_label = 'hand'

    def _detect_roi(self, detector, frame, center_uv):
        h, w = frame.shape[:2]
        cx, cy = int(round(center_uv[0])), int(round(center_uv[1]))
        x0 = max(0, min(w - 2 * self.roi_half_w, cx - self.roi_half_w))
        y0 = max(0, min(h - 2 * self.roi_half_h, cy - self.roi_half_h))
        x1 = min(w, x0 + 2 * self.roi_half_w)
        y1 = min(h, y0 + 2 * self.roi_half_h)
        roi = cv2.resize(frame[y0:y1, x0:x1], self.roi_size, interpolation = cv2.INTER_CUBIC)
        res = detector.detect(mp.Image(image_format = mp.ImageFormat.SRGB, data = np.ascontiguousarray(roi)))
        if not res.hand_landmarks:
            return None
        rw, rh = x1 - x0, y1 - y0
        lm = self.sort_landmark
        best = min(
            res.hand_landmarks,
            key = lambda lms: (lms[lm].x - 0.5) ** 2 + (lms[lm].y - 0.5) ** 2
        )
        return tensor([(x0 + pt.x * rw, y0 + pt.y * rh, pt.z) for pt in best])

    def track(self, frames_rgb):
        model_path = self.ensure_model()
        num_frames, height, width = frames_rgb.shape[:3]
        options = mp_vision.HandLandmarkerOptions(
            base_options = mp_python.BaseOptions(model_asset_path = str(model_path)),
            num_hands = N_HANDS,
            min_hand_detection_confidence = self.min_confidence,
            min_hand_presence_confidence = self.min_confidence,
            min_tracking_confidence = self.min_confidence
        )
        detector = mp_vision.HandLandmarker.create_from_options(options)

        lm_shape = (num_frames, self.num_landmarks, 3)
        bufs = (full(lm_shape, float('nan')), full(lm_shape, float('nan')))
        dets = (zeros(num_frames, dtype = torch.bool), zeros(num_frames, dtype = torch.bool))
        sampled = zeros(num_frames, dtype = torch.bool)

        axis = self.split_axis
        lm = self.sort_landmark
        anchors = (
            [self.init_first_frac[0] * width, self.init_first_frac[1] * height],
            [self.init_second_frac[0] * width, self.init_second_frac[1] * height]
        )
        split_val = self.split_frac * (height if axis == 1 else width) if exists(self.split_frac) else None

        for probe_idx in range(0, min(num_frames, self.probe_max_frames), max(1, self.frame_stride * 2)):
            probe_res = detector.detect(mp.Image(image_format = mp.ImageFormat.SRGB, data = np.ascontiguousarray(frames_rgb[probe_idx])))
            if probe_res.hand_landmarks and len(probe_res.hand_landmarks) >= 2:
                pts_p = sorted(
                    [tensor([(pt.x * width, pt.y * height, pt.z) for pt in lms]) for lms in probe_res.hand_landmarks],
                    key = lambda t: t[lm, axis].item()
                )
                anchors = (
                    [pts_p[0][9, 0].item(), pts_p[0][9, 1].item()],
                    [pts_p[-1][9, 0].item(), pts_p[-1][9, 1].item()]
                )
                if exists(split_val):
                    split_val = 0.5 * (anchors[0][axis] + anchors[1][axis])
                break

        for frame_idx in range(0, num_frames, max(1, self.frame_stride)):
            sampled[frame_idx] = True
            frame = frames_rgb[frame_idx]
            res = detector.detect(mp.Image(image_format = mp.ImageFormat.SRGB, data = np.ascontiguousarray(frame)))

            found = [None, None]
            cur_split = split_val if exists(split_val) else 0.5 * (anchors[0][axis] + anchors[1][axis])
            if res.hand_landmarks:
                pts_list = [tensor([(pt.x * width, pt.y * height, pt.z) for pt in lms]) for lms in res.hand_landmarks]
                pts_list.sort(key = lambda t: t[lm, axis].item())
                if len(pts_list) >= 2:
                    found[0], found[1] = pts_list[0], pts_list[-1]
                else:
                    cand = pts_list[0]
                    found[0 if cand[lm, axis].item() < cur_split else 1] = cand

            if not exists(found[0]):
                roi_pt = self._detect_roi(detector, frame, anchors[0])
                if exists(roi_pt) and roi_pt[lm, axis].item() < cur_split + self.roi_margin_px:
                    found[0] = roi_pt
            if not exists(found[1]):
                roi_pt = self._detect_roi(detector, frame, anchors[1])
                if exists(roi_pt) and roi_pt[lm, axis].item() >= cur_split - self.roi_margin_px:
                    found[1] = roi_pt

            for side in (0, 1):
                if exists(found[side]):
                    bufs[side][frame_idx] = found[side]
                    dets[side][frame_idx] = True
                    anchors[side][0] = self.hand_ema * anchors[side][0] + (1. - self.hand_ema) * found[side][9, 0].item()
                    anchors[side][1] = self.hand_ema * anchors[side][1] + (1. - self.hand_ema) * found[side][9, 1].item()

        detector.close()
        steps = arange(num_frames, dtype = torch.float32)

        def smooth(buf, det):
            valid = det.nonzero(as_tuple = True)[0]
            assert len(valid) >= self.min_valid_frames, f'MediaPipe {self.failure_label} hand tracking failed'
            return gaussian_smooth_1d(interp_1d(steps, valid.float(), buf[valid]), sigma = self.smooth_sigma, dim = 0)

        lh_idx, rh_idx = (0, 1) if self.first_is_lh else (1, 0)
        return dict(
            lh_lm21_px = smooth(bufs[lh_idx], dets[lh_idx]),
            rh_lm21_px = smooth(bufs[rh_idx], dets[rh_idx]),
            lh_det_rate = tensor([dets[lh_idx][sampled].float().mean().item()]),
            rh_det_rate = tensor([dets[rh_idx][sampled].float().mean().item()])
        )

class ShadowHandRetargeter:
    elevated_press_dz = 0.0044
    base_press_dz = 0.0040
    hover_y = -0.003
    hover_z = 0.014
    hover_lift = 0.022
    hover_z_bounds = (-0.020, 0.048)
    thumb_idle = 0.04
    finger_idle = -0.24
    thumb_retract = 0.32
    thumb_floor = 0.08
    finger_retract = 0.30
    finger_floor = -0.10
    pre_steps = 7
    release_gap = 2
    post_steps = 3
    xy_lead = 1.45
    wrist_smooth_sigma = 0.45
    press_smooth_sigma = 0.20

    def __init__(self, ik = None, **overrides):
        self.ik = default(ik, ShadowHandIK())
        apply_overrides(self, overrides)

    def _hover_pose(self, strike, finger):
        hover = strike.clone()
        hover[2] = (strike[2] + self.hover_lift).clamp(*self.hover_z_bounds)
        hover[9] = self.thumb_idle
        hover[10:14] = self.finger_idle

        retract = self.thumb_retract if finger == 0 else self.finger_retract
        floor_val = self.thumb_floor if finger == 0 else self.finger_floor
        hover[9 + finger] = max(floor_val, strike[9 + finger].item() - retract)
        return hover

    def retarget(self, lh_tips_px, rh_tips_px, events, target_positions, x_calib = None, is_elevated = None):
        num_steps = size(lh_tips_px, '[t] ...')
        targets = to_tensor(target_positions)

        if exists(x_calib):
            u_left, u_right, x_left, x_right = x_calib
        else:
            all_u = cat((lh_tips_px[:, :, 0], rh_tips_px[:, :, 0]), dim = -1)
            u_left, u_right = all_u.min().item(), all_u.max().item()
            x_left, x_right = targets[:, 0].min().item(), targets[:, 0].max().item()

        scale_x = (x_right - x_left) / max(1., u_right - u_left)
        model = build_shadow_model()
        data = mujoco.MjData(model)
        ik_cache = dict()

        for ev in events:
            key = (ev.hand, ev.note_idx, ev.finger_hint)
            if key in ik_cache:
                continue

            target = targets[ev.note_idx].clone()
            elevated = exists(is_elevated) and is_elevated[ev.note_idx].item()
            target[2] -= self.elevated_press_dz if elevated else self.base_press_dz
            ik_cache[key] = self.ik.solve(model, data, ev.hand, ev.finger_hint, target)

        retarget = zeros((num_steps, N_ACT))
        hover_base = NEUTRAL_ACT_1H.clone()
        hover_base[1] = self.hover_y
        hover_base[2] = self.hover_z

        for hand_id, tips_px in ((0, lh_tips_px), (1, rh_tips_px)):
            base_x = HAND_BASE_POS[hand_id][0]
            hand_events = [ev for ev in events if ev.hand == hand_id]
            traj = repeat(hover_base, 'a -> t a', t = num_steps).clone()
            center_x = (x_left + (tips_px[:, :, 0].median(dim = 1).values - u_left) * scale_x).clamp(x_left, x_right)
            traj[:, 0] = (center_x - base_x).clamp(ACT_LOW_1H[0].item(), ACT_HIGH_1H[0].item())

            for idx, ev in enumerate(hand_events):
                strike = ik_cache[(ev.hand, ev.note_idx, ev.finger_hint)]
                hover = self._hover_pose(strike, ev.finger_hint)

                onset = ev.start_step
                release = min(num_steps, ev.start_step + ev.hold_steps)
                prev_rel = (hand_events[idx - 1].start_step + hand_events[idx - 1].hold_steps) if idx > 0 else 0
                approach_start = max(prev_rel + self.release_gap, onset - self.pre_steps)

                if approach_start < onset:
                    anchor = traj[max(0, approach_start - 1)].clone()
                    span = onset - approach_start + 1
                    alpha = rearrange(arange(1, span, dtype = torch.float32) / span, 't -> t 1')
                    seg = torch.lerp(anchor, hover, alpha)
                    seg[:, :2] = torch.lerp(anchor[:2], hover[:2], (alpha * self.xy_lead).clamp(max = 1.))
                    seg[:, 2] = seg[:, 2].clamp(min = hover[2].item())
                    seg[:, 9:] = hover[9:]
                    traj[approach_start:onset] = seg

                traj[onset:release] = strike
                traj[release : min(num_steps, release + self.post_steps)] = hover

            traj[:, :9] = gaussian_smooth_1d(traj[:, :9], sigma = self.wrist_smooth_sigma, dim = 0)
            traj[:, 9:] = gaussian_smooth_1d(traj[:, 9:], sigma = self.press_smooth_sigma, dim = 0)
            col = hand_id * N_ACT_1H
            retarget[:, col : col + N_ACT_1H] = traj

        return retarget

def run_human2sim(
    frames_rgb,
    signal_extractor,
    target_positions,
    body_positions = None,
    data_dir = 'data',
    raw_signals = None,
    split_x = None,
    init_hand_x = None,
    x_calib = None,
    is_elevated = None,
    cache_path = None,
    use_cache = True
):
    mp_out = None
    if use_cache and exists(cache_path) and Path(cache_path).exists():
        cached = np.load(cache_path)
        if cached['rh_lm21_px'].shape[0] == len(frames_rgb):
            mp_out = {key: to_tensor(cached[key]) for key in cached.files}

    if not exists(mp_out):
        mp_out = BimanualHandTracker(data_dir = data_dir).track(frames_rgb, split_x = split_x, init_hand_x = init_hand_x)
        if use_cache and exists(cache_path):
            np.savez_compressed(cache_path, **{key: to_numpy(val) for key, val in mp_out.items()})

    tips = list(MP_TIP_IDS)
    lh_tips = mp_out['lh_lm21_px'][:, tips, :2]
    rh_tips = mp_out['rh_lm21_px'][:, tips, :2]
    extracted = signal_extractor(frames_rgb, lh_tips, rh_tips, **default(raw_signals, dict()))
    events = extracted.pop('events')

    targets = to_tensor(default(target_positions, extracted.get('target_positions')))
    bodies = to_tensor(default(body_positions, targets))
    a_retarget = ShadowHandRetargeter().retarget(lh_tips, rh_tips, events, targets, x_calib = x_calib, is_elevated = is_elevated)

    return HumanCapture(
        frames_rgb = frames_rgb,
        lh_lm21_px = mp_out['lh_lm21_px'],
        rh_lm21_px = mp_out['rh_lm21_px'],
        lh_det_rate = mp_out['lh_det_rate'][0].item(),
        rh_det_rate = mp_out['rh_det_rate'][0].item(),
        extracted_events = events,
        a_retarget = a_retarget,
        recon_body_pos = bodies,
        recon_strike_pos = targets,
        signals = {signal_extractor.modality: extracted}
    )

# recursive Real-to-Sim: GPU CEM SysID

class SysIDLossWeights(NamedTuple):
    hand_pos: float
    hand_vel: float
    key_pos: float
    key_bin: float

def measure_sim_vs_real_gap(recon_key_pos, sim_params, report):
    model = build_shadow_model(params = sim_params, key_positions_override = recon_key_pos)
    data = mujoco.MjData(model)
    data.qpos[:] = to_numpy(report.qpos_obs[0])
    data.qvel[:] = to_numpy(report.qvel_obs[0])
    mujoco.mj_forward(model, data)

    latency = max(0, sim_params.action_latency)
    finger_bias = tensor(sim_params.finger_bias, dtype = torch.float32)
    q_sim = [report.qpos_obs[0]]

    for step in range(1, size(report.actions_sent, '[t] a')):
        act = report.actions_sent[max(0, step - latency)]
        data.ctrl[:] = to_numpy(synergy_2h_to_ctrl_40(act, finger_bias_10 = finger_bias))
        mujoco.mj_step(model, data, nstep = SUBSTEPS)
        q_sim.append(to_tensor(data.qpos))

    q_sim_all = stack(q_sim)
    hand_diff = q_sim_all[1:, HAND_DOF_START:] - report.qpos_obs[1:, HAND_DOF_START:]
    key_diff = q_sim_all[1:, :N_KEYS] - report.qpos_obs[1:, :N_KEYS]
    sim_pressed = q_sim_all[1:, :N_KEYS] >= KEY_PRESS_THRESH
    real_pressed = report.qpos_obs[1:, :N_KEYS] >= KEY_PRESS_THRESH

    return dict(
        hand_rmse = hand_diff.square().mean().sqrt().item(),
        key_rmse = key_diff.square().mean().sqrt().item(),
        key_binary_acc = (sim_pressed == real_pressed).float().mean().item()
    )

class SysIDRun(NamedTuple):
    engine: Any
    model: Any
    hand_weights_sq: Tensor
    lo: Tensor
    hi: Tensor
    min_std: Tensor
    num_elites: int
    gen: torch.Generator

class SysIDSolver:
    n_candidates = 96
    n_generations = 5
    elite_frac = 0.16
    min_elites = 10
    eval_stride = 2
    window_steps = 340
    probe_steps = 220
    start_hint = 125
    max_reports = 2
    latency_cands = (0, 1, 2)
    refit_gens = 3
    refit_std_scale = 0.45
    joint_std_scale = 0.35
    finger_init_std = 0.048
    finger_refine_std = 0.012
    finger_refine_gens = 2
    hand_vel_scale = 0.06
    slide_xy_weight = 12.
    slide_z_sag_weight = 35.
    press_dof_weight = 2.5
    contact_key_thresh = 0.015
    contact_frame_weight = 0.65
    free_frame_weight = 1.35
    active_key_thresh = 0.008
    active_key_weight = 40.
    binary_press_thresh = 0.048
    mean_ema = 0.75
    std_ema = 0.65
    std_decay = 0.62
    finger_mean_ema = 0.78
    finger_std_decay = 0.55
    finger_min_std = 0.0020
    global_init_std = (0.0060, 0.0055, 0.0050, 0.018, 0.55, 0.40, 0.28, 0.30, 0.35)
    global_min_std = (0.00025, 0.00025, 0.00025, 0.0010, 0.025, 0.025, 0.012, 0.012, 0.018)

    search_bounds = dict(
        piano_dx = (-0.015, 0.015),
        piano_dy = (-0.015, 0.015),
        piano_dz = (-0.012, 0.012),
        piano_yaw = (-0.045, 0.045),
        key_stiffness_scale = (0.50, 2.60),
        key_damping_scale = (0.50, 2.40),
        wrist_kp_scale = (0.40, 1.50),
        finger_kp_scale = (0.40, 1.50),
        hand_damping_scale = (0.50, 2.20),
        finger_bias = (-0.10, 0.10)
    )
    loss_weights = dict(
        hand_global = SysIDLossWeights(22., 14., 2.5, 0.00),
        piano = SysIDLossWeights(4., 0., 48.0, 1.25),
        joint = SysIDLossWeights(16., 10., 38.0, 0.90),
        fingers = SysIDLossWeights(16., 10., 38.0, 0.90)
    )

    def __init__(self, n_candidates = 96, n_generations = 5, elite_frac = 0.16, **overrides):
        self.n_candidates = n_candidates
        self.n_generations = n_generations
        self.elite_frac = elite_frac
        apply_overrides(self, overrides)

    def _hand_weights_sq(self, prioritize_gravity_sag):
        weights = ones(N_HAND_DOFS, dtype = torch.float64)
        weights[[0, 1, N_DOFS_1H, N_DOFS_1H + 1]] = self.slide_xy_weight
        weights[[2, N_DOFS_1H + 2]] = self.slide_z_sag_weight if prioritize_gravity_sag else self.slide_xy_weight
        weights[PRESS_DOFS_10] = self.press_dof_weight
        return weights.square()

    def _evaluate(self, engine, model, reports, latency, window, hand_weights_sq, candidates, loss_mode):
        w = size(candidates, '[w] d')
        n_global = len(GLOBAL_KEYS)
        world_tables = {key: candidates[:, idx].float() for idx, key in enumerate(GLOBAL_KEYS)}
        apply_world_params_to_engine(engine, model, world_tables, n_keys = N_KEYS)

        finger_bias = candidates[:, n_global:].float()
        weights = self.loss_weights[loss_mode]
        t_start, t_end = window
        window_len = t_end - t_start
        total_losses = 0.
        finger_losses = 0.

        for report in reports:
            q0 = repeat(report.qpos_obs[t_start - 1], 'd -> w d', w = w)
            v0 = repeat(report.qvel_obs[t_start - 1], 'd -> w d', w = w)
            engine.set_state(to_numpy(q0), to_numpy(v0))

            hand_pos_loss = 0.
            hand_vel_loss = 0.
            key_pos_loss = 0.
            key_bin_loss = 0.
            finger_loss = 0.
            num_checks = 0

            for offset in range(window_len):
                act = repeat(report.actions_sent[max(0, t_start + offset - latency)], 'a -> w a', w = w)
                ctrl = synergy_2h_to_ctrl_40(act, finger_bias_10 = finger_bias)
                engine.step(ctrl = to_engine_ctrl(ctrl), substeps = SUBSTEPS)

                if not divisible_by(offset, self.eval_stride) and offset != window_len - 1:
                    continue

                num_checks += 1
                q_sim_np, v_sim_np = engine.get_state()
                q_sim = to_tensor(q_sim_np, dtype = torch.float64)
                v_sim = to_tensor(v_sim_np, dtype = torch.float64)
                q_real = report.qpos_obs[t_start + offset].double()
                v_real = report.qvel_obs[t_start + offset].double()

                hand_pos_err = q_sim[:, HAND_DOF_START:] - q_real[HAND_DOF_START:]
                hand_vel_err = v_sim[:, HAND_DOF_START:] - v_real[HAND_DOF_START:]
                real_keys = q_real[:N_KEYS]
                sim_keys = q_sim[:, :N_KEYS]

                if loss_mode in ('hand_global', 'fingers'):
                    in_contact = real_keys.max().item() > self.contact_key_thresh
                    frame_w = self.contact_frame_weight if in_contact else self.free_frame_weight
                else:
                    frame_w = 1.

                hand_pos_loss = hand_pos_loss + frame_w * (hand_weights_sq * hand_pos_err.square()).mean(dim = 1)
                vel_sq = (hand_vel_err * self.hand_vel_scale).square()
                hand_vel_loss = hand_vel_loss + frame_w * (hand_weights_sq * vel_sq).mean(dim = 1)
                finger_loss = finger_loss + frame_w * hand_pos_err[:, PRESS_DOFS_10].square()

                active_keys = (real_keys > self.active_key_thresh) | (sim_keys > self.active_key_thresh)
                key_w = 1. + self.active_key_weight * active_keys.double()
                key_pos_loss = key_pos_loss + (key_w * (sim_keys - real_keys).square()).mean(dim = 1)

                sim_pressed = (sim_keys >= self.binary_press_thresh).double()
                real_pressed = (real_keys >= self.binary_press_thresh).double()
                key_bin_loss = key_bin_loss + (sim_pressed - real_pressed).abs().mean(dim = 1)

            norm = num_checks * len(reports)
            weighted = (
                weights.hand_pos * hand_pos_loss + weights.hand_vel * hand_vel_loss
                + weights.key_pos * key_pos_loss + weights.key_bin * key_bin_loss
            )
            total_losses = total_losses + weighted / norm
            finger_losses = finger_losses + finger_loss / norm

        return total_losses, finger_losses

    def _cem_stage(self, run, init_vec, init_std, mask, loss_mode, n_gens, reports, latency, window):
        n_total = len(init_vec)
        mean = init_vec.clone()
        best_vec = init_vec.clone()
        best_loss = float('inf')
        std = init_std * mask.double()
        history = []

        for _ in range(n_gens):
            noise = torch.randn((self.n_candidates, n_total), dtype = torch.float64, generator = run.gen)
            cands = (mean + noise * std).clamp(run.lo, run.hi)
            cands[0] = mean
            cands[1] = best_vec
            cands[:, ~mask] = init_vec[~mask]

            losses, _ = self._evaluate(run.engine, run.model, reports, latency, window, run.hand_weights_sq, cands, loss_mode)
            elite_idx = losses.argsort()[:run.num_elites]
            top_loss = losses[elite_idx[0]].item()
            if top_loss < best_loss:
                best_loss = top_loss
                best_vec = cands[elite_idx[0]].clone()
            history.append(best_loss)

            elites = cands[elite_idx]
            mean = where(mask, self.mean_ema * elites.mean(dim = 0) + (1. - self.mean_ema) * mean, init_vec)
            elite_std = elites.std(dim = 0, correction = 0)
            next_std = (self.std_ema * elite_std + (1. - self.std_ema) * std * self.std_decay).clamp(min = run.min_std)
            std = where(mask, next_std, zeros(n_total, dtype = torch.float64))

        return best_vec, history

    def _finger_cem(self, run, init_vec, init_bias_std, n_gens, reports, latency, window):
        n_global = len(GLOBAL_KEYS)
        lo_b, hi_b = self.search_bounds['finger_bias']
        b_mean = init_vec[n_global:].clone()
        b_best = init_vec[n_global:].clone()
        b_std = full((N_FINGERS_TOTAL,), init_bias_std, dtype = torch.float64)
        b_best_loss = full((N_FINGERS_TOTAL,), float('inf'), dtype = torch.float64)
        history = []

        for _ in range(n_gens):
            cands = repeat(init_vec, 'd -> w d', w = self.n_candidates).clone()
            noise = torch.randn((self.n_candidates, N_FINGERS_TOTAL), dtype = torch.float64, generator = run.gen)
            b_cands = (b_mean + noise * b_std).clamp(lo_b, hi_b)
            b_cands[0] = b_mean
            b_cands[1] = b_best
            cands[:, n_global:] = b_cands

            _, per_finger = self._evaluate(run.engine, run.model, reports, latency, window, run.hand_weights_sq, cands, 'fingers')
            elite_idx = per_finger.argsort(dim = 0)[:run.num_elites]
            elites = b_cands.gather(0, elite_idx)
            top_loss = rearrange(per_finger.gather(0, elite_idx[:1]), '1 d -> d')

            improved = top_loss < b_best_loss
            b_best_loss = where(improved, top_loss, b_best_loss)
            b_best = where(improved, elites[0], b_best)
            b_mean = self.finger_mean_ema * elites.mean(dim = 0) + (1. - self.finger_mean_ema) * b_mean
            elite_std = elites.std(dim = 0, correction = 0)
            next_std = self.std_ema * elite_std + (1. - self.std_ema) * b_std * self.finger_std_decay
            b_std = next_std.clamp(min = self.finger_min_std)
            history.append(b_best_loss.mean().item())

        out = init_vec.clone()
        out[n_global:] = b_best
        return out, history

    def identify(
        self,
        reports,
        recon_key_pos,
        prior_params,
        identify_finger_bias = True,
        init_scale = 1.,
        prioritize_gravity_sag = True,
        seed = 0,
        verbose = True
    ):
        t0 = time.perf_counter()
        use_reports = reports[-self.max_reports:]
        num_steps = size(use_reports[-1].actions_sent, '[t] a')
        win_start = max(2, min(self.start_hint, num_steps - self.window_steps))
        win_end = min(num_steps, win_start + self.window_steps)

        model = build_shadow_model(key_positions_override = recon_key_pos)
        sb = self.search_bounds
        run = SysIDRun(
            engine = BatchedEngine(model, nworld = self.n_candidates),
            model = model,
            hand_weights_sq = self._hand_weights_sq(prioritize_gravity_sag),
            lo = tensor([sb[k][0] for k in GLOBAL_KEYS] + [sb['finger_bias'][0]] * N_FINGERS_TOTAL, dtype = torch.float64),
            hi = tensor([sb[k][1] for k in GLOBAL_KEYS] + [sb['finger_bias'][1]] * N_FINGERS_TOTAL, dtype = torch.float64),
            min_std = tensor([*self.global_min_std, *([self.finger_min_std] * N_FINGERS_TOTAL)], dtype = torch.float64),
            num_elites = max(self.min_elites, int(round(self.n_candidates * self.elite_frac))),
            gen = make_generator(seed)
        )

        n_global = len(GLOBAL_KEYS)
        cur_vec = tensor([getattr(prior_params, k) for k in GLOBAL_KEYS] + list(prior_params.finger_bias), dtype = torch.float64)
        base_std = tensor(
            [*self.global_init_std, *([self.finger_init_std] * N_FINGERS_TOTAL)],
            dtype = torch.float64
        ) * init_scale

        dims = arange(n_global + N_FINGERS_TOTAL)
        mask_hand = (dims >= 6) & (dims < n_global)
        mask_piano = dims < 6

        best_latency = prior_params.action_latency
        if len(reports) == 1:
            best_probe = float('inf')
            probe_win = (win_start, min(win_end, win_start + self.probe_steps))
            for lat in self.latency_cands:
                vec_lat, losses_lat = self._cem_stage(
                    run, cur_vec, base_std, mask_hand, 'hand_global', self.refit_gens, [use_reports[-1]], lat, probe_win
                )
                if losses_lat[-1] < best_probe:
                    best_probe = losses_lat[-1]
                    best_latency = lat
                    cur_vec = vec_lat

        full_win = (win_start, win_end)
        cur_vec, loss_a1 = self._cem_stage(
            run, cur_vec, base_std, mask_hand, 'hand_global', max(self.refit_gens, self.n_generations - 1),
            use_reports, best_latency, full_win
        )

        loss_a2 = []
        if identify_finger_bias:
            cur_vec, loss_a2 = self._finger_cem(
                run, cur_vec, self.finger_init_std * init_scale, self.refit_gens, use_reports, best_latency, full_win
            )
            cur_vec, loss_refit = self._cem_stage(
                run, cur_vec, base_std * self.refit_std_scale, mask_hand, 'hand_global', self.refit_gens,
                use_reports, best_latency, full_win
            )
            loss_a1.extend(loss_refit)

        cur_vec, loss_b = self._cem_stage(
            run, cur_vec, base_std, mask_piano, 'piano', max(self.n_generations, len(loss_a1)),
            use_reports, best_latency, full_win
        )
        cur_vec, loss_c = self._cem_stage(
            run, cur_vec, base_std * self.joint_std_scale, mask_hand | mask_piano, 'joint', self.refit_gens,
            use_reports, best_latency, full_win
        )

        if identify_finger_bias:
            cur_vec, loss_fb = self._finger_cem(
                run, cur_vec, self.finger_refine_std * init_scale, self.finger_refine_gens, use_reports, best_latency, full_win
            )
            loss_a2.extend(loss_fb)

        identified = PhysicsParams(
            **{key: cur_vec[idx].item() for idx, key in enumerate(GLOBAL_KEYS)},
            action_latency = best_latency,
            finger_bias = tuple(cur_vec[n_global:].tolist()),
            obs_noise_std = prior_params.obs_noise_std
        )
        elapsed = time.perf_counter() - t0

        if verbose:
            a2_tag = f' A2:{loss_a2[0]:.5f}->{loss_a2[-1]:.5f}' if loss_a2 else ''
            print(
                f'  [SysID] {elapsed:.1f}s | lat={best_latency} | '
                f'A1:{loss_a1[0]:.4f}->{loss_a1[-1]:.4f}{a2_tag} B:{loss_b[0]:.4f}->{loss_b[-1]:.4f} C:{loss_c[-1]:.4f}\n'
                f'      dx={identified.piano_dx * 1000.:+.2f}mm dy={identified.piano_dy * 1000.:+.2f}mm '
                f'dz={identified.piano_dz * 1000.:+.2f}mm yaw={identified.piano_yaw:+.3f} | '
                f'k_stiff={identified.key_stiffness_scale:.2f} w_kp={identified.wrist_kp_scale:.2f} '
                f'f_kp={identified.finger_kp_scale:.2f} h_damp={identified.hand_damping_scale:.2f}',
                flush = True
            )

        return identified, dict(elapsed_s = elapsed, loss_a1 = loss_a1, loss_a2 = loss_a2, loss_b = loss_b, loss_c = loss_c)

def identify_physics(
    reports,
    recon_key_pos,
    prior_params,
    identify_finger_bias = True,
    n_candidates = 96,
    n_generations = 5,
    elite_frac = 0.16,
    init_scale = 1.,
    prioritize_gravity_sag = True,
    seed = 0,
    verbose = True
):
    solver = SysIDSolver(n_candidates = n_candidates, n_generations = n_generations, elite_frac = elite_frac)
    return solver.identify(
        reports, recon_key_pos, prior_params,
        identify_finger_bias = identify_finger_bias,
        init_scale = init_scale,
        prioritize_gravity_sag = prioritize_gravity_sag,
        seed = seed,
        verbose = verbose
    )

# pluggable pydantic-ai Real -> Sim diagnostic agent (modality-agnostic)

@dataclass(frozen = True)
class ModelPreset:
    provider_model: str
    kind: str
    base_url: str | None = None

PUBLIC_MODEL_PRESETS = {
    'qwen2.5-72b':       ModelPreset('huggingface:Qwen/Qwen2.5-72B-Instruct', 'public-open-weights'),
    'llama-3.3-70b':     ModelPreset('huggingface:meta-llama/Llama-3.3-70B-Instruct', 'public-open-weights'),
    'deepseek-r1':       ModelPreset('huggingface:deepseek-ai/DeepSeek-R1', 'public-open-weights'),
    'mistral-small-24b': ModelPreset('huggingface:mistralai/Mistral-Small-24B-Instruct-2501', 'public-open-weights'),
    'ollama-qwen':       ModelPreset('openai:qwen2.5:14b', 'local-public', 'http://localhost:11434/v1'),
    'ollama-llama':      ModelPreset('openai:llama3.2', 'local-public', 'http://localhost:11434/v1'),
    'mlx-qwen':          ModelPreset('openai:mlx-community/Qwen2.5-7B-Instruct-4bit', 'local-public', 'http://localhost:8080/v1'),
    'gemini-flash':      ModelPreset('google-gla:gemini-2.5-flash', 'hosted-api'),
    'claude-sonnet':     ModelPreset('anthropic:claude-sonnet-4-5', 'hosted-api'),
    'gpt-4o':            ModelPreset('openai:gpt-4o', 'hosted-api')
}

class MissedEvent(BaseModel):
    event_idx: int
    hand: str
    target_name: str
    finger_idx: int = Field(ge = 0, le = N_FINGERS - 1)
    start_step: int
    peak_response: float

class ExtraContact(BaseModel):
    nearest_event_idx: int
    hand: str
    target_name: str
    contact_name: str
    step: int
    dx_toward_target_mm: float
    dy_toward_target_mm: float

class FailureDigest(BaseModel):
    round_idx: int = Field(ge = 1)
    test_name: str
    n_total_events: int
    real_hit_events: int
    real_missed_events: int
    real_extra_events: int
    signal_evals: list[SignalReport] = Field(default_factory = list)
    sim_vs_real_hand_rmse: float
    sim_vs_real_key_rmse_mrad: float
    current_params_summary: dict[str, float | int]
    missed_samples: list[MissedEvent] = Field(default_factory = list)
    extra_samples: list[ExtraContact] = Field(default_factory = list)

class PhysicsSearchPrior(BaseModel):
    identify_finger_bias: bool
    search_scale_mult: float = Field(default = 1., ge = 0.4, le = 1.4)
    prioritize_gravity_sag: bool = True
    reasoning: str

class SimEditAction(BaseModel):
    event_idx: int = Field(ge = 0)
    hit_boost_mult: float = Field(default = 1., ge = 1., le = 1.6)
    extra_boost_mult: float = Field(default = 1., ge = 1., le = 1.65)
    target_ang_delta_rad: float = Field(default = 0., ge = 0., le = 0.015)
    xy_nudge_mm: tuple[float, float] = (0., 0.)
    z_nudge_mm: float = Field(default = 0., ge = 0., le = 3.)
    sample_weight_mult: float = Field(default = 1., ge = 1., le = 2.)
    reason: str = ''

class RealToSimProposal(BaseModel):
    diagnosis: str
    root_causes: list[str] = Field(default_factory = list)
    physics_prior: PhysicsSearchPrior
    sim_edits: list[SimEditAction] = Field(default_factory = list)
    recommended_dr_scale: float = Field(default = 1., ge = 0.5, le = 1.5)

class _EditAccum:
    def __init__(self):
        self.hit_boost = 1.
        self.extra_boost = 1.
        self.target_ang_delta = 0.
        self.dx_mm = 0.
        self.dy_mm = 0.
        self.dz_mm = 0.
        self.sample_weight = 1.
        self.reasons = []

def _coerce_signal_reports(signal_evals):
    if not exists(signal_evals):
        return []
    items = [signal_evals] if isinstance(signal_evals, (SignalEval, SignalReport)) else list(signal_evals)
    return [item.to_report() if isinstance(item, SignalEval) else item for item in items if exists(item)]

def build_failure_digest(
    round_idx,
    report,
    signal_evals,
    events,
    recon_strike_pos,
    current_params,
    gap,
    target_names = NOTE_NAMES,
    tail_steps = 3
):
    score = report.score_eval
    num_steps = size(report.key_angles, '[t] k')
    strike_pos = to_tensor(recon_strike_pos)

    missed_samples = []
    for idx in score.missed_event_indices:
        if 0 <= idx < len(events):
            ev = events[idx]
            end_win = min(num_steps, ev.start_step + ev.hold_steps + tail_steps)
            window = report.key_angles[ev.start_step : end_win, ev.note_idx]
            missed_samples.append(MissedEvent(
                event_idx = idx,
                hand = 'LH' if ev.hand == 0 else 'RH',
                target_name = ev.note_name,
                finger_idx = ev.finger_hint,
                start_step = ev.start_step,
                peak_response = round(window.max().item() if window.numel() > 0 else 0., 4)
            ))

    extra_samples = []
    for extra_step, contact_idx in score.extra_onsets:
        hand_id = 0 if contact_idx < MIDDLE_C_KEY_IDX else 1
        same_hand = [i for i, ev in enumerate(events) if ev.hand == hand_id] or list(range(len(events)))
        nearest_idx = min(same_hand, key = lambda i: abs(extra_step - (events[i].start_step + 0.5 * events[i].hold_steps)))
        target = events[nearest_idx]
        delta_mm = (strike_pos[target.note_idx, :2] - strike_pos[contact_idx, :2]) * 1000.
        contact_name = target_names[contact_idx] if contact_idx < len(target_names) else f'target_{contact_idx}'
        extra_samples.append(ExtraContact(
            nearest_event_idx = nearest_idx,
            hand = 'LH' if target.hand == 0 else 'RH',
            target_name = target.note_name,
            contact_name = contact_name,
            step = extra_step,
            dx_toward_target_mm = round(delta_mm[0].item(), 2),
            dy_toward_target_mm = round(delta_mm[1].item(), 2)
        ))

    p = current_params
    return FailureDigest(
        round_idx = round_idx,
        test_name = report.test_name,
        n_total_events = len(events),
        real_hit_events = score.hit_notes,
        real_missed_events = score.missed_notes,
        real_extra_events = score.extra_notes,
        signal_evals = _coerce_signal_reports(signal_evals),
        sim_vs_real_hand_rmse = round(gap['hand_rmse'], 5),
        sim_vs_real_key_rmse_mrad = round(gap['key_rmse'] * 1000., 3),
        current_params_summary = dict(
            piano_dx_mm = round(p.piano_dx * 1000., 2),
            piano_dy_mm = round(p.piano_dy * 1000., 2),
            piano_dz_mm = round(p.piano_dz * 1000., 2),
            piano_yaw_rad = round(p.piano_yaw, 4),
            key_stiffness_scale = round(p.key_stiffness_scale, 3),
            wrist_kp_scale = round(p.wrist_kp_scale, 3),
            finger_kp_scale = round(p.finger_kp_scale, 3),
            hand_damping_scale = round(p.hand_damping_scale, 3),
            action_latency = p.action_latency
        ),
        missed_samples = missed_samples,
        extra_samples = extra_samples
    )

class MockRealToSimDiagnostician:
    hand_rmse_thresh = 0.015
    signal_sim_thresh = 0.75
    key_rmse_thresh = 6.
    dr_tight = 0.88
    finger_bias_start_round = 2
    search_mults = (1., 0.90, 0.65)
    response_floor = 0.055
    deep_thresh = 0.030
    hit_boost_base = 1.30
    hit_boost_slope = 3.
    hit_boost_cap = 0.20
    hit_boost_max = 1.55
    ang_delta_step = 0.010
    ang_delta_max = 0.014
    dz_deep_mm = 2.2
    dz_shallow_mm = 1.5
    dz_max_mm = 2.8
    extra_boost_mult = 1.42
    extra_boost_max = 1.60
    sample_miss_mult = 1.60
    sample_extra_mult = 1.45
    sample_weight_max = 1.90
    nudge_dx_bounds = (0.1, 30.)
    nudge_dy_thresh = 15.
    nudge_step_mm = 1.8
    nudge_max_mm = 3.
    max_reasons = 3

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    @staticmethod
    def _extract_digest(messages):
        for msg in reversed(messages):
            for part in getattr(msg, 'parts', ()):
                content = getattr(part, 'content', None)
                if isinstance(content, str) and '"round_idx"' in content:
                    start, end = content.find('{'), content.rfind('}')
                    if start >= 0 and end > start:
                        return FailureDigest.model_validate_json(content[start : end + 1])
        return None

    def propose(self, digest):
        causes = [
            label for active, label in (
                (digest.sim_vs_real_hand_rmse > self.hand_rmse_thresh, 'global_actuator_latency_and_gravity_sag_mismatch'),
                (digest.real_missed_events > 0, f'under_actuated_targets ({digest.real_missed_events} missed)'),
                (digest.real_extra_events > 0, f'unintended_contacts ({digest.real_extra_events} extra)')
            ) if active
        ]
        causes.extend(
            f'signal_mismatch:{sig.modality} (errors={sig.error_count}, sim={sig.similarity:.2f})'
            for sig in digest.signal_evals
            if sig.error_count > 0 or sig.similarity < self.signal_sim_thresh
        )
        causes = causes or ['minor_residual_contact_calibration']

        identify_fb = digest.round_idx >= self.finger_bias_start_round
        search_mult = self.search_mults[min(digest.round_idx - 1, len(self.search_mults) - 1)]
        dr_scale = 1. if digest.sim_vs_real_key_rmse_mrad > self.key_rmse_thresh else self.dr_tight
        dx_lo, dx_hi = self.nudge_dx_bounds
        edits = dict()

        for missed in digest.missed_samples:
            accum = edits.setdefault(missed.event_idx, _EditAccum())
            under = max(0., self.response_floor - missed.peak_response)
            boost = self.hit_boost_base + min(self.hit_boost_cap, under * self.hit_boost_slope)
            accum.hit_boost = min(self.hit_boost_max, accum.hit_boost * boost)
            accum.target_ang_delta = min(self.ang_delta_max, accum.target_ang_delta + self.ang_delta_step)
            dz_step = self.dz_deep_mm if missed.peak_response < self.deep_thresh else self.dz_shallow_mm
            accum.dz_mm = min(self.dz_max_mm, accum.dz_mm + dz_step)
            accum.sample_weight = min(self.sample_weight_max, accum.sample_weight * self.sample_miss_mult)
            accum.reasons.append(f'missed {missed.hand} {missed.target_name}')

        for contact in digest.extra_samples:
            accum = edits.setdefault(contact.nearest_event_idx, _EditAccum())
            accum.extra_boost = min(self.extra_boost_max, accum.extra_boost * self.extra_boost_mult)
            accum.sample_weight = min(self.sample_weight_max, accum.sample_weight * self.sample_extra_mult)
            if dx_lo < abs(contact.dx_toward_target_mm) < dx_hi:
                dx_next = accum.dx_mm + math.copysign(self.nudge_step_mm, contact.dx_toward_target_mm)
                accum.dx_mm = max(-self.nudge_max_mm, min(self.nudge_max_mm, dx_next))
            if abs(contact.dy_toward_target_mm) > self.nudge_dy_thresh:
                dy_next = accum.dy_mm + math.copysign(self.nudge_step_mm, contact.dy_toward_target_mm)
                accum.dy_mm = max(-self.nudge_max_mm, min(self.nudge_max_mm, dy_next))
            accum.reasons.append(f'extra {contact.contact_name} near {contact.target_name}')

        sim_edits = [
            SimEditAction(
                event_idx = idx,
                hit_boost_mult = round(accum.hit_boost, 3),
                extra_boost_mult = round(accum.extra_boost, 3),
                target_ang_delta_rad = round(accum.target_ang_delta, 4),
                xy_nudge_mm = (round(accum.dx_mm, 2), round(accum.dy_mm, 2)),
                z_nudge_mm = round(accum.dz_mm, 2),
                sample_weight_mult = round(accum.sample_weight, 3),
                reason = '; '.join(accum.reasons[:self.max_reasons])
            )
            for idx, accum in sorted(edits.items())
        ]

        sig_tag = ', '.join(f'{sig.modality}={sig.error_count}err/{sig.similarity * 100:.0f}%' for sig in digest.signal_evals)
        sig_str = f', signals=[{sig_tag}]' if sig_tag else ''
        tail = ', then 10x1-D finger bias + 6-D scene.' if identify_fb else ', then 6-D scene.'
        diagnosis = (
            f'Round {digest.round_idx} ({digest.test_name}): {digest.real_hit_events}/{digest.n_total_events} hit, '
            f'hand_rmse={digest.sim_vs_real_hand_rmse:.4f}, key_rmse={digest.sim_vs_real_key_rmse_mrad:.1f} mrad{sig_str}; '
            f'{len(sim_edits)} sim edits.'
        )
        prior = PhysicsSearchPrior(
            identify_finger_bias = identify_fb,
            search_scale_mult = search_mult,
            prioritize_gravity_sag = True,
            reasoning = f'Isolate (w_kp, f_kp, h_damp) via tz gravity sag{tail}'
        )
        return RealToSimProposal(
            diagnosis = diagnosis,
            root_causes = causes,
            physics_prior = prior,
            sim_edits = sim_edits,
            recommended_dr_scale = dr_scale
        )

    def __call__(self, messages, info):
        digest = self._extract_digest(messages)
        if exists(digest):
            proposal = self.propose(digest)
        else:
            proposal = RealToSimProposal(
                diagnosis = 'No failure digest; keeping nominal prior.',
                root_causes = ['insufficient_telemetry'],
                physics_prior = PhysicsSearchPrior(identify_finger_bias = False, reasoning = 'Default global prior.')
            )
        return ModelResponse(parts = [ToolCallPart(tool_name = info.output_tools[0].name, args = proposal.model_dump())])

def _openai_compat_model(model_name, base_url, api_key):
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    return OpenAIChatModel(model_name, provider = OpenAIProvider(base_url = base_url, api_key = api_key))

def resolve_model(model_spec):
    spec = model_spec.strip()
    if spec == 'test':
        return TestModel(), 'test:TestModel', True

    if spec == 'mock' or spec.startswith('mock:'):
        target = spec[len('mock:'):] if spec.startswith('mock:') else 'qwen2.5-72b'
        preset = PUBLIC_MODEL_PRESETS.get(target)
        label = preset.provider_model if exists(preset) else target
        return FunctionModel(MockRealToSimDiagnostician()), f'mock({label})', True

    preset = PUBLIC_MODEL_PRESETS.get(spec)
    if exists(preset):
        if exists(preset.base_url):
            name = preset.provider_model.split(':', 1)[-1]
            api_key = os.environ.get('OPENAI_API_KEY', 'local')
            return _openai_compat_model(name, preset.base_url, api_key), f'{spec} ({preset.provider_model})', False
        return preset.provider_model, f'{spec} ({preset.provider_model})', False

    if spec.startswith('ollama:'):
        return _openai_compat_model(spec.split(':', 1)[1], 'http://localhost:11434/v1', 'ollama'), spec, False

    return spec, spec, False

class RealToSimAgent:
    system_prompt = (
        'You are a robotics Real-to-Sim systems engineer for dexterous Shadow Hands. '
        'Diagnose FailureDigest JSON (proprioceptive gaps, task events, and auxiliary signal_evals '
        'such as pose, tactile, vision, or audio) and emit a typed RealToSimProposal '
        '(SysID prior + sim-only edits). Never train the policy on real-robot rollouts.'
    )

    def __init__(self, model_spec = 'mock:qwen2.5-72b', retries = 2):
        self.model_spec = model_spec
        model_obj, self.resolved_label, self.is_mocked = resolve_model(model_spec)
        self._agent = Agent(
            model = model_obj,
            output_type = RealToSimProposal,
            system_prompt = self.system_prompt,
            retries = retries
        )

    def propose(self, digest):
        prompt = f'Return a validated RealToSimProposal for:\n```json\n{digest.model_dump_json(indent = 2)}\n```'
        return self._agent.run_sync(prompt).output

def apply_proposal_to_edits(
    edits,
    proposal,
    verbose = True,
    hit_clamp = (1., 2.5),
    extra_clamp = (1., 3.2),
    ang_clamp = (0.065, 0.094),
    target_ang_scale = 1.,
    xy_clamp = (-0.006, 0.006),
    x_clamp = None,
    y_clamp = None,
    z_clamp = (0., 0.005),
    weight_clamp = (1., 4.)
):
    applied = 0
    xc = default(x_clamp, xy_clamp)
    yc = default(y_clamp, xy_clamp)
    for edit in proposal.sim_edits:
        idx = edit.event_idx
        if 0 <= idx < edits.n_events:
            edits.event_hit_boost[idx] = (edits.event_hit_boost[idx] * edit.hit_boost_mult).clamp(*hit_clamp)
            edits.event_extra_boost[idx] = (edits.event_extra_boost[idx] * edit.extra_boost_mult).clamp(*extra_clamp)
            edits.event_target_ang[idx] = (edits.event_target_ang[idx] + edit.target_ang_delta_rad * target_ang_scale).clamp(*ang_clamp)
            edits.event_xy_nudge[idx, 0] = (edits.event_xy_nudge[idx, 0] + edit.xy_nudge_mm[0] / 1000.).clamp(*xc)
            edits.event_xy_nudge[idx, 1] = (edits.event_xy_nudge[idx, 1] + edit.xy_nudge_mm[1] / 1000.).clamp(*yc)
            edits.event_z_nudge[idx] = (edits.event_z_nudge[idx] + edit.z_nudge_mm / 1000.).clamp(*z_clamp)
            edits.event_sample_weight[idx] = (edits.event_sample_weight[idx] * edit.sample_weight_mult).clamp(*weight_clamp)
            applied += 1

    if verbose:
        prior = proposal.physics_prior
        print(
            f'  [RealToSimAgent] {proposal.diagnosis} | '
            f'id_fb={prior.identify_finger_bias}, scale={prior.search_scale_mult:.2f}, '
            f'dr={proposal.recommended_dr_scale:.2f}',
            flush = True
        )
    return dict(events_edited = applied)

def format_models_table():
    rows = [
        dict(preset = name, provider_model = preset.provider_model, kind = preset.kind)
        for name, preset in PUBLIC_MODEL_PRESETS.items()
    ]
    rows.append(dict(
        preset = 'mock:<preset>',
        provider_model = 'pydantic-ai FunctionModel (offline default)',
        kind = 'offline-mock'
    ))
    rows.append(dict(
        preset = 'test',
        provider_model = 'pydantic-ai TestModel (schema check)',
        kind = 'offline-test'
    ))
    return format_table(rows, title = 'Available Real->Sim Model Presets (prefix `mock:` for offline FunctionModel)')

# bimanual schedule, Actor-Critic, BC, SuperMimic co-trainer & Metal GPU PPO

class SimEvalResult(NamedTuple):
    qpos: Tensor
    key_angles: Tensor
    score_eval: ScoreEval
    renders: dict[str, np.ndarray]

class RolloutBatch(NamedTuple):
    obs: Tensor
    act: Tensor
    logp: Tensor
    val: Tensor
    rew: Tensor
    done: Tensor
    v_final: Tensor
    critic_obs: Tensor | None = None
    vis_obs: Tensor | None = None
    env_tokens: Tensor | None = None
    plan_vec: Tensor | None = None
    emb_contacts: Tensor | None = None
    env_contacts: Tensor | None = None
    pair_contacts: Tensor | None = None
    init_emb: Tensor | None = None
    init_env: Tensor | None = None

class _WorldModelRolloutBase(NamedTuple):
    states: Tensor
    next_states: Tensor
    a_del: Tensor
    prev_act: Tensor
    t_steps: Tensor
    sim_ctx: Tensor
    world_targets: Tensor | tuple[Tensor, ...]
    latency: Tensor

class WorldModelRollout(_WorldModelRolloutBase):
    """Instrument-agnostic rollout bundle for SuperMimicCoTrainer (accepts world_targets tuple or legacy world_strike)."""

    def __new__(
        cls,
        states,
        next_states,
        a_del,
        prev_act,
        t_steps,
        sim_ctx,
        world_targets = None,
        latency = None,
        *,
        world_strike = None
    ):
        targets = world_targets if exists(world_targets) else world_strike
        assert exists(targets), 'WorldModelRollout requires world_targets (or legacy world_strike)'
        if not isinstance(targets, tuple):
            targets = (targets,)
        return super().__new__(cls, states, next_states, a_del, prev_act, t_steps, sim_ctx, targets, latency)

    @property
    def world_strike(self):
        return self.world_targets[0]

def update_hard_event_probs(base_weights, events, score_eval):
    """Pure in-sim adaptive hard-example curriculum allocating ~25-35% of rollouts to stubborn sim errors."""
    if score_eval.wrong_notes <= 0 or not events:
        return base_weights / base_weights.sum()
    hard_w = base_weights.clone()
    n_events = len(events)
    n_miss = max(1, len(score_eval.missed_event_indices))
    miss_boost = min(8.0, max(2.5, 45.0 / n_miss))
    ext_boost = min(4.0, max(1.5, 22.0 / max(1, len(score_eval.extra_onsets))))
    for ev_i in score_eval.missed_event_indices:
        if 0 <= ev_i < n_events:
            hard_w[ev_i] = hard_w[ev_i] + miss_boost
    for ext_step, _ in score_eval.extra_onsets:
        near_i = min(range(n_events), key = lambda k: abs(events[k].start_step - ext_step))
        hard_w[near_i] = hard_w[near_i] + ext_boost
    return hard_w / hard_w.sum()

def _pack_state(qpos, qvel):
    return cat((qpos[:, HAND_DOF_START:], qvel[:, HAND_DOF_START:], qpos[:, :N_KEYS]), dim = -1)

def _ortho_mlp(*dims, final_gain = 1., squeeze_out = False, activate_last = False):
    net = MLP(*dims, activation = Tanh(), squeeze_out = squeeze_out, activate_last = activate_last)
    linears = [mod for mod in net.modules() if isinstance(mod, Linear)]
    for mod in linears:
        init.orthogonal_(mod.weight, gain = math.sqrt(2.))
        init.zeros_(mod.bias)
    if not activate_last:
        init.orthogonal_(linears[-1].weight, gain = final_gain)
    return net

def pack_sim_context(world_params, pos_scale = 100., yaw_scale = 25., lat_scale = 0.5, bias_scale = 15.):
    global_ctx = stack((
        world_params['piano_dx'] * pos_scale,
        world_params['piano_dy'] * pos_scale,
        world_params['piano_dz'] * pos_scale,
        world_params['piano_yaw'] * yaw_scale,
        world_params['key_stiffness_scale'] - 1.,
        world_params['key_damping_scale'] - 1.,
        world_params['wrist_kp_scale'] - 1.,
        world_params['finger_kp_scale'] - 1.,
        world_params['hand_damping_scale'] - 1.,
        world_params['latency'].float() * lat_scale
    ), dim = -1)
    return cat((global_ctx, world_params['finger_bias'] * bias_scale), dim = -1)

def transform_frame_points(base_pts, dx, dy, dz, yaw, origin = None):
    """Transform nominal world target points (N, 3) under batched frame shift (dx, dy, dz, yaw)."""
    if exists(origin):
        orig = to_tensor(origin, dtype = base_pts.dtype).to(base_pts.device)
        rel = base_pts - orig
    else:
        orig = zeros(3, dtype = base_pts.dtype, device = base_pts.device)
        rel = base_pts
    cos_y, sin_y = yaw.cos(), yaw.sin()
    rot_xy = stack((stack((cos_y, -sin_y), dim = -1), stack((sin_y, cos_y), dim = -1)), dim = -2)
    xy = einsum(rot_xy, rel[:, :2], 'w i j, k j -> w k i')
    z = repeat(rel[:, 2:3], 'k c -> w k c', w = len(cos_y))
    offset = stack((dx, dy, dz), dim = -1) + orig
    return einx.add('w k c, w c -> w k c', cat((xy, z), dim = -1), offset)

def world_to_frame_points(world_pts, dx, dy, dz, yaw, origin = (0., 0., 0.)):
    """Inverse of `transform_frame_points`: map world points (..., 3) into shifted/rotated frame local coords."""
    pts = to_tensor(world_pts)
    frame_origin = tensor(
        [origin[0] + dx, origin[1] + dy, origin[2] + dz],
        dtype = pts.dtype, device = pts.device
    )
    rel = pts - frame_origin
    cos_y, sin_y = math.cos(-yaw), math.sin(-yaw)
    loc_x = cos_y * rel[..., 0] - sin_y * rel[..., 1]
    loc_y = sin_y * rel[..., 0] + cos_y * rel[..., 1]
    return stack((loc_x, loc_y, rel[..., 2]), dim = -1)

def _transform_strike_pos(base_strike, world_params):
    return transform_frame_points(
        base_strike, world_params['piano_dx'], world_params['piano_dy'],
        world_params['piano_dz'], world_params['piano_yaw']
    )

class RewardWeights:
    progress = 11.
    hit_bonus = 7.5
    overpress = 0.6
    reach_xy = 1.6
    reach_z = 1.3
    inactive_clearance = 16.
    scratch_reach = 1.5
    extra_relu = 30.
    extra_step = 7.5
    release_relu = 14.
    release_step = 3.
    smooth = 0.05

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

class HandRewardTerms(NamedTuple):
    hit: Tensor
    reach: Tensor
    allowed: Tensor
    active_or_grace: Tensor
    extra_boost: Tensor
    hits: float
    actives: float

class BimanualSchedule(Module):
    # timeline & initial pose
    grace_steps = 3
    time_norm = 14.
    default_keys = (5, 28)
    default_finger = 2
    pre_offset = 3
    init_thumb_max = 0.08
    init_finger_max = -0.22
    # observation normalization
    obs_q_scale = 1.2
    obs_dq_scale = 4.5
    obs_key_scale = 8.
    obs_pos_scale = 5.
    obs_center = (0., 0.05, 0.03)
    obs_q_clip = (-2., 2.)
    obs_key_clip = (-0.5, 2.)
    # reward shaping
    min_target_ang = 0.06
    hit_eval_thresh = 0.055
    overpress_ang = 0.155
    hit_beta = 50.
    overpress_beta = 40.
    clearance_beta = 80.
    press_z_offset = 0.0068
    hover_z_offset = 0.032
    clear_z_floor = 0.058
    reach_xy_scale = 0.018
    reach_z_scale = 0.016
    scratch_reach_scale = 0.032
    extra_relu_thresh = 0.006
    extra_step_thresh = 0.032
    release_relu_thresh = 0.012
    release_step_thresh = 0.026
    relu_beta = 70.
    step_beta = 60.
    residual_scale_1h = (0.036, 0.036, 0.032, 0.20, 0.28, 0.18, 0.18, 0.18, 0.18, 0.80, 0.80, 0.80, 0.80, 0.80)

    def __init__(
        self,
        events,
        recon_strike_pos,
        a_retarget,
        total_steps,
        use_human_prior = True,
        weights = None,
        **overrides
    ):
        super().__init__()
        apply_overrides(self, overrides)
        self.events = events
        self.n_events = len(events)
        self.total_steps = total_steps
        self.use_human_prior = use_human_prior
        self.weights = default(weights, RewardWeights())

        self.recon_strike_pos = to_tensor(recon_strike_pos)
        self.a_retarget_t = to_tensor(a_retarget)

        sched_tensors = self._build_schedule_tensors(
            events, total_steps, self.grace_steps, self.time_norm, self.default_keys, self.default_finger
        )
        act_norm = act_to_norm(self.a_retarget_t)
        if use_human_prior:
            steps = arange(total_steps)
            retarget_now = act_norm
            retarget_d1 = act_norm[(steps + 1).clamp(max = total_steps - 1)] - act_norm
            retarget_d2 = act_norm[(steps + 2).clamp(max = total_steps - 1)] - act_norm
        else:
            retarget_now = torch.zeros_like(act_norm)
            retarget_d1 = torch.zeros_like(act_norm)
            retarget_d2 = torch.zeros_like(act_norm)

        self.event_start_steps = tensor([max(0, ev.start_step - self.pre_offset) for ev in events], dtype = torch.long)
        self.event_init_a = self.a_retarget_t[self.event_start_steps].clone()
        for hand in range(N_HANDS):
            off = hand * N_ACT_1H
            self.event_init_a[:, off + 9].clamp_(max = self.init_thumb_max)
            self.event_init_a[:, off + 10 : off + 14].clamp_(max = self.init_finger_max)

        buffers = dict(
            a_retarget = self.a_retarget_t,
            a_ret_now = retarget_now,
            a_ret_d1 = retarget_d1,
            a_ret_d2 = retarget_d2,
            target_pos = self.recon_strike_pos[sched_tensors['cur_or_next_key']],
            next_pos = self.recon_strike_pos[sched_tensors['next_key']],
            act_low = ACT_LOW,
            act_high = ACT_HIGH,
            act_mid = ACT_MID,
            act_half = ACT_HALF,
            res_scale = repeat(tensor(self.residual_scale_1h), 'a -> (h a)', h = N_HANDS),
            center = tensor(self.obs_center),
            **sched_tensors
        )
        for name, buf in buffers.items():
            self.register_buffer(name, buf)

    @staticmethod
    def _build_schedule_tensors(events, total_steps, grace_steps, time_norm, default_keys, default_finger):
        grace_key = full((N_HANDS, total_steps), -1, dtype = torch.long)
        cur_or_next = zeros((N_HANDS, total_steps), dtype = torch.long)
        next_key = zeros((N_HANDS, total_steps), dtype = torch.long)
        active_finger = full((N_HANDS, total_steps), default_finger, dtype = torch.long)
        event_id = zeros((N_HANDS, total_steps), dtype = torch.long)
        is_active = zeros((N_HANDS, total_steps))
        note_phase = zeros((N_HANDS, total_steps))
        time_to_next = ones((N_HANDS, total_steps))

        for hand in range(N_HANDS):
            hand_events = [(g_idx, ev) for g_idx, ev in enumerate(events) if ev.hand == hand]
            if not hand_events:
                cur_or_next[hand] = default_keys[hand]
                next_key[hand] = default_keys[hand]
                continue

            first_idx, first_ev = hand_events[0]
            event_id[hand] = first_idx
            cur_or_next[hand] = first_ev.note_idx
            next_key[hand] = hand_events[min(1, len(hand_events) - 1)][1].note_idx
            active_finger[hand] = first_ev.finger_hint

            for local_idx, (global_idx, ev) in enumerate(hand_events):
                nxt = hand_events[min(local_idx + 1, len(hand_events) - 1)][1]
                start, end = ev.start_step, min(total_steps, ev.end_step)
                if start >= end:
                    continue

                press_end = min(end, start + ev.hold_steps)
                event_id[hand, start:end] = global_idx
                cur_or_next[hand, start:end] = ev.note_idx
                next_key[hand, start:end] = nxt.note_idx
                active_finger[hand, start:end] = ev.finger_hint
                is_active[hand, start:press_end] = 1.
                note_phase[hand, start:press_end] = arange(press_end - start, dtype = torch.float32) / max(1, ev.hold_steps)

                if press_end < end:
                    note_phase[hand, press_end:end] = arange(end - press_end, dtype = torch.float32) / max(1, end - press_end)
                    grace_key[hand, press_end : min(end, press_end + grace_steps)] = ev.note_idx

                rem_steps = nxt.start_step - arange(start, end, dtype = torch.float32)
                time_to_next[hand, start:end] = (rem_steps / time_norm).clamp(0., 1.)

            pre_end = min(total_steps, first_ev.start_step)
            if pre_end > 0:
                pre_steps = first_ev.start_step - arange(pre_end, dtype = torch.float32)
                time_to_next[hand, :pre_end] = (pre_steps / time_norm).clamp(0., 1.)

            last_idx, last_ev = hand_events[-1]
            tail = min(total_steps, last_ev.end_step)
            event_id[hand, tail:] = last_idx
            cur_or_next[hand, tail:] = last_ev.note_idx
            next_key[hand, tail:] = last_ev.note_idx
            active_finger[hand, tail:] = last_ev.finger_hint

        return dict(
            cur_or_next_key = cur_or_next, next_key = next_key, grace_key = grace_key, active_finger = active_finger,
            event_id = event_id, is_active = is_active, note_phase = note_phase, time_to_next = time_to_next
        )

    def decode_action(self, step_idx, action_norm):
        if not self.use_human_prior:
            return (self.act_mid + self.act_half * action_norm).clamp(self.act_low, self.act_high)
        base = self.a_retarget[step_idx.clamp(0, self.total_steps - 1)]
        return (base + self.res_scale * action_norm).clamp(self.act_low, self.act_high)

    @property
    def supermimic_spec(self):
        return dict(
            dim_state = DIM_STATE,
            dim_action = N_ACT,
            dim_sim_context = DIM_SIM_CONTEXT,
            num_contacts = N_KEYS,
            contact_thresh = KEY_PRESS_THRESH
        )

    def build_obs(self, step_idx, state, prev_act):
        step_c = step_idx.clamp(0, self.total_steps - 1)
        q_hand, dq_hand, key_angles = state.split((N_HAND_DOFS, N_HAND_DOFS, N_KEYS), dim = -1)

        hand_feats = []
        for hand in range(N_HANDS):
            cur_key_ang = batched_index_select(key_angles, self.cur_or_next_key[hand, step_c], dim = 1)
            scalars = stack((
                self.is_active[hand, step_c], self.note_phase[hand, step_c],
                self.time_to_next[hand, step_c], cur_key_ang * self.obs_key_scale
            ), dim = -1)
            hand_feats.append(cat((
                (self.target_pos[hand, step_c] - self.center) * self.obs_pos_scale,
                (self.next_pos[hand, step_c] - self.center) * self.obs_pos_scale,
                scalars
            ), dim = -1))

        return cat((
            (q_hand * self.obs_q_scale).clamp(*self.obs_q_clip),
            (dq_hand / self.obs_dq_scale).clamp(*self.obs_q_clip),
            ((prev_act - self.act_mid) / self.act_half).clamp(-1., 1.),
            (key_angles * self.obs_key_scale).clamp(*self.obs_key_clip),
            *hand_feats,
            self.a_ret_now[step_c],
            self.a_ret_d1[step_c],
            self.a_ret_d2[step_c]
        ), dim = -1)

    def _hand_reward(self, hand, step_c, key_angles, hand_tips, world_strike, edit_tensors, differentiable):
        w = self.weights
        event_ids = self.event_id[hand, step_c]
        active = self.is_active[hand, step_c]
        cur_key = self.cur_or_next_key[hand, step_c]
        grace_key = self.grace_key[hand, step_c]
        target_ang = edit_tensors['target_ang'][event_ids]
        key_ang = batched_index_select(key_angles, cur_key, dim = 1)

        has_grace = (grace_key >= 0).float()
        allowed = (
            einx.multiply('b k, b -> b k', F.one_hot(cur_key, N_KEYS).float(), active)
            + einx.multiply('b k, b -> b k', F.one_hot(grace_key.clamp(min = 0), N_KEYS).float(), has_grace)
        )

        progress = (key_ang / target_ang.clamp(min = self.min_target_ang)).clamp(0., 1.)
        bonus = soft_step(key_ang - target_ang, self.hit_beta, differentiable)
        over = w.overpress * soft_relu(key_ang - self.overpress_ang, self.overpress_beta, differentiable)
        hit_rew = active * edit_tensors['hit_boost'][event_ids] * (w.progress * progress + w.hit_bonus * bonus - over)

        target_xyz = batched_index_select(world_strike, cur_key, dim = 1).clone()
        target_xyz[:, :2] = target_xyz[:, :2] + edit_tensors['xy_nudge'][event_ids]

        if self.use_human_prior:
            finger = self.active_finger[hand, step_c]
            tip = batched_index_select(hand_tips, finger, dim = 1)
            press_depth = self.press_z_offset + edit_tensors['z_nudge'][event_ids]
            goal_z = target_xyz[:, 2] - press_depth * active + self.hover_z_offset * (1. - active)
            dist_xy = safe_norm(tip[:, :2] - target_xyz[:, :2])
            dist_z = torch.sqrt((tip[:, 2] - goal_z).square() + 1e-8)

            idle_mask = 1. - F.one_hot(finger, N_FINGERS).float()
            low_idle = soft_relu(self.clear_z_floor - hand_tips[:, :, 2], self.clearance_beta, differentiable) * idle_mask
            reach_rew = (
                w.reach_xy * torch.exp(-dist_xy / self.reach_xy_scale)
                + w.reach_z * torch.exp(-dist_z / self.reach_z_scale)
                - w.inactive_clearance * reduce(low_idle, 'b f -> b', 'sum')
            )
        else:
            dists = safe_norm(einx.subtract('b f c, b c -> b f c', hand_tips, target_xyz))
            reach_rew = w.scratch_reach * torch.exp(-dists.min(dim = 1).values / self.scratch_reach_scale)

        hits = 0. if differentiable else (active * (key_ang >= self.hit_eval_thresh)).sum().item()
        actives = 0. if differentiable else active.sum().item()
        return HandRewardTerms(
            hit = hit_rew,
            reach = reach_rew,
            allowed = allowed,
            active_or_grace = torch.maximum(active, has_grace),
            extra_boost = edit_tensors['extra_boost'][event_ids],
            hits = hits,
            actives = actives
        )

    def compute_reward(
        self,
        step_idx,
        next_state,
        world_strike,
        kin,
        action_cmd,
        prev_act,
        action_norm,
        edit_tensors,
        prior_weight = 0.,
        differentiable = False
    ):
        w = self.weights
        step_c = step_idx.clamp(0, self.total_steps - 1)
        key_angles = next_state[:, 2 * N_HAND_DOFS:]
        tips = kin(next_state[:, :N_HAND_DOFS])

        left = self._hand_reward(0, step_c, key_angles, tips[:, 0], world_strike, edit_tensors, differentiable)
        right = self._hand_reward(1, step_c, key_angles, tips[:, 1], world_strike, edit_tensors, differentiable)

        allowed_keys = (left.allowed + right.allowed).clamp(0., 1.)
        any_active = torch.maximum(left.active_or_grace, right.active_or_grace)
        extra_scale = torch.maximum(left.extra_boost, right.extra_boost)

        non_target = key_angles * (1. - allowed_keys)
        extra_pen = extra_scale * (
            w.extra_relu * soft_relu(non_target - self.extra_relu_thresh, self.relu_beta, differentiable).sum(dim = 1)
            + w.extra_step * soft_step(non_target - self.extra_step_thresh, self.step_beta, differentiable).sum(dim = 1)
        )
        release_pen = (1. - any_active) * (
            w.release_relu * soft_relu(key_angles - self.release_relu_thresh, self.relu_beta, differentiable).sum(dim = 1)
            + w.release_step * soft_step(key_angles - self.release_step_thresh, self.step_beta, differentiable).sum(dim = 1)
        )

        use_prior_pen = self.use_human_prior and prior_weight > 0.
        reward_prior = (-prior_weight * action_norm.square().mean(dim = 1)) if use_prior_pen else 0.
        reward_smooth = -w.smooth * ((action_cmd - prev_act) / self.act_half).square().mean(dim = 1)
        reward = left.hit + right.hit + left.reach + right.reach + reward_prior + reward_smooth - release_pen - extra_pen
        extra_count = 0. if differentiable else (non_target >= KEY_PRESS_THRESH).any(dim = 1).sum().item()
        return reward, left.hits + right.hits, left.actives + right.actives, extra_count

    def build_critic_obs(self, step_idx, state, prev_act, world_params, world_strike, kin, obs = None, sim_ctx = None):
        """Build asymmetric privileged critic observation: base obs + sim_ctx + true shifted target & tip errors."""
        base_obs = obs if exists(obs) else self.build_obs(step_idx, state, prev_act)
        step_c = step_idx.clamp(0, self.total_steps - 1)
        ctx = sim_ctx if exists(sim_ctx) else pack_sim_context(world_params)
        tips = kin(state[:, :N_HAND_DOFS])

        hand_priv = []
        for hand in range(N_HANDS):
            cur_key = self.cur_or_next_key[hand, step_c]
            true_xyz = batched_index_select(world_strike, cur_key, dim = 1)
            nom_xyz = self.target_pos[hand, step_c]
            tip_xyz = batched_index_select(tips[:, hand], self.active_finger[hand, step_c], dim = 1)
            hand_priv.append(cat((
                ((true_xyz - nom_xyz) * 100.).clamp(-4., 4.),
                ((tip_xyz - true_xyz) * 20.).clamp(-4., 4.)
            ), dim = -1))

        return cat((base_obs, ctx, *hand_priv), dim = -1)

    def build_env_tokens(self, step_idx, state):
        """Deployable local egocentric piano key tokens (B, 12, 8): LH/RH [far, -2, -1, 0, +1, +2]."""
        step_c = step_idx.clamp(0, self.total_steps - 1)
        key_angles = state[:, 2 * N_HAND_DOFS:]
        b = step_c.shape[0]
        dev = state.device
        offs = tensor(PIANO_KEY_OFFSETS, dtype = torch.long, device = dev)
        is_black_t = IS_BLACK.to(dev).float()
        k_grid = arange(N_KEYS, device = dev)[None, :]

        hand_tokens = []
        for hand in range(N_HANDS):
            h_sign = -1. if hand == 0 else 1.
            ck = self.cur_or_next_key[hand, step_c]
            nk = self.next_key[hand, step_c]
            act = self.is_active[hand, step_c]
            ttn = self.time_to_next[hand, step_c]

            idx = ck[:, None] + offs[None, :]
            valid = (idx >= 0) & (idx < N_KEYS)
            idx_c = idx.clamp(0, N_KEYS - 1)
            ang = key_angles.gather(1, idx_c) * self.obs_key_scale
            blk = is_black_t[idx_c]
            is_tgt = (offs == 0).float()[None, :].expand(b, -1) * act[:, None]
            is_nxt = (idx == nk[:, None]).float() * valid.float()
            local_tok = stack((
                full((b, 5), h_sign, device = dev),
                zeros((b, 5), device = dev),
                (offs.float() / 2.)[None, :].expand(b, -1),
                valid.float(),
                blk * valid.float(),
                (ang * valid.float()).clamp(*self.obs_key_clip),
                is_tgt,
                is_nxt
            ), dim = -1)

            lo_k = 0 if hand == 0 else MIDDLE_C_KEY_IDX
            hi_k = MIDDLE_C_KEY_IDX if hand == 0 else N_KEYS
            side_mask = (k_grid >= lo_k) & (k_grid < hi_k) & ((k_grid - ck[:, None]).abs() > 2)
            far_max = (key_angles * side_mask.float()).max(dim = -1).values * self.obs_key_scale
            far_tok = stack((
                full((b,), h_sign, device = dev),
                ones(b, device = dev),
                zeros(b, device = dev),
                ones(b, device = dev),
                zeros(b, device = dev),
                far_max.clamp(*self.obs_key_clip),
                zeros(b, device = dev),
                ttn
            ), dim = -1)[:, None, :]

            hand_tokens.append(cat((far_tok, local_tok), dim = 1))

        return cat(hand_tokens, dim = 1)

    def extract_bipartite_contacts(self, step_idx, state, world_strike, kin):
        """Privileged physical contacts: embodiment fingertips (W, 10), local keys (W, 12), pairs (W, 10, 12)."""
        step_c = step_idx.clamp(0, self.total_steps - 1)
        q_hand = state[:, :N_HAND_DOFS]
        key_angles = state[:, 2 * N_HAND_DOFS:]
        w = step_c.shape[0]

        allowed = torch.zeros_like(key_angles)
        for hand in range(N_HANDS):
            act = self.is_active[hand, step_c]
            ck = self.cur_or_next_key[hand, step_c]
            gk = self.grace_key[hand, step_c]
            has_g = (gk >= 0).float()
            allowed = allowed + (
                einx.multiply('b k, b -> b k', F.one_hot(ck, N_KEYS).float(), act)
                + einx.multiply('b k, b -> b k', F.one_hot(gk.clamp(min = 0), N_KEYS).float(), has_g)
            )
        allowed = allowed.clamp(0., 1.) > 0.5
        key_thresh = where(allowed, full((w, N_KEYS), KEY_PRESS_THRESH), full((w, N_KEYS), PIANO_GRAZE_THRESH))
        key_hit = key_angles >= key_thresh

        tips = rearrange(kin(q_hand), 'b h f c -> b (h f) c')
        diff = tips[:, :, None, :] - world_strike[:, None, :, :]
        tip_key = (diff[..., :2].norm(dim = -1) < 0.018) & (diff[..., 2].abs() < 0.022) & key_hit[:, None, :]
        emb_c = tip_key.any(dim = -1).float()

        offs = tensor(PIANO_KEY_OFFSETS, dtype = torch.long)
        k_grid = arange(N_KEYS)[None, :]
        env_parts = []
        pair_parts = []
        for hand in range(N_HANDS):
            ck = self.cur_or_next_key[hand, step_c]
            idx = ck[:, None] + offs[None, :]
            valid = (idx >= 0) & (idx < N_KEYS)
            idx_c = idx.clamp(0, N_KEYS - 1)

            local_hit = valid & key_hit.gather(1, idx_c)
            local_hit = local_hit & ~((offs != 0)[None, :] & allowed.gather(1, idx_c))

            lo_k = 0 if hand == 0 else MIDDLE_C_KEY_IDX
            hi_k = MIDDLE_C_KEY_IDX if hand == 0 else N_KEYS
            far_mask = (k_grid >= lo_k) & (k_grid < hi_k) & ((k_grid - ck[:, None]).abs() > 2) & (~allowed)
            far_hit = (key_hit & far_mask).any(dim = -1, keepdim = True)
            env_parts.append(cat((far_hit, local_hit), dim = -1).float())

            idx_exp = repeat(idx_c, 'b s -> b i s', i = N_FINGERS_TOTAL)
            pair_local = tip_key.gather(2, idx_exp) & local_hit[:, None, :]
            pair_far = (tip_key & far_mask[:, None, :]).any(dim = -1, keepdim = True)
            pair_parts.append(cat((pair_far, pair_local), dim = -1).float())

        return emb_c, cat(env_parts, dim = -1), cat(pair_parts, dim = -1)

# actor-critic (x-mlps-pytorch + optional VisionSimba & asymmetric privileged critic), BC & eval

class BimanualShadowActorCritic(Module):
    def __init__(
        self,
        obs_dim = OBS_DIM,
        act_dim = N_ACT,
        hidden = 224,
        init_log_std = -2.1,
        log_std_bounds = (-3.5, -0.5),
        actor_gain = 0.05,
        critic_obs_dim = None,
        use_vision = False,
        vision_cameras = DEFAULT_VISION_CAMERAS,
        vision_image_size = DEFAULT_VISION_SIZE,
        vision_fovy = None,
        vision_dim = 32,
        vision_depth = 2,
        vision_dim_proj = 16,
        vision_dim_out = 64,
        vision_downsample_factor = 4,
        vision_share_params = False,
        vision_view_embed_mode = 'film',
        vision_combine_views = 'concat',
        vision_pool_weight = None,
        vision_coord_conv = True,
        vision_init_scale = 0.05,
        critic_uses_vision = False,
        contact_plan_spec: BipartiteContactSpec | None = None,
        plan_dim_hidden = 64,
        plan_num_bins = 4,
        plan_bin_width = 5,
        plan_onset_only = True,
        plan_env_competitive = False,
        plan_init_scale = 0.05,
        use_popart = True,
        popart_beta = 0.10
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.critic_obs_dim = default(critic_obs_dim, obs_dim)
        self.act_dim = act_dim
        self.dim_hidden = hidden
        self.log_std_bounds = log_std_bounds
        self.use_vision = bool(use_vision)
        self.critic_uses_vision = bool(critic_uses_vision and use_vision)
        self.use_contact_plan = exists(contact_plan_spec)
        self.is_asymmetric = self.critic_obs_dim != self.obs_dim or (self.use_vision and not self.critic_uses_vision)

        if self.use_vision:
            cams = tuple(vision_cameras) if isinstance(vision_cameras, (tuple, list)) else (vision_cameras,)
            img_sz = vision_image_size if isinstance(vision_image_size, (tuple, list)) else (vision_image_size, vision_image_size)
            self.vision_config = dict(
                cameras = cams,
                image_size = (int(img_sz[0]), int(img_sz[1])),
                fovy = vision_fovy
            )
            self.vision_encoder = VisionSimba(
                dim = vision_dim,
                channels = 3,
                dim_out = vision_dim_out,
                depth = vision_depth,
                expansion_factor = 2.0,
                dim_proj = vision_dim_proj,
                image_size = self.vision_config['image_size'],
                downsample_factor = vision_downsample_factor,
                coord_conv = vision_coord_conv,
                pool_weight = vision_pool_weight,
                num_views = len(cams),
                share_params = vision_share_params,
                view_embed_mode = vision_view_embed_mode,
                combine_views = vision_combine_views
            )
            self.dim_vis = int(self.vision_encoder.dim_out)
            self.vision_norm = RMSNorm(self.dim_vis, elementwise_affine = False)
            self.vision_scale = Parameter(full((self.dim_vis,), float(vision_init_scale)))
        else:
            self.vision_config = None
            self.vision_encoder = None
            self.vision_norm = None
            self.vision_scale = None
            self.dim_vis = 0

        if self.use_contact_plan:
            self.planner_ctx = torch.nn.Sequential(
                Linear(obs_dim + self.dim_vis, 128), torch.nn.SiLU(), Linear(128, 128), torch.nn.SiLU()
            )
            self.contact_planner = BipartiteContactHead(
                ctx_dim = 128,
                spec = contact_plan_spec,
                dim = plan_dim_hidden,
                num_bins = plan_num_bins,
                bin_width = plan_bin_width,
                onset_only = plan_onset_only,
                env_competitive = plan_env_competitive,
                dim_action = 0
            )
            self.plan_dim = int(self.contact_planner.plan_dim)
            self.plan_norm = RMSNorm(self.plan_dim, elementwise_affine = False)
            self.plan_scale = Parameter(full((self.plan_dim,), float(plan_init_scale)))
        else:
            self.planner_ctx = None
            self.contact_planner = None
            self.plan_dim = 0
            self.plan_norm = None
            self.plan_scale = None

        actor_in_dim = obs_dim + self.dim_vis + self.plan_dim
        critic_in_dim = self.critic_obs_dim + (self.dim_vis if self.critic_uses_vision else 0) + self.plan_dim
        self.actor_net = _ortho_mlp(actor_in_dim, hidden, hidden, act_dim, final_gain = actor_gain)
        self.log_std = Parameter(full((act_dim,), init_log_std))

        # optional PopArt value head - van Hasselt et al. (2016)

        if use_popart:
            self.critic_net = _ortho_mlp(critic_in_dim, hidden, hidden, activate_last = True)
            self.popart = PopArt(hidden, 1, beta = popart_beta, init_gain = 1.)
        else:
            self.critic_net = _ortho_mlp(critic_in_dim, hidden, hidden, 1, final_gain = 1., squeeze_out = True)
            self.popart = None

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if exists(self.popart):
            legacy_w = prefix + 'critic_net.layers.2.weight'
            legacy_b = prefix + 'critic_net.layers.2.bias'
            if legacy_w in state_dict and (prefix + 'popart.linear.weight') not in state_dict:
                state_dict[prefix + 'popart.linear.weight'] = state_dict.pop(legacy_w)
                state_dict[prefix + 'popart.linear.bias'] = state_dict.pop(legacy_b)

            val_mean = state_dict.pop(prefix + 'val_mean', None)
            val_var = state_dict.pop(prefix + 'val_var', None)
            state_dict.pop(prefix + 'val_std', None)
            val_init = state_dict.pop(prefix + 'val_initialized', None)

            if (prefix + 'popart.mean') not in state_dict:
                mean_t = val_mean.reshape(1) if exists(val_mean) else self.popart.mean.new_zeros((1,))
                var_t = val_var.reshape(1) if exists(val_var) else self.popart.var.new_ones((1,))
                step_val = int(round(1. / self.popart.beta)) if (exists(val_init) and bool(val_init.item())) else 0
                state_dict[prefix + 'popart.mean'] = mean_t.to(self.popart.mean)
                state_dict[prefix + 'popart.var'] = var_t.to(self.popart.var)
                state_dict[prefix + 'popart.step'] = self.popart.step.new_full((1,), step_val)
        else:
            for name in ('val_mean', 'val_std', 'val_var', 'val_initialized'):
                state_dict.pop(prefix + name, None)

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def device(self):
        return self.log_std.device

    def encode_vision(self, vis):
        assert self.use_vision and exists(vis), 'vision tensor required when use_vision = True'
        if vis.ndim >= 4 and vis.shape[-1] == 3 and vis.shape[-3] != 3:
            vis = rearrange(vis, '... h w c -> ... c h w')
        if self.vision_encoder.num_views == 1 and vis.ndim == 5 and vis.shape[1] == 1:
            vis = vis[:, 0]
        imgs = vis.float() * (2. / 255.) - 1. if vis.dtype == torch.uint8 else vis.float() * 2. - 1.
        return self.vision_norm(self.vision_encoder(imgs)) * self.vision_scale

    def compute_plan(self, obs, env_tokens, vis_feat = None, detach_vis = True):
        if not self.use_contact_plan:
            return None, None
        assert exists(env_tokens), 'env_tokens required when use_contact_plan = True'
        vf = vis_feat.detach() if (exists(vis_feat) and detach_vis) else vis_feat
        ctx_in = cat((obs, vf), dim = -1) if exists(vf) else obs
        out = self.contact_planner(self.planner_ctx(ctx_in), env_tokens)
        return self.contact_planner.make_plan_vec(out), out

    def _actor_input(self, obs, vis = None, vis_feat = None, env_tokens = None, plan_vec = None):
        parts = [obs]
        if self.use_vision:
            feat = vis_feat if exists(vis_feat) else self.encode_vision(vis)
            parts.append(feat)
        else:
            feat = None
        if self.use_contact_plan:
            pv = plan_vec if exists(plan_vec) else self.compute_plan(obs, env_tokens, vis_feat = feat)[0]
            parts.append(self.plan_norm(pv.detach()) * self.plan_scale)
        return parts[0] if len(parts) == 1 else cat(parts, dim = -1)

    def _critic_input(self, critic_obs, vis = None, vis_feat = None, plan_vec = None):
        parts = [critic_obs]
        if self.critic_uses_vision:
            feat = vis_feat if exists(vis_feat) else self.encode_vision(vis)
            parts.append(feat.detach())
        if self.use_contact_plan:
            assert exists(plan_vec), 'plan_vec required for critic when use_contact_plan = True'
            parts.append(self.plan_norm(plan_vec.detach()) * self.plan_scale.detach())
        return parts[0] if len(parts) == 1 else cat(parts, dim = -1)

    def actor_latent(self, obs, vis = None, vis_feat = None, env_tokens = None, plan_vec = None):
        x = self._actor_input(obs, vis = vis, vis_feat = vis_feat, env_tokens = env_tokens, plan_vec = plan_vec)
        for layer in self.actor_net.layers[:-1]:
            x = layer(x)
        return x

    def critic_latent(self, critic_obs, vis = None, vis_feat = None, plan_vec = None):
        x = self._critic_input(critic_obs, vis = vis, vis_feat = vis_feat, plan_vec = plan_vec)
        if exists(self.popart):
            return self.critic_net(x)
        for layer in self.critic_net.layers[:-1]:
            x = layer(x)
        return x

    def actor_parameters(self):
        groups = [self.actor_net.parameters()]
        if self.use_vision:
            groups.extend((self.vision_encoder.parameters(), (self.vision_scale,)))
        if self.use_contact_plan:
            groups.append((self.plan_scale,))
        return chain(*groups)

    def rl_actor_parameters(self):
        return chain(self.actor_parameters(), (self.log_std,))

    def rl_critic_parameters(self):
        if exists(self.popart):
            return chain(self.critic_net.parameters(), self.popart.parameters())
        return self.critic_net.parameters()

    def planner_parameters(self):
        if not self.use_contact_plan:
            return iter(())
        return chain(self.planner_ctx.parameters(), self.contact_planner.parameters())

    def actor_mean(self, obs, vis = None, vis_feat = None, env_tokens = None, plan_vec = None):
        return torch.tanh(self.actor_net(self._actor_input(
            obs, vis = vis, vis_feat = vis_feat, env_tokens = env_tokens, plan_vec = plan_vec
        )))

    def value(self, critic_obs, vis = None, vis_feat = None, plan_vec = None):
        if exists(self.popart):
            return self.popart(self.critic_latent(critic_obs, vis = vis, vis_feat = vis_feat, plan_vec = plan_vec))
        return self.critic_net(self._critic_input(critic_obs, vis = vis, vis_feat = vis_feat, plan_vec = plan_vec))

    def dist(self, obs, vis = None, vis_feat = None, env_tokens = None, plan_vec = None):
        mean = self.actor_mean(obs, vis = vis, vis_feat = vis_feat, env_tokens = env_tokens, plan_vec = plan_vec)
        return Normal(mean, self.log_std.clamp(*self.log_std_bounds).exp().expand_as(mean))

    def act(self, obs, critic_obs = None, vis = None, env_tokens = None, return_plan = False):
        vis_feat = self.encode_vision(vis) if self.use_vision else None
        plan_vec, _ = self.compute_plan(obs, env_tokens, vis_feat = vis_feat) if self.use_contact_plan else (None, None)
        dist = self.dist(obs, vis_feat = vis_feat, plan_vec = plan_vec)
        action = dist.sample()
        c_obs = critic_obs if exists(critic_obs) else obs
        val = self.value(c_obs, vis_feat = vis_feat, plan_vec = plan_vec)
        if return_plan:
            return action, dist.log_prob(action).sum(dim = -1), val, plan_vec
        return action, dist.log_prob(action).sum(dim = -1), val

    def evaluate(self, obs, action, critic_obs = None, vis = None, env_tokens = None, plan_vec = None, return_latents = False):
        c_obs = critic_obs if exists(critic_obs) else obs
        vis_feat = self.encode_vision(vis) if self.use_vision else None
        if self.use_contact_plan and not exists(plan_vec):
            plan_vec, _ = self.compute_plan(obs, env_tokens, vis_feat = vis_feat)
        if not return_latents:
            dist = self.dist(obs, vis_feat = vis_feat, plan_vec = plan_vec)
            return (
                dist.log_prob(action).sum(dim = -1),
                self.value(c_obs, vis_feat = vis_feat, plan_vec = plan_vec),
                dist.entropy().sum(dim = -1)
            )

        actor_h = self.actor_latent(obs, vis_feat = vis_feat, plan_vec = plan_vec)
        mean = torch.tanh(self.actor_net.layers[-1](actor_h))
        dist = Normal(mean, self.log_std.clamp(*self.log_std_bounds).exp().expand_as(mean))
        critic_h = self.critic_latent(c_obs, vis_feat = vis_feat, plan_vec = plan_vec)
        val = self.popart(critic_h) if exists(self.popart) else rearrange(self.critic_net.layers[-1](critic_h), '... 1 -> ...')
        return dist.log_prob(action).sum(dim = -1), val, dist.entropy().sum(dim = -1), actor_h, critic_h

    def make_deploy_fn(self, sched):
        dev = self.device

        def step_fn(step, q_hand, dq_hand, key_angles, prev_act, vis = None):
            state = rearrange(cat((to_tensor(q_hand), to_tensor(dq_hand), to_tensor(key_angles))), 'd -> 1 d')
            prev = rearrange(to_tensor(prev_act), 'a -> 1 a')
            step_idx = tensor([step], dtype = torch.long)
            obs = sched.build_obs(step_idx, state, prev).to(dev)
            env_tok = sched.build_env_tokens(step_idx, state).to(dev) if self.use_contact_plan else None
            vis_t = vis.to(dev) if exists(vis) else None
            with temp_eval(self), torch.no_grad():
                act_norm = self.actor_mean(obs, vis = vis_t, env_tokens = env_tok).cpu()
                return sched.decode_action(step_idx, act_norm)[0]

        step_fn.vision_config = self.vision_config
        return step_fn

def train_bimanual_bc(
    policy,
    sched,
    model,
    *,
    hand_dof_start = HAND_DOF_START,
    n_env_dofs = N_KEYS,
    act_low = ACT_LOW,
    act_high = ACT_HIGH,
    synergy_fn = synergy_2h_to_ctrl_40,
    act_to_norm_fn = act_to_norm,
    vision_fovy = PIANO_VISION_FOVY,
    extract_bipartite_fn = None,
    epochs = 60,
    planner_epochs = 8,
    lr = 3e-3,
    num_worlds = 16,
    batch_size = 512,
    init_q_noise = 0.006,
    act_noise = 0.004,
    seed = 0
):
    torch.manual_seed(seed)
    gen = make_generator(seed)
    dev = policy.device
    engine = BatchedEngine(model, nworld = num_worlds)
    vis_rig = None
    if policy.use_vision:
        vc = policy.vision_config
        vis_rig = ShadowVisionRig(
            model, engine,
            cameras = vc['cameras'], image_size = vc['image_size'],
            fovy = default(vc['fovy'], vision_fovy)
        )

    ctrl0 = synergy_fn(sched.a_retarget_t[0])
    n_ctrl = len(ctrl0)
    q0 = zeros((num_worlds, model.nq))
    q_noise = torch.randn((num_worlds, n_ctrl), generator = gen) * init_q_noise
    q0[:, hand_dof_start : hand_dof_start + n_ctrl] = ctrl0 + q_noise
    engine.set_state(to_numpy(q0), to_numpy(zeros((num_worlds, model.nv))))

    need_plan = policy.use_contact_plan
    obs_list, act_list, vis_list, env_list = [], [], [], []
    emb_c_list, env_c_list, pair_c_list = [], [], []
    prev_act = repeat(sched.a_retarget_t[0], 'a -> w a', w = num_worlds).clone()

    with torch.no_grad():
        init_emb = init_env = None
        if need_plan and exists(extract_bipartite_fn):
            qpos_t, qvel_t = (to_tensor(a) for a in engine.get_state())
            st0 = cat((qpos_t[:, hand_dof_start:], qvel_t[:, hand_dof_start:], qpos_t[:, :n_env_dofs]), dim = -1)
            init_emb, init_env, _ = extract_bipartite_fn(zeros((num_worlds,), dtype = torch.long), st0)

        for step in range(sched.total_steps):
            qpos_t, qvel_t = (to_tensor(a) for a in engine.get_state())
            state = cat((qpos_t[:, hand_dof_start:], qvel_t[:, hand_dof_start:], qpos_t[:, :n_env_dofs]), dim = -1)
            step_idx = full((num_worlds,), step, dtype = torch.long)
            obs_list.append(sched.build_obs(step_idx, state, prev_act))
            if need_plan:
                env_list.append(sched.build_env_tokens(step_idx, state))
            if exists(vis_rig):
                vis_list.append(vis_rig.render_uint8(engine))

            target_act = sched.a_retarget_t[step]
            act_dim = len(act_low)
            target_norm = zeros(act_dim) if sched.use_human_prior else act_to_norm_fn(target_act)
            act_list.append(repeat(target_norm, 'a -> w a', w = num_worlds))

            noisy_act = (target_act + torch.randn((num_worlds, act_dim), generator = gen) * act_noise).clamp(act_low, act_high)
            engine.step(ctrl = to_engine_ctrl(synergy_fn(noisy_act)), substeps = SUBSTEPS)
            if need_plan and exists(extract_bipartite_fn):
                nq_t, nv_t = (to_tensor(a) for a in engine.get_state())
                nst = cat((nq_t[:, hand_dof_start:], nv_t[:, hand_dof_start:], nq_t[:, :n_env_dofs]), dim = -1)
                ec, vc, pc = extract_bipartite_fn(step_idx, nst)
                emb_c_list.append(ec)
                env_c_list.append(vc)
                pair_c_list.append(pc)
            prev_act = noisy_act

    obs_wt = stack(obs_list, dim = 1)
    obs_all = rearrange(obs_wt, 'w t d -> (w t) d')
    targets_all = rearrange(stack(act_list, dim = 1), 'w t a -> (w t) a')
    vis_all = rearrange(stack(vis_list, dim = 1), 'w t v c y x -> (w t) v c y x') if vis_list else None
    env_all = rearrange(stack(env_list, dim = 1), 'w t j d -> (w t) j d') if env_list else None

    if need_plan and emb_c_list and planner_epochs > 0:
        dones = zeros((num_worlds, sched.total_steps))
        dones[:, -1] = 1.
        bip_tgts = build_bipartite_contact_targets(
            policy.contact_planner,
            stack(emb_c_list, dim = 1), stack(env_c_list, dim = 1), stack(pair_c_list, dim = 1),
            dones, init_emb = init_emb, init_env = init_env
        )
        p_params = list(policy.planner_parameters())
        p_opt = torch.optim.AdamW(p_params, lr = 1.5e-3, weight_decay = 1e-4)
        policy.train()
        for _ in range(planner_epochs):
            for idx in iter_minibatches(size(obs_all, '[n] d'), max(batch_size, 1024)):
                mb_obs = obs_all[idx].to(dev)
                mb_env = env_all[idx].to(dev)
                mb_vf = policy.encode_vision(vis_all[idx].to(dev)).detach() if exists(vis_all) else None
                _, out = policy.compute_plan(mb_obs, mb_env, vis_feat = mb_vf, detach_vis = True)
                mb_t = {k: v[idx].to(dev) for k, v in bip_tgts.items()}
                p_loss, _ = policy.contact_planner.compute_loss(out, mb_t)
                step_optimizer(p_opt, p_loss, p_params, max_norm = 1.0)

    actor_params = list(policy.actor_parameters())
    optimizer = torch.optim.Adam(actor_params, lr = lr)
    policy.train()
    final_loss = 0.

    for _ in range(epochs):
        losses = []
        for idx in iter_minibatches(size(obs_all, '[n] d'), batch_size):
            mb_obs = obs_all[idx].to(dev)
            mb_tgt = targets_all[idx].to(dev)
            mb_vis = vis_all[idx].to(dev) if exists(vis_all) else None
            mb_env = env_all[idx].to(dev) if exists(env_all) else None
            loss = F.mse_loss(policy.actor_mean(mb_obs, vis = mb_vis, env_tokens = mb_env), mb_tgt)
            step_optimizer(optimizer, loss, actor_params)
            losses.append(loss.item())
        final_loss = sum(losses) / max(1, len(losses))

    return dict(bc_mse = final_loss, bc_samples = size(obs_all, '[n] d'))

def train_bc(
    policy,
    sched,
    recon_key_pos,
    epochs = 60,
    planner_epochs = 8,
    lr = 3e-3,
    num_worlds = 16,
    batch_size = 512,
    init_q_noise = 0.006,
    act_noise = 0.004,
    seed = 0
):
    model = build_shadow_model(key_positions_override = recon_key_pos)
    extract_fn = None
    if policy.use_contact_plan:
        kin = ShadowKinematics(model)
        nom_strike = repeat(sched.recon_strike_pos, 'k c -> w k c', w = num_worlds)
        extract_fn = lambda s_idx, st: sched.extract_bipartite_contacts(s_idx, st, nom_strike, kin)
    return train_bimanual_bc(
        policy, sched, model,
        extract_bipartite_fn = extract_fn,
        epochs = epochs, planner_epochs = planner_epochs, lr = lr,
        num_worlds = num_worlds, batch_size = batch_size,
        init_q_noise = init_q_noise, act_noise = act_noise, seed = seed
    )

def evaluate_in_sim(
    policy,
    sched,
    recon_key_pos,
    params,
    gt_events = None,
    render_cameras = (),
    render_width = 384,
    render_height = 288,
    render_stride = 2,
    render_max_steps = 720
):
    model = build_shadow_model(params = params, key_positions_override = recon_key_pos)
    trace = rollout_shadow(model, params, policy.make_deploy_fn(sched), sched.event_init_a[0], sched.total_steps)
    renders = {
        cam: render_shadow_frames(
            model, trace.qpos, camera = cam,
            width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
        )
        for cam in render_cameras
    }
    score = evaluate_performance(trace.key_angles, default(gt_events, sched.events))
    return SimEvalResult(trace.qpos, trace.key_angles, score, renders)

# supermimic-pytorch WorldModelEnsemble + PCGrad(WM-BPTT) -> pure-PPO polish

@dataclass
class CoTrainStats:
    wm_loss: float = 0.
    bptt_loss: float = 0.
    bptt_cos: float = 0.
    bptt_proj_frac: float = 0.
    mean_uncertainty: float = 0.
    bptt_active: bool = False

class SuperMimicCoTrainer:
    """Instrument-agnostic supermimic-pytorch WorldModelEnsemble + PCGrad(WM-BPTT) -> pure-PPO polish."""
    wm_horizon = 8
    wm_updates = 10
    wm_warmup_updates = 16
    wm_batch_size = 128
    wm_loss_gate = 0.28
    wm_weight_decay = 1e-2
    wm_max_grad_norm = 1.
    contact_loss_weight = 0.18
    rollout_loss_decay = 0.90
    state_noise_scale = 0.010
    bptt_horizon = 6
    bptt_updates = 3
    bptt_batch_size = 128
    bptt_lr = 1.2e-4
    bptt_kl_weight = 0.60
    bptt_clip_mult = 6.
    bptt_smooth_weight = 0.02
    bptt_grad_norm_clip = 0.5
    bptt_grad_val_clip = 0.08
    bptt_min_lr_frac = 0.25
    bptt_weight_decay = 1e-5
    bptt_betas = (0.9, 0.95)
    ref_ppo_lr = 4.5e-4
    min_lr_scale = 0.35
    warmup_iters = 6
    stop_frac = 0.65
    bptt_min_cos = None
    conflict_cos_thresh = -0.02
    conflict_patience = 10

    def __init__(
        self,
        dim_state = DIM_STATE,
        dim_action = N_ACT,
        dim_sim_context = DIM_SIM_CONTEXT,
        num_contacts = N_KEYS,
        contact_thresh = KEY_PRESS_THRESH,
        num_members = 3,
        wm_hiddens = (256, 256),
        wm_lr = 2e-3,
        max_buffer_rollouts = 10,
        device = 'cpu',
        **overrides
    ):
        apply_overrides(self, overrides)
        self.device = torch.device(device)
        self.dim_state = int(dim_state)
        self.dim_action = int(dim_action)
        self.dim_sim_context = int(dim_sim_context)
        self.num_contacts = int(num_contacts)
        thresh_t = to_tensor(contact_thresh)
        self.contact_thresh = (
            full((self.num_contacts,), thresh_t.item()) if thresh_t.ndim == 0 else thresh_t.reshape(-1)
        )

        def make_world_model():
            return WorldModel(
                dim_state = self.dim_state,
                dim_action = self.dim_action,
                dim_sim_context = self.dim_sim_context,
                dim_hiddens = wm_hiddens,
                normed_mlp = True,
                pred_residual_state = True,
                pred_terminal = False,
                pred_reward = False,
                num_contacts = self.num_contacts,
                contact_loss_weight = self.contact_loss_weight,
                rollout_loss_decay = self.rollout_loss_decay,
                state_noise_scale = self.state_noise_scale,
                state_normalizer = True
            )

        self.world_model = WorldModelEnsemble(
            make_world_model,
            num_members = num_members,
            rollout_mode = 'mean',
            bootstrap_resample = True
        ).to(self.device)
        self.wm_trainer = WorldModelTrainer(
            self.world_model,
            lr = wm_lr,
            weight_decay = self.wm_weight_decay,
            max_grad_norm = self.wm_max_grad_norm
        )
        self._buffer = deque(maxlen = max_buffer_rollouts)
        self._bptt_opt = None
        self._ref_actor = None
        self._conflict_streak = 0
        self._early_stopped = False

    @classmethod
    def for_schedule(cls, sched, **kwargs):
        """Construct an instrument-agnostic SuperMimicCoTrainer directly from any schedule's supermimic_spec."""
        return cls(**sched.supermimic_spec, **kwargs)

    def clear_buffer(self):
        self._buffer.clear()
        self._bptt_opt = None
        self._conflict_streak = 0
        self._early_stopped = False

    def add_rollout(self, rollout = None, **kwargs):
        if not exists(rollout):
            targets = kwargs.get('world_targets', kwargs.get('world_strike'))
            if isinstance(targets, (tuple, list)):
                targets = tuple(to_tensor(t) for t in targets)
            else:
                targets = (to_tensor(targets),)
            rollout = WorldModelRollout(
                states = to_tensor(kwargs['states']),
                next_states = to_tensor(kwargs['next_states']),
                a_del = to_tensor(kwargs['a_del']),
                prev_act = to_tensor(kwargs['prev_act']),
                t_steps = to_tensor(kwargs['t_steps'], dtype = torch.long),
                sim_ctx = to_tensor(kwargs['sim_ctx']),
                world_targets = targets,
                latency = to_tensor(kwargs['latency'], dtype = torch.long)
            )
        self._buffer.append(tree_map_detach(rollout, clone = True))

    def _sample_rollout_chunks(self, rollout, count, horizon, gen):
        batch_size, rollout_horizon = rollout.states.shape[:2]
        eff_horizon = min(rollout_horizon, horizon)
        world_idx = torch.randint(0, batch_size, (count,), generator = gen)
        t_start = torch.randint(0, max(1, rollout_horizon - eff_horizon + 1), (count,), generator = gen)
        t_seq = einx.add('c, h -> c h', t_start, arange(eff_horizon))

        init_state = batched_index_select(rollout.states[world_idx], t_start, dim = 1)
        next_states = batched_index_select(rollout.next_states[world_idx], t_seq, dim = 1)
        actions_seq = batched_index_select(rollout.a_del[world_idx], t_seq, dim = 1)
        contacts = (next_states[..., -self.num_contacts:] >= self.contact_thresh).float()
        return init_state, actions_seq, next_states, rollout.sim_ctx[world_idx], contacts

    def _sample_wm_chunk(self, gen, batch_size, horizon):
        num_rollouts = len(self._buffer)
        if num_rollouts == 1:
            parts = [self._sample_rollout_chunks(self._buffer[-1], batch_size, horizon, gen)]
        else:
            recent = batch_size // 2
            picks = torch.randint(0, num_rollouts, (batch_size - recent,), generator = gen)
            counts = torch.bincount(picks, minlength = num_rollouts)
            counts[-1] += recent
            parts = [
                self._sample_rollout_chunks(self._buffer[idx], count, horizon, gen)
                for idx, count in enumerate(counts.tolist()) if count > 0
            ]
        return tree_map_tensor_to_device(tuple(cat(cols, dim = 0) for cols in zip(*parts)), self.device)

    def fit_world_model(self, gen, num_updates = None):
        last_loss = 0.
        for _ in range(default(num_updates, self.wm_updates)):
            init_state, act_seq, next_seq, sim_ctx, contacts = self._sample_wm_chunk(gen, self.wm_batch_size, self.wm_horizon)
            last_loss = cast_item(self.wm_trainer(init_state, act_seq, next_seq, sim_context = sim_ctx, next_contacts = contacts))
        return last_loss

    def _imagine_loss(self, latest, policy, sched, kin, edit_tensors, prior_weight, kl_weight, gamma, gen):
        num_worlds, rollout_horizon = latest.states.shape[:2]
        max_start = max(1, rollout_horizon - self.bptt_horizon)
        batch_size = min(self.bptt_batch_size, num_worlds * max_start)
        world_idx = torch.randint(0, num_worlds, (batch_size,), generator = gen)
        t_offset = torch.randint(0, max_start, (batch_size,), generator = gen)

        raw_targets = latest.world_targets if isinstance(latest.world_targets, tuple) else (latest.world_targets,)
        state, prev_act, sim_ctx, world_targets, step_cur, latency = tree_map_tensor_to_device((
            batched_index_select(latest.states[world_idx], t_offset, dim = 1),
            batched_index_select(latest.prev_act[world_idx], t_offset, dim = 1),
            latest.sim_ctx[world_idx],
            tuple(tgt[world_idx] for tgt in raw_targets),
            batched_index_select(latest.t_steps[world_idx], t_offset, dim = 1),
            latest.latency[world_idx]
        ), self.device)

        delay_buf = ActionDelayBuffer(prev_act, latency)
        init_obs = sched.build_obs(step_cur, state, prev_act)
        discount = 1.
        returns = 0.
        action_seq = []
        uncertainties = []

        for _ in range(self.bptt_horizon):
            act_norm = policy.actor_mean(sched.build_obs(step_cur, state, prev_act))
            act_cmd = sched.decode_action(step_cur, act_norm)
            action_seq.append(act_cmd)

            pred = self.world_model(state, delay_buf.push(act_cmd), sim_context = sim_ctx, update_normalizer = False)
            if exists(pred.epistemic_uncertainty):
                uncertainties.append(pred.epistemic_uncertainty.detach().mean().item())

            rew, _, _, _ = sched.compute_reward(
                step_cur, pred.state, *world_targets, kin, act_cmd, prev_act, act_norm,
                edit_tensors, prior_weight = prior_weight, differentiable = True
            )
            returns = returns + discount * rew
            discount *= gamma
            state = pred.state
            prev_act = act_cmd
            step_cur = (step_cur + 1).clamp(max = sched.total_steps - 1)

        term_obs = sched.build_obs(step_cur, state, prev_act)
        term_cobs = (
            sched.build_critic_obs(step_cur, state, prev_act, None, *world_targets, kin, obs = term_obs, sim_ctx = sim_ctx)
            if (policy.is_asymmetric and not policy.critic_uses_vision) else term_obs
        )
        returns = returns + discount * policy.value(term_cobs)
        # scale-invariant return normalization via PopArt std
        popart = getattr(policy, 'popart', None)
        ret_scale = popart.std.detach().clamp(min = 1.).to(returns) if exists(popart) else 1.
        scaled_returns = returns / ret_scale
        actions_probe = stack(action_seq, dim = 1)
        with torch.no_grad():
            ref_mean = torch.tanh(self._ref_actor(init_obs))

        total_loss = (
            median_clip_rollout_losses(-scaled_returns, actions_probe, clip_mult = self.bptt_clip_mult).mean()
            + self.bptt_smooth_weight * action_smoothness_penalty(actions_probe).mean()
            + kl_weight * (policy.actor_mean(init_obs) - ref_mean).square().mean()
        )
        return total_loss, (sum(uncertainties) / len(uncertainties)) if uncertainties else 0.

    def step_cotrain(
        self,
        policy,
        sched,
        kin,
        edit_tensors,
        ref_step,
        gen,
        it,
        total_iters,
        ppo_lr = None,
        prior_weight = 0.,
        gamma = 0.985
    ):
        stop_iter = int(round(total_iters * self.stop_frac))
        if it >= stop_iter or self._early_stopped:
            return CoTrainStats()

        num_wm_updates = self.wm_warmup_updates if it < self.warmup_iters else self.wm_updates
        wm_loss = self.fit_world_model(gen, num_updates = num_wm_updates)
        if it < self.warmup_iters or wm_loss > self.wm_loss_gate or self.bptt_updates <= 0:
            return CoTrainStats(wm_loss = wm_loss)

        lr_scale = min(1., default(ppo_lr, self.ref_ppo_lr) / self.ref_ppo_lr)
        base_lr = self.bptt_lr * lr_scale
        kl_weight = self.bptt_kl_weight / max(self.min_lr_scale, lr_scale)
        actor_params = list(policy.actor_net.parameters())

        if not exists(self._bptt_opt):
            self._bptt_opt = torch.optim.AdamW(
                actor_params, lr = base_lr, weight_decay = self.bptt_weight_decay, betas = self.bptt_betas
            )
        else:
            frac = (it - self.warmup_iters) / max(1, stop_iter - self.warmup_iters)
            lr_now = cosine_anneal(base_lr, self.bptt_min_lr_frac * base_lr, frac)
            for group in self._bptt_opt.param_groups:
                group['lr'] = lr_now

        if not exists(self._ref_actor):
            self._ref_actor = copy.deepcopy(policy.actor_net).to(self.device).eval()
        else:
            self._ref_actor.load_state_dict(policy.actor_net.state_dict())

        bptt_losses = []
        cos_aligns = []
        uncertainties = []
        projected_count = 0
        applied_count = 0
        has_ref = sum(d.square().sum().item() for d in ref_step) > 1e-12

        popart = getattr(policy, 'popart', None)
        popart_ctx = frozen(popart) if exists(popart) else nullcontext()
        with frozen(self.world_model, eval = True), frozen(policy.critic_net), popart_ctx:
            policy.actor_net.train()
            for _ in range(self.bptt_updates):
                total_loss, mean_unc = self._imagine_loss(
                    self._buffer[-1], policy, sched, kin, edit_tensors, prior_weight, kl_weight, gamma, gen
                )
                self._bptt_opt.zero_grad(set_to_none = True)
                total_loss.backward()
                cos_align, projected = project_conflicting_grads(actor_params, ref_step)
                if not exists(self.bptt_min_cos) or not has_ref or cos_align > self.bptt_min_cos:
                    clip_grad_norm_(actor_params, self.bptt_grad_norm_clip)
                    clip_grad_value_(actor_params, self.bptt_grad_val_clip)
                    self._bptt_opt.step()
                    applied_count += 1

                bptt_losses.append(total_loss.item())
                cos_aligns.append(cos_align)
                projected_count += int(projected)
                uncertainties.append(mean_unc)

        n = max(1, len(cos_aligns))
        mean_cos = sum(cos_aligns) / n
        if has_ref:
            if applied_count == 0 or (projected_count == n and mean_cos < self.conflict_cos_thresh):
                self._conflict_streak += 1
                if self._conflict_streak >= self.conflict_patience:
                    self._early_stopped = True
            else:
                self._conflict_streak = 0

        return CoTrainStats(
            wm_loss = wm_loss,
            bptt_loss = sum(bptt_losses) / n,
            bptt_cos = mean_cos,
            bptt_proj_frac = projected_count / n,
            mean_uncertainty = sum(uncertainties) / n,
            bptt_active = applied_count > 0
        )

# parallel Metal GPU PPO trainer (with split actor/critic clipping & bipartite contact anticipation)

def ppo_step_update(
    policy,
    actor_opt,
    critic_opt,
    batch,
    *,
    gamma = 0.985,
    gae_lam = 0.95,
    ppo_epochs = 3,
    minibatch = 2048,
    eps_clip = 0.2,
    value_loss_coef = 0.5,
    ent_coef = 0.00015,
    max_grad_norm = 0.6,
    contact_head: BipartiteContactHead | None = None,
    contact_head_opt = None,
    contact_aux_weight = 0.20,
    contact_warmup = False,
    planner_opt = None
):
    dev = policy.device
    values = cat((batch.val, rearrange(batch.v_final, 'b -> b 1')), dim = 1)
    # chunk boundaries are time-limit truncations: bootstrap v_final while cutting GAE trace
    gae = calc_gae(
        batch.rew, values,
        truncated = batch.done.bool(), gamma = gamma, lam = gae_lam, return_advantages = True
    )

    obs_flat = rearrange(batch.obs, 'b h d -> (b h) d')
    c_obs_flat = rearrange(batch.critic_obs, 'b h d -> (b h) d') if exists(batch.critic_obs) else obs_flat
    vis_flat = rearrange(batch.vis_obs, 'b h v c y x -> (b h) v c y x') if exists(batch.vis_obs) else None
    env_flat = rearrange(batch.env_tokens, 'b h j d -> (b h) j d') if exists(batch.env_tokens) else None
    plan_flat = rearrange(batch.plan_vec, 'b h d -> (b h) d') if exists(batch.plan_vec) else None
    act_flat = rearrange(batch.act, 'b h a -> (b h) a')
    logp_flat = rearrange(batch.logp, 'b h -> (b h)')
    val_flat = rearrange(batch.val, 'b h -> (b h)')
    ret_flat = rearrange(gae.returns, 'b h -> (b h)')
    adv_flat = rearrange(gae.advantages, 'b h -> (b h)')
    popart = getattr(policy, 'popart', None)
    if exists(popart):
        popart.update_stats(ret_flat.to(dev))

    actor_params = list(policy.rl_actor_parameters())
    critic_params = list(policy.rl_critic_parameters())

    has_bipartite = exists(batch.emb_contacts) and exists(batch.env_contacts) and exists(batch.pair_contacts)
    use_joint = exists(contact_head) and has_bipartite
    use_planner = policy.use_contact_plan and exists(planner_opt) and has_bipartite

    joint_tgts = None
    planner_tgts = None
    if use_joint:
        joint_tgts = build_bipartite_contact_targets(
            contact_head, batch.emb_contacts, batch.env_contacts, batch.pair_contacts, batch.done,
            init_emb = batch.init_emb, init_env = batch.init_env
        )
    if use_planner:
        same_cfg = (
            use_joint
            and contact_head.num_bins == policy.contact_planner.num_bins
            and contact_head.bin_width == policy.contact_planner.bin_width
            and contact_head.onset_only == policy.contact_planner.onset_only
        )
        planner_tgts = joint_tgts if same_cfg else build_bipartite_contact_targets(
            policy.contact_planner, batch.emb_contacts, batch.env_contacts, batch.pair_contacts, batch.done,
            init_emb = batch.init_emb, init_env = batch.init_env
        )

    policy.train()
    if use_joint:
        contact_head.train()
    stats_list = []

    for _ in range(ppo_epochs):
        for idx in iter_minibatches(size(obs_flat, '[n] d'), minibatch):
            mb_obs = obs_flat[idx].to(dev)
            mb_cobs = c_obs_flat[idx].to(dev)
            mb_vis = vis_flat[idx].to(dev) if exists(vis_flat) else None
            mb_env = env_flat[idx].to(dev) if exists(env_flat) else None
            mb_plan = plan_flat[idx].to(dev) if exists(plan_flat) else None
            mb_act = act_flat[idx].to(dev)
            mb_lp = logp_flat[idx].to(dev)
            mb_val = val_flat[idx].to(dev)
            mb_ret = ret_flat[idx].to(dev)
            mb_adv = adv_flat[idx].to(dev)

            if use_joint:
                logp_new, val_new, entropy, actor_h, _ = policy.evaluate(
                    mb_obs, mb_act, critic_obs = mb_cobs, vis = mb_vis,
                    env_tokens = mb_env, plan_vec = mb_plan, return_latents = True
                )
            else:
                logp_new, val_new, entropy = policy.evaluate(
                    mb_obs, mb_act, critic_obs = mb_cobs, vis = mb_vis,
                    env_tokens = mb_env, plan_vec = mb_plan
                )

            actor_loss = ppo_actor_loss(
                logp_new, mb_lp, mb_adv, eps_clip = eps_clip, normalize_advantages = True
            ).mean()
            actor_total = actor_loss - ent_coef * entropy.mean()
            if exists(popart):
                critic_total = value_loss_coef * popart.mse_loss(val_new, mb_ret)
            else:
                critic_total = value_loss_coef * clipped_value_loss_fn(val_new, mb_val, mb_ret, clip = eps_clip)

            if use_joint:
                mb_t = {k: v[idx].to(dev) for k, v in joint_tgts.items()}
                ah_in = actor_h.detach() if contact_warmup else actor_h
                j_out = contact_head(ah_in, mb_env, action = mb_act)
                j_loss, st = contact_head.compute_loss(j_out, mb_t)
                actor_total = actor_total + contact_aux_weight * j_loss
                stats_list.append(st)

            actor_opt.zero_grad(set_to_none = True)
            critic_opt.zero_grad(set_to_none = True)
            if use_joint and exists(contact_head_opt):
                contact_head_opt.zero_grad(set_to_none = True)

            (actor_total + critic_total).backward()
            clip_grad_norm_(actor_params, max_grad_norm)
            clip_grad_norm_(critic_params, max_grad_norm)
            if use_joint and exists(contact_head_opt):
                clip_grad_norm_(contact_head.parameters(), 1.0)
                contact_head_opt.step()
            actor_opt.step()
            critic_opt.step()

    if use_planner:
        p_params = list(policy.planner_parameters())
        p_stats = []
        for idx in iter_minibatches(size(obs_flat, '[n] d'), minibatch):
            mb_obs = obs_flat[idx].to(dev)
            mb_env = env_flat[idx].to(dev)
            mb_vf = policy.encode_vision(vis_flat[idx].to(dev)).detach() if exists(vis_flat) else None
            _, p_out = policy.compute_plan(mb_obs, mb_env, vis_feat = mb_vf, detach_vis = True)
            mb_t = {k: v[idx].to(dev) for k, v in planner_tgts.items()}
            p_loss, st = policy.contact_planner.compute_loss(p_out, mb_t)
            step_optimizer(planner_opt, p_loss, p_params, max_norm = 1.0)
            p_stats.append(st)
        if not stats_list:
            stats_list = p_stats

    return mean_bipartite_stats(stats_list)

class BasePPOTrainer:
    """Shared Metal GPU PPO + SuperMimic WM-BPTT trainer base for all bimanual Shadow Hand instruments."""
    nworld = 256
    horizon = 56
    lr = 4.5e-4
    critic_lr_mult = 1.5
    min_lr_frac = 0.30
    adam_eps = 1e-5
    final_log_std = None
    ppo_epochs = 3
    minibatch = 2048
    gamma = 0.985
    gae_lam = 0.95
    eps_clip = 0.2
    value_loss_coef = 0.5
    max_grad_norm = 0.6
    prior_weight = 0.04
    ent_coef = 0.00015
    prior_init_noise = 0.004
    scratch_init_noise = 0.015
    vel_noise_mult = 5.
    min_event_weight = 0.25
    select_best_in_sim = False
    select_best_by_rew = False
    eval_every = 8
    log_every = 15
    verbose = True
    log_prefix = 'ShadowRL'
    hit_metric_key = 'hit_rate'
    err_metric_key = 'extra_rate'
    hit_log_label = 'press'
    err_log_label = 'extra'
    err_log_fmt = '4.2f'
    # bipartite embodiment x environment contact anticipation (He et al., 2026 + survival-rl)
    use_contact_aux = False
    contact_aux_weight = 0.20
    contact_num_bins = 4
    contact_bin_width = 5
    contact_onset_only = True
    contact_env_competitive = True
    contact_aux_lr = 1e-3
    contact_warmup_iters = 2

    def _setup_rl(
        self,
        *,
        policy,
        sched,
        sim_center,
        dr,
        model,
        kin,
        scratch_pose_2h,
        contact_spec,
        critic_obs_dim,
        vision_fovy,
        edits = None,
        default_target_ang = None,
        init_log_std = None,
        supermimic_cotrainer = None,
        contact_head = None,
        seed = 0
    ):
        torch.manual_seed(seed)
        self.policy = policy
        self.sched = sched
        self.sim_center = sim_center
        self.dr = dr
        self.cotrainer = supermimic_cotrainer
        if exists(supermimic_cotrainer):
            assert not policy.use_vision and not policy.use_contact_plan, (
                'SuperMimicCoTrainer currently supports proprioceptive policies without vision or contact_plan'
            )
        self.gen = make_generator(seed)
        self.scratch_pose_2h = scratch_pose_2h

        if exists(contact_head):
            self.contact_head = contact_head
        elif self.use_contact_aux:
            with torch.random.fork_rng(devices = []):
                torch.manual_seed(int(seed) + 7919)
                self.contact_head = BipartiteContactHead(
                    ctx_dim = policy.dim_hidden,
                    spec = contact_spec,
                    num_bins = self.contact_num_bins,
                    bin_width = self.contact_bin_width,
                    onset_only = self.contact_onset_only,
                    env_competitive = self.contact_env_competitive,
                    dim_action = policy.act_dim
                ).to(policy.device)
        else:
            self.contact_head = None

        if exists(init_log_std):
            with torch.no_grad():
                policy.log_std.fill_(init_log_std)

        self.model = model
        self.kin = kin
        self.engine = BatchedEngine(self.model, nworld = self.nworld)
        self.asymmetric_critic = policy.critic_obs_dim == critic_obs_dim
        assert policy.critic_obs_dim in (policy.obs_dim, critic_obs_dim), (
            f'unsupported critic_obs_dim={policy.critic_obs_dim} (expected {policy.obs_dim} or {critic_obs_dim})'
        )
        self.vis_rig = None
        if policy.use_vision:
            vc = policy.vision_config
            self.vis_rig = ShadowVisionRig(
                self.model, self.engine,
                cameras = vc['cameras'], image_size = vc['image_size'],
                fovy = default(vc['fovy'], vision_fovy)
            )

        edit_kw = dict(default_target_ang = default_target_ang) if exists(default_target_ang) else dict()
        edit_cfg = default(edits, SimEditConfig(sched.n_events, **edit_kw))
        self.edit_tensors = edit_cfg.as_tensors('cpu')
        self.actor_opt = torch.optim.Adam(list(policy.rl_actor_parameters()), lr = self.lr, eps = self.adam_eps)
        self.critic_opt = torch.optim.Adam(list(policy.rl_critic_parameters()), lr = self.lr * self.critic_lr_mult, eps = self.adam_eps)
        self.contact_head_opt = (
            torch.optim.AdamW(self.contact_head.parameters(), lr = self.contact_aux_lr, weight_decay = 1e-4)
            if exists(self.contact_head) else None
        )
        self.planner_opt = (
            torch.optim.AdamW(list(policy.planner_parameters()), lr = self.contact_aux_lr, weight_decay = 1e-4)
            if policy.use_contact_plan else None
        )
        self._contact_steps = 0
        self.base_event_weights = edit_cfg.event_sample_weight.double().clamp(min = self.min_event_weight)
        self.event_probs = self.base_event_weights / self.base_event_weights.sum()

    def _sample_world_params(self):
        raise NotImplementedError

    def _eval_in_sim(self):
        raise NotImplementedError

    def collect_rollout(self, world_params):
        raise NotImplementedError

    def ppo_update(self, batch):
        warmup = self._contact_steps < self.contact_warmup_iters
        stats = ppo_step_update(
            self.policy, self.actor_opt, self.critic_opt, batch,
            gamma = self.gamma, gae_lam = self.gae_lam,
            ppo_epochs = self.ppo_epochs, minibatch = self.minibatch,
            eps_clip = self.eps_clip, value_loss_coef = self.value_loss_coef,
            ent_coef = self.ent_coef, max_grad_norm = self.max_grad_norm,
            contact_head = self.contact_head, contact_head_opt = self.contact_head_opt,
            contact_aux_weight = self.contact_aux_weight, contact_warmup = warmup,
            planner_opt = self.planner_opt
        )
        if exists(self.contact_head):
            self._contact_steps += 1
        return stats

    def train(self, iters = 65):
        use_supermimic = exists(self.cotrainer)
        steps_per_iter = self.nworld * self.horizon
        history = []
        t_start = time.perf_counter()

        best_key = None
        best_state = None
        if self.select_best_in_sim:
            init_eval = self._eval_in_sim()
            best_key = (init_eval.score_eval.wrong_notes, float('inf'))
            best_state = copy.deepcopy(self.policy.state_dict())

        init_std_cap = self.policy.log_std.detach().mean().item()
        for it in range(iters):
            frac = it / max(1, iters - 1)
            lr_now = cosine_anneal(self.lr, self.min_lr_frac * self.lr, frac)
            for group in self.actor_opt.param_groups:
                group['lr'] = lr_now
            for group in self.critic_opt.param_groups:
                group['lr'] = lr_now * self.critic_lr_mult
            if exists(self.final_log_std):
                std_cap = cosine_anneal(init_std_cap, self.final_log_std, frac)
                with torch.no_grad():
                    self.policy.log_std.clamp_(max = std_cap)

            world_params = self._sample_world_params()
            batch, wm_rollout, hit_rate, err_rate = self.collect_rollout(world_params)

            actor_before = None
            if use_supermimic:
                actor_before = [detach_tensor(p, clone = True) for p in self.policy.actor_net.parameters()]
            c_stats = self.ppo_update(batch)

            sm_stats = None
            if use_supermimic:
                ref_step = [p.detach() - prev for p, prev in zip(self.policy.actor_net.parameters(), actor_before)]
                self.cotrainer.add_rollout(wm_rollout)
                sm_stats = self.cotrainer.step_cotrain(
                    self.policy, self.sched, self.kin, self.edit_tensors, ref_step, self.gen,
                    it = it, total_iters = iters, ppo_lr = self.lr, prior_weight = self.prior_weight, gamma = self.gamma
                )

            elapsed = time.perf_counter() - t_start
            mean_rew = batch.rew.mean().item()
            row = {
                'iter': it + 1,
                'elapsed_s': elapsed,
                'steps': (it + 1) * steps_per_iter,
                'mean_rew': mean_rew,
                self.hit_metric_key: hit_rate,
                self.err_metric_key: err_rate,
                'std': self.policy.log_std.exp().mean().item()
            }
            if exists(c_stats):
                row |= dict(
                    contact_loss = round(c_stats.loss, 5),
                    contact_emb_acc = round(c_stats.emb_acc, 4),
                    contact_env_acc = round(c_stats.env_acc, 4),
                    contact_where_acc = round(c_stats.where_acc, 4)
                )
            if exists(sm_stats):
                row |= dict(
                    wm_loss = sm_stats.wm_loss,
                    bptt_active = sm_stats.bptt_active,
                    bptt_cos = sm_stats.bptt_cos,
                    bptt_proj_frac = sm_stats.bptt_proj_frac,
                    wm_unc = sm_stats.mean_uncertainty
                )
            history.append(row)

            if self.verbose and (divisible_by(it + 1, self.log_every) or it == 0 or it == iters - 1):
                c_tag = (
                    f' | c_l={c_stats.loss:.3f} emb={c_stats.emb_acc * 100:.0f}% whr={c_stats.where_acc * 100:.0f}%'
                    if exists(c_stats) else ''
                )
                sm_tag = ''
                if exists(sm_stats):
                    proj_pct = sm_stats.bptt_proj_frac * 100.
                    mode = f'BPTT(cos={sm_stats.bptt_cos:+.2f},proj={proj_pct:.0f}%)' if sm_stats.bptt_active else 'PPO-polish'
                    sm_tag = f' | wm={sm_stats.wm_loss:.4f} {mode}'
                err_str = format(err_rate * 100., self.err_log_fmt)
                print(
                    f"  [{self.log_prefix}] iter {it + 1:3d}/{iters} ({elapsed:5.1f}s) | "
                    f"rew={mean_rew:+6.2f} | {self.hit_log_label}={hit_rate * 100:5.1f}% | "
                    f"{self.err_log_label}={err_str}% | std={row['std']:.3f}{c_tag}{sm_tag}",
                    flush = True
                )

            if self.select_best_in_sim and (divisible_by(it + 1, self.eval_every) or it == iters - 1):
                sim_eval = self._eval_in_sim()
                cand_key = (sim_eval.score_eval.wrong_notes, -mean_rew)
                if not exists(best_key) or cand_key < best_key:
                    best_key = cand_key
                    best_state = copy.deepcopy(self.policy.state_dict())
                self.event_probs = update_hard_event_probs(self.base_event_weights, self.sched.events, sim_eval.score_eval)
            elif self.select_best_by_rew and it >= min(10, iters // 3):
                cand_key = (-mean_rew,)
                if not exists(best_key) or cand_key < best_key:
                    best_key = cand_key
                    best_state = copy.deepcopy(self.policy.state_dict())

        if (self.select_best_in_sim or self.select_best_by_rew) and exists(best_state):
            self.policy.load_state_dict(best_state)

        return dict(history = history, total_sim_steps = iters * steps_per_iter, elapsed_s = time.perf_counter() - t_start)

class PPOTrainer(BasePPOTrainer):
    prior_init_noise = 0.005
    scratch_pose_1h = (0., 0., 0.014, 0., 0.10, 0., 0., 0., 0., 0.08, -0.22, -0.22, -0.22, -0.22)
    eval_every = 7
    log_prefix = 'ShadowRL'

    def __init__(
        self,
        policy,
        sched,
        recon_key_pos,
        sim_center,
        dr,
        edits = None,
        init_log_std = None,
        supermimic_cotrainer = None,
        contact_head = None,
        seed = 0,
        **overrides
    ):
        apply_overrides(self, overrides)
        self.recon_key_pos = recon_key_pos
        model = build_shadow_model(key_positions_override = recon_key_pos)
        self._setup_rl(
            policy = policy, sched = sched, sim_center = sim_center, dr = dr,
            model = model, kin = ShadowKinematics(model),
            scratch_pose_2h = repeat(tensor(self.scratch_pose_1h), 'a -> (h a)', h = N_HANDS),
            contact_spec = PIANO_CONTACT_SPEC, critic_obs_dim = PIANO_CRITIC_OBS_DIM,
            vision_fovy = PIANO_VISION_FOVY, edits = edits,
            init_log_std = init_log_std, supermimic_cotrainer = supermimic_cotrainer,
            contact_head = contact_head, seed = seed
        )

    def _sample_world_params(self):
        world_params = sample_world_params(self.sim_center, self.dr, self.nworld, gen = self.gen)
        apply_world_params_to_engine(self.engine, self.model, world_params, n_keys = N_KEYS)
        return world_params

    def _eval_in_sim(self):
        return evaluate_in_sim(self.policy, self.sched, self.recon_key_pos, self.sim_center)

    def collect_rollout(self, world_params):
        w = self.nworld
        horizon = self.horizon
        total_steps = self.sched.total_steps
        dev = self.policy.device
        world_strike = _transform_strike_pos(self.sched.recon_strike_pos, world_params)
        finger_bias = world_params['finger_bias']
        latency = world_params['latency']
        sim_ctx = pack_sim_context(world_params) if (exists(self.cotrainer) or self.asymmetric_critic) else None

        chosen = torch.multinomial(self.event_probs, w, replacement = True, generator = self.gen)
        step_cur = self.sched.event_start_steps[chosen].clamp(max = max(0, total_steps - horizon - 1))

        if self.sched.use_human_prior:
            base_init = self.sched.event_init_a[chosen]
            init_noise = self.prior_init_noise
        else:
            base_init = repeat(self.scratch_pose_2h, 'a -> w a', w = w)
            init_noise = self.scratch_init_noise

        a0 = (base_init + torch.randn((w, N_ACT), generator = self.gen) * init_noise).clamp(ACT_LOW, ACT_HIGH)

        q0 = zeros((w, self.model.nq))
        q0[:, HAND_DOF_START:] = synergy_2h_to_ctrl_40(a0)
        self.engine.set_state(to_numpy(q0), to_numpy(zeros((w, self.model.nv))))

        delay_buf = ActionDelayBuffer(a0, latency)
        prev_act = a0.clone()
        steps_buf, wm_buf = [], []
        critic_obs_buf, vis_buf, env_buf, plan_buf = [], [], [], []
        emb_c_buf, env_c_buf, pair_c_buf = [], [], []
        hit_steps = active_steps = extra_steps = 0.
        record_wm = exists(self.cotrainer)
        record_bipartite = exists(self.contact_head) or self.policy.use_contact_plan
        record_vis = exists(self.vis_rig)
        init_emb = init_env = None

        with temp_eval(self.policy), torch.no_grad():
            state = _pack_state(*(to_tensor(arr) for arr in self.engine.get_state()))
            if record_bipartite:
                init_emb, init_env, _ = self.sched.extract_bipartite_contacts(step_cur, state, world_strike, self.kin)

            for step_i in range(horizon):
                obs_state = state
                if self.dr.obs_noise_std > 0.:
                    obs_state = state.clone()
                    noise_shape = (w, N_HAND_DOFS)
                    q_std = self.dr.obs_noise_std
                    obs_state[:, :N_HAND_DOFS] += torch.randn(noise_shape, generator = self.gen) * q_std
                    dq_noise = torch.randn(noise_shape, generator = self.gen) * (q_std * self.vel_noise_mult)
                    obs_state[:, N_HAND_DOFS : 2 * N_HAND_DOFS] += dq_noise

                obs = self.sched.build_obs(step_cur, obs_state, prev_act)
                c_obs = (
                    self.sched.build_critic_obs(step_cur, state, prev_act, world_params, world_strike, self.kin, obs = obs, sim_ctx = sim_ctx)
                    if self.asymmetric_critic else None
                )
                vis_obs = self.vis_rig.render_uint8(self.engine) if record_vis else None
                env_tok = self.sched.build_env_tokens(step_cur, obs_state) if record_bipartite else None

                act_norm, logp, val, pv = self.policy.act(
                    obs.to(dev),
                    critic_obs = c_obs.to(dev) if exists(c_obs) else None,
                    vis = vis_obs.to(dev) if exists(vis_obs) else None,
                    env_tokens = env_tok.to(dev) if exists(env_tok) else None,
                    return_plan = True
                )
                act_norm, logp, val = act_norm.cpu(), logp.cpu(), val.cpu()
                act_cmd = self.sched.decode_action(step_cur, act_norm)

                delayed_act = delay_buf.push(act_cmd)
                ctrl = synergy_2h_to_ctrl_40(delayed_act, finger_bias_10 = finger_bias)
                self.engine.step(ctrl = to_engine_ctrl(ctrl), substeps = SUBSTEPS)
                next_state = _pack_state(*(to_tensor(arr) for arr in self.engine.get_state()))

                if record_wm:
                    wm_buf.append((state, next_state, delayed_act, prev_act, step_cur))
                if record_bipartite:
                    ec, vc, pc = self.sched.extract_bipartite_contacts(step_cur, next_state, world_strike, self.kin)
                    emb_c_buf.append(ec); env_c_buf.append(vc); pair_c_buf.append(pc)
                    env_buf.append(env_tok)
                if self.policy.use_contact_plan:
                    plan_buf.append(pv.cpu())
                if self.asymmetric_critic:
                    critic_obs_buf.append(c_obs)
                if record_vis:
                    vis_buf.append(vis_obs)

                rew, hits, actives, extras = self.sched.compute_reward(
                    step_cur, next_state, world_strike, self.kin, act_cmd, prev_act,
                    act_norm, self.edit_tensors, prior_weight = self.prior_weight
                )
                steps_buf.append((obs, act_norm, logp, val, rew, full((w,), float(step_i == horizon - 1))))

                hit_steps += hits
                active_steps += actives
                extra_steps += extras
                state = next_state
                prev_act = act_cmd
                step_cur = (step_cur + 1).clamp(max = total_steps - 1)

            final_obs = self.sched.build_obs(step_cur, state, prev_act)
            final_cobs = (
                self.sched.build_critic_obs(step_cur, state, prev_act, world_params, world_strike, self.kin, obs = final_obs, sim_ctx = sim_ctx)
                if self.asymmetric_critic else final_obs
            )
            need_fvis = record_vis and (self.policy.critic_uses_vision or self.policy.use_contact_plan)
            final_vis = self.vis_rig.render_uint8(self.engine) if need_fvis else None
            final_vf = self.policy.encode_vision(final_vis.to(dev)) if exists(final_vis) else None
            final_pv = None
            if self.policy.use_contact_plan:
                final_env = self.sched.build_env_tokens(step_cur, state).to(dev)
                final_pv, _ = self.policy.compute_plan(final_obs.to(dev), final_env, vis_feat = final_vf)
            v_final = self.policy.value(final_cobs.to(dev), vis_feat = final_vf, plan_vec = final_pv).cpu()

        batch = RolloutBatch(
            *(stack(col, dim = 1) for col in zip(*steps_buf)),
            v_final = v_final,
            critic_obs = stack(critic_obs_buf, dim = 1) if self.asymmetric_critic else None,
            vis_obs = stack(vis_buf, dim = 1) if record_vis else None,
            env_tokens = stack(env_buf, dim = 1) if record_bipartite else None,
            plan_vec = stack(plan_buf, dim = 1) if self.policy.use_contact_plan else None,
            emb_contacts = stack(emb_c_buf, dim = 1) if record_bipartite else None,
            env_contacts = stack(env_c_buf, dim = 1) if record_bipartite else None,
            pair_contacts = stack(pair_c_buf, dim = 1) if record_bipartite else None,
            init_emb = init_emb,
            init_env = init_env
        )
        wm_rollout = None
        if record_wm:
            wm_rollout = WorldModelRollout(
                *(stack(col, dim = 1) for col in zip(*wm_buf)),
                sim_ctx = sim_ctx, world_strike = world_strike, latency = latency
            )
        return batch, wm_rollout, hit_steps / max(1., active_steps), extra_steps / (w * horizon)

def train_ppo(policy, sched, recon_key_pos, sim_center, dr, iters = 65, **kwargs):
    return PPOTrainer(policy, sched, recon_key_pos, sim_center, dr, **kwargs).train(iters = iters)
