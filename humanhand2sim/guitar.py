from __future__ import annotations

import math
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, NamedTuple
from dataclasses import asdict, dataclass, field, replace

# pytorch

import torch
from torch import Tensor, arange, cat, full, is_tensor, ones, stack, tensor, where, zeros
from torch.nn import Module
import torch.nn.functional as F

# einops & tensor utilities

from einops import rearrange, repeat
from torch_einops_utils import (
    temp_eval,
    uniform,
    uniform_like
)
from torch_einops_utils.shape import size

# physics & vision

import cv2
import librosa
import mujoco
import numpy as np

# humanhand2sim core & audio

from humanhand2sim.contact import BipartiteContactSpec
from humanhand2sim.humanhand2sim import (
    ActionDelayBuffer,
    BasePPOTrainer,
    BatchedEngine,
    ROIBimanualHandTracker,
    CTRL_DT,
    DIM_SIM_CONTEXT,
    ExtraContact,
    FINGER_ACT_IDXS,
    FailureDigest,
    MissedEvent,
    N_DOFS_1H,
    N_FINGERS,
    N_FINGERS_TOTAL,
    N_HAND_DOFS,
    PITCH_NAMES,
    PRESS_DOFS_10,
    RolloutBatch,
    SIM_DT,
    SUBSTEPS,
    ScoreEval,
    ShadowHandSceneBuilder,
    ShadowKinematics,
    SignalExtractor,
    TEMPLATE_ENV,
    WRIST_ACT_IDXS,
    WorldModelRollout,
    _coerce_signal_reports,
    apply_body_world_params_to_engine,
    apply_overrides,
    apply_proposal_to_edits,
    default,
    divisible_by,
    exists,
    gaussian_smooth_1d,
    load_video_frames,
    make_generator,
    match_onsets,
    render_shadow_frames,
    rollout_bimanual,
    run_quiet,
    safe_norm,
    soft_step,
    synergy_1h_to_ctrl_20,
    to_engine_ctrl,
    to_numpy,
    to_tensor,
    train_bimanual_bc,
    transform_frame_points,
    world_to_frame_points,
    yaw_to_quat
)
from humanhand2sim.audio import (
    AudioReconstructionJudge,
    CQTTranscriber,
    DEFAULT_SAMPLE_RATE,
    extract_cqt,
    midi_to_hz,
    write_wav
)

# domain constants: 6-string nylon classical guitar (E2..E5, 37 semitones, 12 frets, p-i-m-a plucking)

N_GUITAR_STRINGS = 6
N_GUITAR_DOFS = 2 * N_GUITAR_STRINGS            # [0:6] LH fretboard stops, [6:12] RH soundhole pluck rails
GUITAR_HAND_DOF_START = N_GUITAR_DOFS
N_GUITAR_FRETS = 12                             # playable frets 1..12 (+ open string 0)

GUITAR_STRING_NAMES = ('E2', 'A2', 'D3', 'G3', 'B3', 'E4')
GUITAR_STRING_OPEN_MIDI = (40, 45, 50, 55, 59, 64)
GUITAR_STRING_OPEN_HZ = tuple(midi_to_hz(m) for m in GUITAR_STRING_OPEN_MIDI)
GUITAR_STRING_VIS_RAD = (0.00135, 0.00118, 0.00102, 0.00095, 0.00084, 0.00074)
GUITAR_RH_FINGER_NAMES = ('p', 'i', 'm', 'a', 'c')

GUITAR_MIDI_START = 40                          # E2 (open 6th string)
GUITAR_MIDI_END = 76                            # E5 (12th fret on 1st string; 3 full octaves)
N_GUITAR_NOTES = GUITAR_MIDI_END - GUITAR_MIDI_START + 1
GUITAR_NOTE_NAMES = tuple(
    f'{PITCH_NAMES[m % 12]}{(m // 12) - 1}'
    for m in range(GUITAR_MIDI_START, GUITAR_MIDI_END + 1)
)
GUITAR_NOTE_TO_IDX = {name: idx for idx, name in enumerate(GUITAR_NOTE_NAMES)}

# Concert Romantic/Baroque classical guitar geometry in guitar_frame local coordinates (meters)

GUITAR_FRAME_POS = (0.0, 0.0, 0.120)
BRIDGE_X = -0.220
SOUNDHOLE_X = -0.108
FB_START_X = -0.045
NUT_X = 0.300
GUITAR_SCALE_LEN = NUT_X - BRIDGE_X             # 0.520 m vibrating string length (Baroque/Romantic scale)
FB_CENTER_X = 0.5 * (FB_START_X + NUT_X)
FB_HALF_LEN = 0.5 * (NUT_X - FB_START_X)
FB_SURFACE_Z = 0.022
STRING_Z = 0.027
PLUCK_CENTER_X = -0.122
PLUCK_HALF_LEN = 0.064                          # X in [-0.186, -0.058] spanning sul ponticello -> soundhole -> sul tasto

# 6 strings spaced 14.0 mm apart: bass E2 at +Y (top), treble E4 at -Y (bottom)
GUITAR_STRING_Y = (0.035, 0.021, 0.007, -0.007, -0.021, -0.035)

# Contact radii & physical guitar thresholds (meters of slide deflection)
# 5.8mm string rails + 4.2mm fingertips -> 10.0mm contact envelope on 14.0mm pitch = 4.0mm clean neighbor gap (matches violin)
FRET_COL_RAD = 0.0058
PLUCK_COL_RAD = 0.0058
LH_TIP_RAD = 0.0042
RH_TIP_RAD = 0.0042
RH_THUMB_RAD = 0.0046

FRET_STOP_THRESH = 0.0028                       # 2.8 mm firm fret stop
FRET_MUTE_LO = 0.0012                           # [1.2 mm, 2.8 mm) partial stop / accidental neighbor graze -> mute/buzz
FRET_OVERPRESS_THRESH = 0.0074                  # excessive fretboard slam
PLUCK_THRESH = 0.0025                           # 2.5 mm soundhole pluck trigger
PLUCK_RELEASE = 0.0013                          # 1.3 mm pluck re-arm release
PLUCK_MUTE_THRESH = 0.0014                      # RH finger resting on vibrating soundhole string damps sustain
PLUCK_VEL_MIN = 0.045                           # m/s minimum downward pluck velocity (resting gently mutes, never sounds)

# Bimanual Shadow Hand mount base positions in world frame
# LH approaches ebony fingerboard (+X) from viewer side (-Y); RH approaches soundhole (-X) from bridge side (-90 deg Z)
GUITAR_HAND_BASE_POS = (
    (0.190, -0.352, 0.278),                     # lh_mount (2-D multi-finger fretting hand)
    (-0.455, -0.022, 0.273)                     # rh_mount (ergonomic low rosette height: thumb p plucks at ~0.85 rad with +0.37 rad headroom)
)

# 32-D bimanual classical guitar action space:
# LH [0:18]:  [0:3] slide (tx=frets, ty=strings, tz=height) | [3] WRJ2 (yaw) | [4] WRJ1 (pitch) |
#             [5:9] FF..LF J4 abduct (fret X) | [9] THJ4 (neck anchor) | [10:14] FF..LF J3 press (Z) |
#             [14:18] FF..LF J2 arch (independent 2-D string-Y reach across all 6 strings)
# RH [18:32]: [0:3] slide (tx=ponticello/tasto, ty=string bank, tz=height) | [3] WRJ2 |
#             [4] THJ5 (thumb p bass string selector E2/A2/D3) | [5:9] i-m-a-c J4 string selector |
#             [9] THJ4 (thumb p pluck) | [10:14] i-m-a-c independent pluck strokes

N_GUITAR_ACT_LH = 18
N_GUITAR_ACT_RH = 14
N_GUITAR_ACT = N_GUITAR_ACT_LH + N_GUITAR_ACT_RH

GUITAR_ACT_LOW_LH = tensor([
    -0.20, -0.08, -0.055, -0.48, -0.25,
    -0.34, -0.34, -0.34, -0.34, 0.0,
    -0.15, -0.15, -0.15, -0.15,
    0.0, 0.0, 0.0, 0.0
])
GUITAR_ACT_HIGH_LH = tensor([
    0.16, 0.08, 0.065, 0.17, 0.35,
    0.34, 0.34, 0.34, 0.34, 0.90,
    1.35, 1.35, 1.35, 1.35,
    1.35, 1.35, 1.35, 1.35
])
GUITAR_NEUTRAL_LH = tensor([
    0.04, 0.0, 0.010, 0.0, 0.06,
    0.0, 0.0, 0.0, 0.0, 0.08,
    0.14, 0.14, 0.14, 0.14,
    0.15, 0.15, 0.15, 0.15
])

GUITAR_ACT_LOW_RH = tensor([
    -0.07, -0.06, -0.055, -0.30, -0.55,
    -0.34, -0.34, -0.34, -0.34, 0.0,
    -0.15, -0.15, -0.15, -0.15
])
GUITAR_ACT_HIGH_RH = tensor([
    0.07, 0.06, 0.065, 0.17, 0.90,
    0.34, 0.34, 0.34, 0.34, 1.22,
    1.45, 1.45, 1.45, 1.45
])
GUITAR_NEUTRAL_RH = tensor([
    0.0, 0.0, 0.008, 0.0, 0.25,
    0.0, 0.0, 0.0, 0.0, 0.12,
    0.14, 0.14, 0.14, 0.14
])

GUITAR_ACT_LOW = cat((GUITAR_ACT_LOW_LH, GUITAR_ACT_LOW_RH))
GUITAR_ACT_HIGH = cat((GUITAR_ACT_HIGH_LH, GUITAR_ACT_HIGH_RH))
GUITAR_ACT_MID = 0.5 * (GUITAR_ACT_LOW + GUITAR_ACT_HIGH)
GUITAR_ACT_HALF = 0.5 * (GUITAR_ACT_HIGH - GUITAR_ACT_LOW)

# Observation, privileged critic & bipartite contact dimensions
GUITAR_DIM_STATE = N_HAND_DOFS * 2 + N_GUITAR_DOFS          # q_hand(40) + dq_hand(40) + q_guitar(12) = 92
# task features: cur_lh_mask(6) + cur_lh_fret(6) + cur_rh_pluck(6) + next_lh_mask(6) + next_rh_pluck(6) + phase(4) = 34
GUITAR_TASK_DIM = 5 * N_GUITAR_STRINGS + 4
GUITAR_OBS_DIM = GUITAR_DIM_STATE + N_GUITAR_ACT + GUITAR_TASK_DIM + N_GUITAR_ACT * 3   # 92 + 32 + 34 + 96 = 254
GUITAR_PRIV_DIM = DIM_SIM_CONTEXT + N_GUITAR_DOFS                                       # 20 + 12 = 32
GUITAR_CRITIC_OBS_DIM = GUITAR_OBS_DIM + GUITAR_PRIV_DIM                                # 286
GUITAR_VISION_FOVY = (36., 38.)

# Bipartite contact spec: 9 playing fingertips [lh_f1..4, rh_th, rh_f1..4] x 12 string rails [6 fret, 6 pluck]
GUITAR_CONTACT_SPEC = BipartiteContactSpec(
    num_emb = 9,
    num_env = N_GUITAR_DOFS,
    env_dim = 8,
    competitive_groups = ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))
)

GUITAR_PARAM_BOUNDS = (
    ('guitar_dx', -0.022, 0.022),
    ('guitar_dy', -0.022, 0.022),
    ('guitar_dz', -0.015, 0.015),
    ('guitar_yaw', -0.08, 0.08),
    ('string_stiffness_scale', 0.35, 3.0),
    ('string_damping_scale', 0.35, 3.0),
    ('wrist_kp_scale', 0.35, 2.0),
    ('finger_kp_scale', 0.35, 2.0),
    ('hand_damping_scale', 0.35, 2.5)
)
GUITAR_GLOBAL_KEYS = tuple(key for key, _, _ in GUITAR_PARAM_BOUNDS)

# physics params, domain randomization & Metal GPU world tables

@dataclass
class GuitarPhysicsParams:
    guitar_dx: float = 0.
    guitar_dy: float = 0.
    guitar_dz: float = 0.
    guitar_yaw: float = 0.
    string_stiffness_scale: float = 1.
    string_damping_scale: float = 1.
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
class GuitarDomainRandRange:
    guitar_dx: float = 0.0025
    guitar_dy: float = 0.0025
    guitar_dz: float = 0.0020
    guitar_yaw: float = 0.008
    string_stiffness_scale: float = 0.28
    string_damping_scale: float = 0.22
    wrist_kp_scale: float = 0.20
    finger_kp_scale: float = 0.20
    hand_damping_scale: float = 0.20
    finger_bias_std: float = 0.018
    latency_choices: tuple[int, ...] = (0, 1)
    obs_noise_std: float = 0.0010

    @classmethod
    def zero(cls):
        return cls(**{key: 0. for key in GUITAR_GLOBAL_KEYS}, finger_bias_std = 0., latency_choices = (0,), obs_noise_std = 0.)

    def scaled(self, factor, latency_choices = None):
        updates = {key: getattr(self, key) * factor for key in GUITAR_GLOBAL_KEYS}
        return replace(
            self,
            **updates,
            finger_bias_std = self.finger_bias_std * factor,
            latency_choices = default(latency_choices, self.latency_choices)
        )

# Realistic hidden real-robot classical guitar calibration mismatch:
# +4.4mm fret shift + 3.6mm lateral string drift + -3.4mm action drop + high-tension strings + weaker tendons + 1-step latency + mixed 10-finger biases
DEFAULT_REAL_GUITAR_PARAMS = GuitarPhysicsParams(
    guitar_dx = 0.0044,
    guitar_dy = 0.0036,
    guitar_dz = -0.0034,
    guitar_yaw = 0.011,
    string_stiffness_scale = 1.75,
    string_damping_scale = 1.45,
    wrist_kp_scale = 0.74,
    finger_kp_scale = 0.64,
    hand_damping_scale = 1.38,
    action_latency = 1,
    finger_bias = (0.032, -0.052, 0.038, -0.050, 0.042, -0.048, -0.054, 0.036, -0.050, 0.040),
    obs_noise_std = 0.0009
)

def sample_guitar_world_params(center, dr, nworld, gen = None):
    batch = dict()
    for key, lo, hi in GUITAR_PARAM_BOUNDS:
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

def apply_guitar_world_params_to_engine(engine, model, params_batch, act_prm_width = 6):
    apply_body_world_params_to_engine(
        engine, model, params_batch,
        body_name = 'guitar_frame', n_env_dofs = N_GUITAR_DOFS, n_hand_dofs = N_HAND_DOFS,
        pose_keys = ('guitar_dx', 'guitar_dy', 'guitar_dz', 'guitar_yaw'),
        stiff_key = 'string_stiffness_scale', damp_key = 'string_damping_scale',
        wrist_act_idxs = WRIST_ACT_IDXS, finger_act_idxs = FINGER_ACT_IDXS,
        act_prm_width = act_prm_width
    )

# acoustic fretboard geometry, voicing solver & 32-D -> 40-D bimanual synergy mapping

def fret_wire_x_local(fret_k):
    """Exact acoustic fretwire X coordinate in guitar_frame local coordinates (meters)."""
    if fret_k <= 0:
        return NUT_X
    return NUT_X - GUITAR_SCALE_LEN * (1. - 2. ** (-fret_k / 12.))

def fret_stop_x_local(fret_k):
    """Optimal classical guitar fingertip landing X: 28% back behind fretwire k toward fret k-1."""
    if fret_k <= 0:
        return NUT_X
    return 0.72 * fret_wire_x_local(fret_k) + 0.28 * fret_wire_x_local(fret_k - 1)

def x_local_to_fret_and_buzz(tip_x, q_depth):
    """
    Map a left-hand fingertip's local X coordinate & press depth to (fret_k 1..12, fret_buzz [0..1]).
    - Ideal classical guitar landing sits behind the fretwire (cell_frac in [0.06, 0.80]) with firm depth >= 3.0mm.
    - Too far behind the fretwire (>0.82), right on top of the metal fretwire (<0.05), or shallow press -> metallic fret buzz.
    """
    x_val = float(tip_x)
    # Identify which fret cell [x_fret(k), x_fret(k-1)] contains tip_x
    best_k = 1
    for k in range(1, N_GUITAR_FRETS + 1):
        xk = fret_wire_x_local(k)
        x_prev = fret_wire_x_local(k - 1)
        if xk - 0.0020 <= x_val <= x_prev + 0.0020:
            best_k = k
            break
    else:
        best_k = 1 if x_val > fret_wire_x_local(1) else N_GUITAR_FRETS

    xk = fret_wire_x_local(best_k)
    x_prev = fret_wire_x_local(best_k - 1)
    cell_w = max(0.008, x_prev - xk)
    cell_frac = (x_val - xk) / cell_w           # 0.0 = on fretwire, 1.0 = back at previous fretwire

    buzz = 0.
    if cell_frac > 0.82:
        buzz = max(buzz, min(1., (cell_frac - 0.82) / 0.16))
    elif cell_frac < 0.04:
        buzz = max(buzz, min(1., (0.04 - cell_frac) / 0.08))

    d_val = float(q_depth)
    if d_val < 0.0031:
        buzz = max(buzz, min(1., (0.0031 - d_val) / 0.0014))

    return best_k, buzz

def guitar_layout():
    """Return nominal world-frame 6-string fretboard (6 x 13) & soundhole pluck (6) geometry."""
    base = tensor(GUITAR_FRAME_POS, dtype = torch.float32)
    str_y = tensor(GUITAR_STRING_Y, dtype = torch.float32)
    str_z_top = STRING_Z + FRET_COL_RAD + LH_TIP_RAD

    # (6, 13, 3) world target positions for string s at fret k (k=0 -> nut, k=1..12 -> optimal stop behind fret k)
    fret_stop_world = zeros((N_GUITAR_STRINGS, N_GUITAR_FRETS + 1, 3), dtype = torch.float32)
    for s in range(N_GUITAR_STRINGS):
        for k in range(N_GUITAR_FRETS + 1):
            fret_stop_world[s, k] = base + tensor([fret_stop_x_local(k), GUITAR_STRING_Y[s], str_z_top])

    # (6, 3) world soundhole pluck targets for p-i-m-a fingertips (thumb slightly closer to bridge, i-m-a over rosette)
    pluck_world = zeros((N_GUITAR_STRINGS, 3), dtype = torch.float32)
    pluck_z_top = STRING_Z + PLUCK_COL_RAD + RH_TIP_RAD
    for s in range(N_GUITAR_STRINGS):
        px = -0.145 if s <= 1 else -0.112
        pluck_world[s] = base + tensor([px, GUITAR_STRING_Y[s], pluck_z_top])

    fret_wires_x = tensor([fret_wire_x_local(k) for k in range(N_GUITAR_FRETS + 1)], dtype = torch.float32)
    return dict(
        frame_pos = base,
        string_y_local = str_y,
        string_y_world = base[1] + str_y,
        string_z_world = base[2].item() + STRING_Z,
        bridge_x_world = base[0].item() + BRIDGE_X,
        soundhole_x_world = base[0].item() + SOUNDHOLE_X,
        nut_x_world = base[0].item() + NUT_X,
        fret_wires_x_local = fret_wires_x,
        fret_stop_world = fret_stop_world,
        pluck_world = pluck_world
    )

def guitar_act_to_norm(action):
    act = to_tensor(action)
    return ((act - GUITAR_ACT_MID.to(act.device)) / GUITAR_ACT_HALF.to(act.device)).clamp(-1., 1.)

def guitar_synergy_lh_to_ctrl_20(action_18):
    """Map 18-D LH guitar synergy (with independent J4/J3/J2 3-DOF reach per finger) -> 20-D LH ctrl."""
    act = action_18 if is_tensor(action_18) else to_tensor(action_18)
    wrist = act[..., :5]                        # tx, ty, tz, WRJ2, WRJ1
    fingers = rearrange(stack((act[..., 5:9], act[..., 10:14], act[..., 14:18]), dim = -1), '... f j -> ... (f j)')
    th_j4 = act[..., 9:10]
    thumb = cat((torch.full_like(th_j4, 0.15), th_j4, torch.full_like(th_j4, -0.10)), dim = -1)
    return cat((wrist, fingers, thumb), dim = -1)

def guitar_synergy_rh_to_ctrl_20(action_14):
    """Map 14-D RH p-i-m-a plucking synergy -> 20-D RH ctrl (thumb THJ2 tuned for clean bass plunges)."""
    return synergy_1h_to_ctrl_20(
        action_14,
        wrist_pitch = 0.06,
        finger_flex_base = 0.14,
        finger_flex_slope = 0.52,
        finger_flex_offset = 0.15,
        finger_flex_bounds = (0., 1.35),
        thumb_flex_base = -0.25,
        thumb_flex_slope = 0.0,
        thumb_flex_bounds = (-0.45, 0.35)
    )

def guitar_synergy_2h_to_ctrl_40(action_32, finger_bias_10 = None):
    act = action_32 if is_tensor(action_32) else to_tensor(action_32)
    ctrl_lh = guitar_synergy_lh_to_ctrl_20(act[..., :N_GUITAR_ACT_LH])
    ctrl_rh = guitar_synergy_rh_to_ctrl_20(act[..., N_GUITAR_ACT_LH:])
    ctrl = cat((ctrl_lh, ctrl_rh), dim = -1)

    if exists(finger_bias_10):
        bias = finger_bias_10 if is_tensor(finger_bias_10) else to_tensor(finger_bias_10)
        ctrl = ctrl.clone()
        ctrl[..., PRESS_DOFS_10.to(ctrl.device)] += bias.to(dtype = ctrl.dtype, device = ctrl.device)

    return ctrl

def _assign_chord_fingers(sf_pairs):
    """
    Given a sorted-by-string list of (string_idx, fret) pairs for simultaneous notes in a chord:
    Assign ergonomic LH fingers (0=open, 1..4=Index..Pinky) and RH p-i-m-a-c fingers (0..4).
    Returns None if chord cannot be fingered cleanly by 4 LH fingers & 5 RH fingers.
    """
    if not sf_pairs or len(sf_pairs) > 4:
        return None
    strings = [s for s, _ in sf_pairs]
    if len(set(strings)) != len(strings):
        return None

    # Fretted notes: must fit within 4-fret hand span (<= 3 semitone difference between min & max fret)
    fretted = [(i, s, f) for i, (s, f) in enumerate(sf_pairs) if f > 0]
    if len(fretted) > 4:
        return None
    lh_fingers = [0] * len(sf_pairs)
    if fretted:
        min_f = min(f for _, _, f in fretted)
        max_f = max(f for _, _, f in fretted)
        if (max_f - min_f) > 3:
            return None
        # Assign LH fingers monotonically by fret (lowest fret -> Index=1, highest -> Pinky=4),
        # breaking same-fret ties cleanly so adjacent fingers stack across strings without crossing
        ordered = sorted(fretted, key = lambda item: (item[2], item[1]))
        n_fr = len(ordered)
        if n_fr == 1:
            idx0, _, f0 = ordered[0]
            # Idiomatic 1st-position fingering when f<=4, else index/middle
            lh_fingers[idx0] = min(4, max(1, f0)) if f0 <= 4 else (2 if f0 <= 7 else 3)
        else:
            # Spread fingers ergonomically according to fret offsets from min_f
            used = set()
            for rank, (orig_i, s_i, f_i) in enumerate(ordered):
                desired = max(1, min(4, 1 + (f_i - min_f)))
                # Ensure strictly monotonic distinct fingers across the chord
                while desired in used and desired < 4:
                    desired += 1
                while desired in used and desired > 1:
                    desired -= 1
                if desired in used:
                    return None
                used.add(desired)
                lh_fingers[orig_i] = desired
            # Re-check strict monotonicity: lower finger index must NOT sit at higher fret than higher finger index
            f_by_fin = sorted((lh_fingers[i], f) for i, _, f in fretted)
            if any(a[1] > b[1] for a, b in zip(f_by_fin[:-1], f_by_fin[1:])):
                # Fallback strictly sorted assignment 1..n_fr
                for rank, (orig_i, _, _) in enumerate(ordered):
                    lh_fingers[orig_i] = rank + 1

    # RH p-i-m-a-c assignment: choose strictly monotonic fingers minimizing natural string-Y spacing mismatch
    rh_home_y = (0.032, 0.011, -0.009, -0.028, -0.044)
    by_str = sorted(range(len(sf_pairs)), key = lambda i: sf_pairs[i][0])
    n_p = len(by_str)
    best_rh = None

    def pick_rh(depth, min_f, cur):
        nonlocal best_rh
        if depth == n_p:
            # Evaluate ergonomic spacing & palm-shift alignment
            ys_s = [GUITAR_STRING_Y[sf_pairs[by_str[k]][0]] for k in range(n_p)]
            ys_f = [rh_home_y[cur[k]] for k in range(n_p)]
            # Prefer thumb (0) on bass strings 0..2 and avoid unnecessary pinky (4)
            non_th = [ys_s[k] - ys_f[k] for k in range(n_p) if cur[k] > 0]
            shift = sum(non_th) / len(non_th) if non_th else (ys_s[0] - ys_f[0])
            if abs(shift) > 0.048:
                return
            err = sum((ys_s[k] - (ys_f[k] + shift)) ** 2 for k in range(n_p) if cur[k] > 0)
            # Check inter-finger spacing feasibility (adjacent fingers can squeeze/stretch within +/- 15mm of 22mm)
            for k in range(n_p - 1):
                if cur[k] > 0 and cur[k + 1] > 0:
                    ds = ys_s[k] - ys_s[k + 1]
                    df = (cur[k + 1] - cur[k]) * 0.022
                    if abs(ds - df) > 0.015:
                        return
            pen = err * 1000. + 0.02 * abs(shift) * 100. + 0.6 * sum(f == 4 for f in cur)
            # Mild preference for thumb p=0 on bass string (s <= 1)
            if sf_pairs[by_str[0]][0] <= 1 and cur[0] != 0:
                pen += 0.25
            if not exists(best_rh) or pen < best_rh[0]:
                best_rh = (pen, tuple(cur))
            return
        s_i = sf_pairs[by_str[depth]][0]
        for f_c in range(min_f, 5 - (n_p - 1 - depth)):
            # Thumb p(0) handles low bass strings E2(0)/A2(1) cleanly; D3(2)..E4(5) use crisp i-m-a-c strokes
            if f_c == 0 and s_i > 1:
                continue
            if f_c == 4 and s_i < 4:
                continue
            cur.append(f_c)
            pick_rh(depth + 1, f_c + 1, cur)
            cur.pop()

    pick_rh(0, 0, [])
    if not exists(best_rh):
        return None
    rh_fingers = [0] * len(sf_pairs)
    for rank, orig_i in enumerate(by_str):
        rh_fingers[orig_i] = best_rh[1][rank]

    return lh_fingers, rh_fingers

def enumerate_chord_voicings(midi_tuple, max_fret = N_GUITAR_FRETS):
    """Enumerate all physically valid 6-string fretboard voicings for a 1..3-note chord."""
    midis = sorted(set(int(m) for m in midi_tuple))
    if not midis:
        return []
    per_note = []
    for m in midis:
        opts = []
        for s_idx, open_m in enumerate(GUITAR_STRING_OPEN_MIDI):
            f = m - open_m
            if 0 <= f <= max_fret:
                opts.append((s_idx, f))
        if not opts:
            return []
        per_note.append(opts)

    results = []

    def dfs(depth, chosen, used_strings):
        if depth == len(per_note):
            assigned = _assign_chord_fingers(chosen)
            if exists(assigned):
                lh_f, rh_f = assigned
                # Anchor fret position (0 if all open)
                frets_on = [f for _, f in chosen if f > 0]
                pos = float(sum(frets_on)) / len(frets_on) if frets_on else 1.5
                span = (max(frets_on) - min(frets_on)) if frets_on else 0
                # Ergonomic static voicing cost: prefer open strings & low classical positions (frets 0..5)
                cost = 0.35 * pos + 0.45 * span - 0.55 * sum(f == 0 for _, f in chosen)
                # Mild preference for natural p-i-m-a home strings (avoid unnecessary pinky c=4 on RH)
                cost += 0.60 * sum(rf == 4 for rf in rh_f)
                results.append((cost, tuple(chosen), tuple(lh_f), tuple(rh_f), pos))
            return
        for s_idx, f in per_note[depth]:
            if s_idx in used_strings:
                continue
            used_strings.add(s_idx)
            chosen.append((s_idx, f))
            dfs(depth + 1, chosen, used_strings)
            chosen.pop()
            used_strings.remove(s_idx)

    dfs(0, [], set())
    results.sort(key = lambda r: r[0])
    return results[:12]

def solve_piece_voicings(chord_midi_list):
    """Viterbi dynamic program assigning ergonomic, position-smooth 6-string voicings across a full piece."""
    cand_lists = []
    for midis in chord_midi_list:
        cands = enumerate_chord_voicings(midis)
        # If a 3-note chord has no valid 4-fret voicing, fall back cleanly to its strongest 2 notes
        if not cands and len(midis) > 2:
            cands = enumerate_chord_voicings(midis[:2])
        if not cands and len(midis) > 1:
            cands = enumerate_chord_voicings((midis[0],))
        cand_lists.append(cands)

    n = len(cand_lists)
    if n == 0:
        return []

    dp = [{} for _ in range(n)]
    back = [{} for _ in range(n)]
    for j, c in enumerate(cand_lists[0]):
        dp[0][j] = c[0]
        back[0][j] = -1

    for i in range(1, n):
        for j, cj in enumerate(cand_lists[i]):
            best_val = float('inf')
            best_k = 0
            for k, ck in enumerate(cand_lists[i - 1]):
                shift_pen = 0.55 * abs(cj[4] - ck[4])
                # Reward sharing identical string-fret anchors across consecutive chords (guide finger)
                shared = len(set(cj[1]) & set(ck[1]))
                val = dp[i - 1][k] + cj[0] + shift_pen - 0.25 * shared
                if val < best_val:
                    best_val = val
                    best_k = k
            dp[i][j] = best_val
            back[i][j] = best_k

    best_last = min(dp[-1], key = dp[-1].get)
    chosen_idxs = [0] * n
    cur = best_last
    for i in range(n - 1, -1, -1):
        chosen_idxs[i] = cur
        cur = back[i][cur]

    return [cand_lists[i][chosen_idxs[i]] for i in range(n)]

# Menagerie bimanual Shadow Hands + 6-string classical guitar MJCF builder

class GuitarSceneBuilder(ShadowHandSceneBuilder):
    lh_forearm_tilt_deg = -6.
    rh_forearm_tilt_deg = -6.
    arm_base_kp = 1650.
    arm_base_damp = 54.
    fret_stiffness = 110.
    fret_springref = -0.0014
    fret_damping = 2.4
    pluck_stiffness = 95.
    pluck_springref = -0.0014
    pluck_damping = 2.0
    lh_slide_specs = (('tx', '1 0 0', '-0.20 0.16'), ('ty', '0 1 0', '-0.08 0.08'), ('tz', '0 0 1', '-0.055 0.065'))
    rh_slide_specs = (('tx', '1 0 0', '-0.07 0.07'), ('ty', '0 1 0', '-0.06 0.06'), ('tz', '0 0 1', '-0.055 0.065'))
    cam_top = ((0.03, -0.06, 0.88), (0.03, 0.00, 0.14))
    cam_hero = ((-0.06, -0.48, 0.76), (0.04, 0.00, 0.14))

    @staticmethod
    def _forearm_quat_for_pose(tilt_deg, yaw_deg):
        rot_palm = tensor([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]], dtype = torch.float64)
        rot_wz = tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype = torch.float64)
        rt = math.radians(tilt_deg)
        ct, st = math.cos(rt), math.sin(rt)
        rot_tilt = tensor([[1., 0., 0.], [0., ct, -st], [0., st, ct]], dtype = torch.float64)
        ry = math.radians(yaw_deg)
        cy, sy = math.cos(ry), math.sin(ry)
        rot_yaw = tensor([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]], dtype = torch.float64)
        quat = np.zeros(4, dtype = np.float64)
        mujoco.mju_mat2Quat(quat, to_numpy(rot_yaw @ rot_tilt @ rot_palm @ rot_wz.T).reshape(-1))
        return ' '.join(f'{v:.6f}' for v in quat)

    def _build_guitar_hand_subtree(self, xml_path, side, base_pos, yaw_deg, slide_specs, params):
        root = ET.parse(xml_path).getroot()
        prefix = 'rh' if side == 'right' else 'lh'
        is_right = (side == 'right')
        joint_defaults = self._extract_default_joints(root)
        meshes, mesh_rename = self._collect_meshes(root, prefix)

        forearm = root.find('worldbody').find(f"body[@name='{prefix}_forearm']")
        tilt = self.rh_forearm_tilt_deg if is_right else self.lh_forearm_tilt_deg
        forearm.attrib.update(pos = '0 0 0', quat = self._forearm_quat_for_pose(tilt, yaw_deg))
        forearm.attrib.pop('childclass', None)
        inertial = forearm.find('inertial')
        if exists(inertial):
            inertial.attrib.update(mass = '0.28', diaginertia = '0.0014 0.0014 0.0008')

        arm_kp = self.arm_base_kp * params.wrist_kp_scale
        arm_damp = self.arm_base_damp * params.hand_damping_scale
        mount_pos = ' '.join(f'{v:.5f}' for v in base_pos)
        mount = ET.Element('body', dict(name = f'{prefix}_mount', pos = mount_pos))
        for axis_name, vec, rng in slide_specs:
            ET.SubElement(mount, 'joint', dict(
                name = f'{prefix}_{axis_name}', type = 'slide', axis = vec, range = rng,
                limited = 'true', damping = f'{arm_damp:.4f}', armature = '0.04'
            ))
        mount.append(forearm)

        self._patch_hand_bodies(mount, prefix, mesh_rename)
        for geom in mount.iter('geom'):
            gname = geom.attrib.get('name', '')
            if gname.startswith('lh_tip_col_'):
                # LH thumb (tip 0) tucked as neck anchor (non-string-contacting); FF..LF (1..4) fret strings (1 <-> 2)
                if gname == 'lh_tip_col_0':
                    geom.attrib.update(size = '0.0040', contype = '0', conaffinity = '0')
                else:
                    geom.attrib.update(
                        size = f'{LH_TIP_RAD:.4f}', contype = '1', conaffinity = '2', friction = '0.7 0.02 0.02'
                    )
            elif gname.startswith('rh_tip_col_'):
                # RH p-i-m-a-c fingertips pluck soundhole strings (8 <-> 4, completely isolated from LH fret rails)
                rad = RH_THUMB_RAD if gname == 'rh_tip_col_0' else RH_TIP_RAD
                geom.attrib.update(
                    size = f'{rad:.4f}', contype = '8', conaffinity = '4', friction = '0.45 0.02 0.02'
                )

        orig_specs = self.slide_specs
        try:
            self.slide_specs = slide_specs
            actuators = self._configure_joints_and_actuators(mount, prefix, joint_defaults, params, arm_kp)
        finally:
            self.slide_specs = orig_specs
        return meshes, ET.tostring(mount, encoding = 'unicode'), actuators

    def _guitar_string_specs(self, params):
        specs = []
        for idx in range(N_GUITAR_STRINGS):
            specs.append(dict(
                idx = idx,
                name = GUITAR_STRING_NAMES[idx],
                y = GUITAR_STRING_Y[idx],
                z = STRING_Z,
                vis_rad = GUITAR_STRING_VIS_RAD[idx],
                material = 'guitar_bass_str' if idx < 3 else 'guitar_treble_str',
                fret_col_rad = FRET_COL_RAD,
                pluck_col_rad = PLUCK_COL_RAD,
                fret_stiffness = self.fret_stiffness * params.string_stiffness_scale,
                fret_springref = self.fret_springref,
                fret_damping = self.fret_damping * params.string_damping_scale,
                pluck_stiffness = self.pluck_stiffness * params.string_stiffness_scale,
                pluck_springref = self.pluck_springref,
                pluck_damping = self.pluck_damping * params.string_damping_scale
            ))
        return specs

    def build_xml(
        self,
        params = None,
        template_name = 'bimanual_shadow_guitar.xml.j2',
        model_name = 'bimanual_shadow_guitar',
        extra_context = None
    ):
        params = default(params, GuitarPhysicsParams())
        assets_root = self.ensure_assets()

        lh_meshes, lh_body, lh_acts = self._build_guitar_hand_subtree(
            assets_root / 'left_hand.xml', 'left', GUITAR_HAND_BASE_POS[0], 0.0, self.lh_slide_specs, params
        )
        rh_meshes, rh_body, rh_acts = self._build_guitar_hand_subtree(
            assets_root / 'right_hand.xml', 'right', GUITAR_HAND_BASE_POS[1], -90.0, self.rh_slide_specs, params
        )
        gpos = (
            GUITAR_FRAME_POS[0] + params.guitar_dx,
            GUITAR_FRAME_POS[1] + params.guitar_dy,
            GUITAR_FRAME_POS[2] + params.guitar_dz
        )
        quat_g = yaw_to_quat(tensor([params.guitar_yaw]))[0]
        frets = [dict(idx = k, x = fret_wire_x_local(k)) for k in range(1, 20)]

        context = dict(
            model_name = model_name,
            mesh_dir = assets_root / 'assets',
            sim_dt = SIM_DT,
            solver_iterations = 48,
            cam_top_pos = ' '.join(f'{v:.3f}' for v in self.cam_top[0]),
            cam_top_xyaxes = self._lookat_xyaxes(*self.cam_top),
            cam_hero_pos = ' '.join(f'{v:.3f}' for v in self.cam_hero[0]),
            cam_hero_xyaxes = self._lookat_xyaxes(*self.cam_hero),
            meshes = [*lh_meshes, *rh_meshes],
            actuators = [*lh_acts, *rh_acts],
            lh_body = lh_body,
            rh_body = rh_body,
            guitar_pos = f'{gpos[0]:.5f} {gpos[1]:.5f} {gpos[2]:.5f}',
            guitar_quat = ' '.join(f'{v.item():.6f}' for v in quat_g),
            bridge_x = BRIDGE_X,
            soundhole_x = SOUNDHOLE_X,
            fb_center_x = FB_CENTER_X,
            fb_half_len = FB_HALF_LEN,
            fb_surface_z = FB_SURFACE_Z,
            nut_x = NUT_X,
            pluck_center_x = PLUCK_CENTER_X,
            pluck_half_len = PLUCK_HALF_LEN,
            strings = self._guitar_string_specs(params),
            frets = frets
        ) | default(extra_context, dict())
        return TEMPLATE_ENV.get_template(template_name).render(**context)

def build_guitar_xml(params = None, extra_context = None):
    return GuitarSceneBuilder().build_xml(params = params, extra_context = extra_context)

def build_guitar_model(params = None, extra_context = None):
    return mujoco.MjModel.from_xml_string(build_guitar_xml(params = params, extra_context = extra_context))

# differentiable batched FK & multi-finger polyphonic chord IK

class GuitarKinematics(Module):
    """Differentiable batched PyTorch FK for all 10 Shadow Hand fingertips over the 6-string guitar."""

    def __init__(self, model, hand_dof_start = GUITAR_HAND_DOF_START):
        super().__init__()
        self.tips_fk = ShadowKinematics(model, hand_dof_start = hand_dof_start)
        self.tip_geom_ids = self.tips_fk.tip_geom_ids

    def forward(self, q_hand):                  # (* 40) -> (* 2 5 3)
        return self.tips_fk(q_hand)

class GuitarHandIK:
    """Bimanual multi-finger classical guitar chord IK (2-D LH fretting + simultaneous RH p-i-m-a plucking)."""
    n_iters = 26
    target_fret_depth = 0.0044                  # nominal ~4.4 mm clean fret stop (zero buzz)
    target_pluck_depth = 0.0044                 # nominal ~4.4 mm crisp soundhole pluck
    hover_j3 = 0.14
    hover_j2 = 0.15
    hover_th4 = 0.12
    fd_eps = 1e-4
    damping_eps = 1e-5
    step_clip = 0.22
    lh_finger_dx = (0.0, 0.033, 0.011, -0.011, -0.033)
    rh_finger_dy = (0.042, 0.023, 0.001, -0.021, -0.043)

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    def _dls_solve(self, model, data, side, active_targets, act_init, free_dofs, low_64, high_64, reg_w, act_ref):
        """Generic damped least-squares multi-fingertip IK in world coordinates for LH (18-D) or RH (14-D)."""
        is_right = (side == 'right')
        pfx = 'rh' if is_right else 'lh'
        dof_off = GUITAR_HAND_DOF_START + (N_DOFS_1H if is_right else 0)
        syn_fn = guitar_synergy_rh_to_ctrl_20 if is_right else guitar_synergy_lh_to_ctrl_20

        tip_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{pfx}_tip_col_{f}') for f, _ in active_targets]
        tgt_vec = cat([to_tensor(pos, dtype = torch.float64) for _, pos in active_targets])
        m_dim = len(tgt_vec)
        k_dim = len(free_dofs)

        def eval_tips(a_vec):
            data.qpos[:] = 0.
            data.qpos[dof_off : dof_off + N_DOFS_1H] = to_numpy(syn_fn(a_vec.float()))
            mujoco.mj_fwdPosition(model, data)
            return cat([to_tensor(data.geom_xpos[gid], dtype = torch.float64) for gid in tip_ids])

        act = act_init.clone()
        for _ in range(self.n_iters):
            pos = eval_tips(act)
            err = tgt_vec - pos
            if err.reshape(-1, 3).norm(dim = -1).max().item() < 5e-4:
                break

            jac = zeros((m_dim, k_dim), dtype = torch.float64)
            for col, dof in enumerate(free_dofs):
                probe = act.clone()
                probe[dof] = min(high_64[dof].item(), act[dof].item() + self.fd_eps)
                delta = probe[dof].item() - act[dof].item()
                if delta < 1e-7:
                    probe[dof] = max(low_64[dof].item(), act[dof].item() - self.fd_eps)
                    delta = probe[dof].item() - act[dof].item()
                jac[:, col] = (eval_tips(probe) - pos) / delta

            lhs = jac.T @ jac + torch.diag(reg_w + self.damping_eps)
            rhs = jac.T @ err - reg_w * (act[free_dofs] - act_ref[free_dofs])
            step = torch.linalg.solve(lhs, rhs).clamp(-self.step_clip, self.step_clip)
            act[free_dofs] = (act[free_dofs] + step).clamp(low_64[free_dofs], high_64[free_dofs])

        return act.float()

    def solve_left_chord(self, stops, model = None, layout = None, settle_verify = True, prev_act = None):
        """
        Solve 18-D LH action for simultaneous multi-finger polyphonic fretting.
        stops: list/tuple of (string_idx 0..5, fret_k 1..12, lh_finger 1..4) — empty list -> clean hover pose.
        """
        layout = default(layout, guitar_layout())
        low_64 = GUITAR_ACT_LOW_LH.double()
        high_64 = GUITAR_ACT_HIGH_LH.double()

        if not stops:
            out = GUITAR_NEUTRAL_LH.clone()
            if exists(prev_act):
                out[0] = prev_act[0].clamp(GUITAR_ACT_LOW_LH[0], GUITAR_ACT_HIGH_LH[0])
                out[1] = prev_act[1].clamp(GUITAR_ACT_LOW_LH[1], GUITAR_ACT_HIGH_LH[1])
            return out

        own_model = not exists(model)
        model = default(model, build_guitar_model())
        data = mujoco.MjData(model)

        # Desired dynamic 3-D fingertip positions (exact fret stop X, string center Y, 4.4 mm below top contact surface)
        desired_pts = []
        for s_idx, fret_k, f_idx in stops:
            pt = layout['fret_stop_world'][s_idx, fret_k].clone()
            pt[2] -= self.target_fret_depth
            desired_pts.append((f_idx, pt))

        # Initial static target with +5.5 mm gravity-sag feedforward
        ik_targets = [(f_idx, pt + tensor([0., 0., 0.0055])) for f_idx, pt in desired_pts]

        # Smart ergonomic initial guess from mean target fret X and string Y
        act_ref = GUITAR_NEUTRAL_LH.double().clone()
        mean_tx = sum(t[0].item() - GUITAR_HAND_BASE_POS[0][0] - self.lh_finger_dx[f] for f, t in desired_pts) / len(desired_pts)
        mean_ty = sum(t[1].item() - (GUITAR_HAND_BASE_POS[0][1] + 0.352) for _, t in desired_pts) / len(desired_pts)
        act_ref[0] = max(low_64[0].item(), min(high_64[0].item(), mean_tx))
        act_ref[1] = max(low_64[1].item(), min(high_64[1].item(), mean_ty))
        act_ref[2] = 0.004

        free_dofs = [0, 1, 2, 3, 4]
        reg_list = [0.0005, 0.0010, 0.0030, 0.0040, 0.0060]
        active_set = set()
        for s_idx, _, f_idx in stops:
            active_set.add(f_idx)
            s_frac = s_idx / max(1, N_GUITAR_STRINGS - 1)
            act_ref[9 + f_idx] = 0.78 + 0.28 * s_frac       # J3 press
            act_ref[13 + f_idx] = 0.12 + 0.88 * s_frac      # J2 string-Y arch
            free_dofs.extend([4 + f_idx, 9 + f_idx, 13 + f_idx])
            reg_list.extend([0.0012, 0.0008, 0.0005])

        for f_idx in range(1, N_FINGERS):
            if f_idx not in active_set:
                act_ref[9 + f_idx] = self.hover_j3
                act_ref[13 + f_idx] = self.hover_j2

        free_t = tensor(free_dofs, dtype = torch.long)
        reg_t = tensor(reg_list, dtype = torch.float64)
        act = self._dls_solve(model, data, 'left', ik_targets, act_ref, free_t, low_64, high_64, reg_t, act_ref)

        if settle_verify:
            # 3-D closed-loop dynamic sag & compliance compensation starting from hover
            tip_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'lh_tip_col_{f}') for f, _ in desired_pts]
            for _ in range(4):
                hover_lh = act.clone()
                hover_lh[2] = min(GUITAR_ACT_HIGH_LH[2].item(), act[2].item() + 0.022)
                hover_lh[10:14] = self.hover_j3
                hover_lh[14:18] = self.hover_j2
                hover_ctrl = to_numpy(guitar_synergy_2h_to_ctrl_40(cat((hover_lh, GUITAR_NEUTRAL_RH))))
                ctrl_2h = to_numpy(guitar_synergy_2h_to_ctrl_40(cat((act, GUITAR_NEUTRAL_RH))))
                data.qpos[:] = 0.
                data.qvel[:] = 0.
                data.qpos[GUITAR_HAND_DOF_START:] = hover_ctrl
                for _ in range(16):
                    data.ctrl[:] = ctrl_2h
                    mujoco.mj_step(model, data, nstep = SUBSTEPS)
                qf = data.qpos[:N_GUITAR_STRINGS]
                max_err = 0.
                new_targets = []
                for idx_t, ((f_idx, tgt_des), (_, cur_ik_t), (s_idx, _, _)) in enumerate(zip(desired_pts, ik_targets, stops)):
                    got_pos = to_tensor(data.geom_xpos[tip_ids[idx_t]])
                    err_xy = tgt_des[:2] - got_pos[:2]
                    err_z = float(qf[s_idx]) - self.target_fret_depth   # >0 too deep -> raise Z (+), <0 too shallow -> lower Z (-)
                    err_vec = tensor([err_xy[0].item(), err_xy[1].item(), err_z])
                    max_err = max(max_err, err_vec.abs().max().item())
                    new_targets.append((f_idx, cur_ik_t + 0.85 * err_vec.clamp(-0.012, 0.012)))
                if max_err < 0.0007:
                    break
                ik_targets = new_targets
                act = self._dls_solve(model, data, 'left', ik_targets, act.double(), free_t, low_64, high_64, reg_t, act_ref)

        return act.clamp(GUITAR_ACT_LOW_LH, GUITAR_ACT_HIGH_LH)

    def solve_right_pluck(self, plucks, model = None, layout = None, settle_verify = True, hover = False):
        """
        Solve 14-D RH p-i-m-a action for simultaneous 1..3-string soundhole plucking (or hover preparation).
        plucks: list/tuple of (string_idx 0..5, rh_finger 0..4) where 0=p, 1=i, 2=m, 3=a, 4=c.
        """
        layout = default(layout, guitar_layout())
        if not plucks:
            return GUITAR_NEUTRAL_RH.clone()

        low_64 = GUITAR_ACT_LOW_RH.double()
        high_64 = GUITAR_ACT_HIGH_RH.double()
        model = default(model, build_guitar_model())
        data = mujoco.MjData(model)

        z_shift = +0.022 if hover else (0.0055 - self.target_pluck_depth)
        desired_pts = []
        ik_targets = []
        for s_idx, f_idx in plucks:
            pt = layout['pluck_world'][s_idx].clone()
            pt[0] = GUITAR_FRAME_POS[0] + (-0.158 if f_idx == 0 else -0.112)
            desired_pts.append((f_idx, pt - tensor([0., 0., self.target_pluck_depth])))
            ik_targets.append((f_idx, pt + tensor([0., 0., z_shift])))

        act_ref = GUITAR_NEUTRAL_RH.double().clone()
        non_th = [(f, t) for f, t in desired_pts if f > 0]
        ref_pairs = non_th if non_th else desired_pts
        mean_ty = sum(t[1].item() - self.rh_finger_dy[f] for f, t in ref_pairs) / len(ref_pairs)
        act_ref[1] = max(low_64[1].item(), min(high_64[1].item(), mean_ty))
        act_ref[2] = 0.014 if hover else 0.000

        free_dofs = [0, 1, 2, 3]
        reg_list = [0.0080, 0.0010, 0.0050, 0.0060]
        active_set = set()
        for s_idx, f_idx in plucks:
            active_set.add(f_idx)
            if f_idx == 0:
                act_ref[4] = max(-0.30, min(0.65, 0.16 + 0.18 * s_idx))
                act_ref[9] = 0.48 if hover else 0.88
                free_dofs.extend([4, 9])
                reg_list.extend([0.0008, 0.0006])
            else:
                act_ref[9 + f_idx] = 0.22 if hover else 0.62
                free_dofs.extend([4 + f_idx, 9 + f_idx])
                reg_list.extend([0.0010, 0.0008])

        for f_idx in range(N_FINGERS):
            if f_idx not in active_set:
                act_ref[9 if f_idx == 0 else 9 + f_idx] = self.hover_th4 if f_idx == 0 else self.hover_j3

        free_t = tensor(free_dofs, dtype = torch.long)
        reg_t = tensor(reg_list, dtype = torch.float64)
        act = self._dls_solve(model, data, 'right', ik_targets, act_ref, free_t, low_64, high_64, reg_t, act_ref)

        if settle_verify and not hover:
            tip_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'rh_tip_col_{f}') for f, _ in desired_pts]
            for _ in range(5):
                hover_rh = act.clone()
                hover_rh[2] = min(GUITAR_ACT_HIGH_RH[2].item(), act[2].item() + 0.022)
                hover_rh[9] = self.hover_th4
                hover_rh[10:14] = self.hover_j3
                hover_ctrl = to_numpy(guitar_synergy_2h_to_ctrl_40(cat((GUITAR_NEUTRAL_LH, hover_rh))))
                ctrl_2h = to_numpy(guitar_synergy_2h_to_ctrl_40(cat((GUITAR_NEUTRAL_LH, act))))
                data.qpos[:] = 0.
                data.qvel[:] = 0.
                data.qpos[GUITAR_HAND_DOF_START:] = hover_ctrl
                for _ in range(16):
                    data.ctrl[:] = ctrl_2h
                    mujoco.mj_step(model, data, nstep = SUBSTEPS)
                qp = data.qpos[N_GUITAR_STRINGS : N_GUITAR_DOFS]
                max_err = 0.
                new_targets = []
                for idx_t, ((f_idx, tgt_des), (_, cur_ik_t), (s_idx, _)) in enumerate(zip(desired_pts, ik_targets, plucks)):
                    got_pos = to_tensor(data.geom_xpos[tip_ids[idx_t]])
                    err_xy = tgt_des[:2] - got_pos[:2]
                    err_z = float(qp[s_idx]) - self.target_pluck_depth
                    err_vec = tensor([err_xy[0].item() * 0.4, err_xy[1].item(), err_z])
                    max_err = max(max_err, max(abs(err_xy[1].item()), abs(err_z)))
                    new_targets.append((f_idx, cur_ik_t + 0.85 * err_vec.clamp(-0.012, 0.012)))
                if max_err < 0.0007:
                    break
                ik_targets = new_targets
                act = self._dls_solve(model, data, 'right', ik_targets, act.double(), free_t, low_64, high_64, reg_t, act_ref)

        return act.clamp(GUITAR_ACT_LOW_RH, GUITAR_ACT_HIGH_RH)


# real classical guitarist video Human2Sim: Wikimedia Bach BWV 1002 clip, GuitarBimanualHandTracker,
# GuitarDetector, polyphonic GuitarAudioExtractor & GuitarHandRetargeter

WIKIMEDIA_BACH_BWV1002_URL = (
    'https://upload.wikimedia.org/wikipedia/commons/0/03/'
    'Bach_Bourree_in_B_minor_BWV_1002.webm'
)
WIKIMEDIA_USER_AGENT = 'HumanHand2SimResearch/0.0.4 (https://github.com/lucidrains/humanhand2sim)'
# Tight studio crop around classical guitarist's bridge, soundhole/RH, full fretboard/LH & slotted headstock (1280x720)
BACH_BWV1002_CROP = (780, 598, 170, 122)        # w, h, x, y (aspect 1.304 matching 480x368 render)

@dataclass(frozen = True)
class GuitarNoteEvent:
    note_idx: int                               # 0..36 (concert MIDI 40..76, E2..E5)
    note_name: str
    string_idx: int                             # 0..5 (E2, A2, D3, G3, B3, E4)
    fret: int                                   # 0=open string, 1..12=fretted
    lh_finger: int                              # 0=open, 1=index, 2=middle, 3=ring, 4=pinky
    rh_finger: int                              # 0=p(thumb), 1=i, 2=m, 3=a, 4=c
    chord_id: int                               # groups simultaneous polyphonic voices
    chord_size: int                             # 1=single note, 2=double stop, 3=triad
    start_step: int
    hold_steps: int
    end_step: int
    hand: int = 0                               # 0=bass strings (E2..D3), 1=treble strings (G3..E4)
    finger_hint: int = 1                        # primary LH finger (or RH finger if open string)

@dataclass
class GuitarCalib:
    bridge_uv: tuple[float, float]
    soundhole_uv: tuple[float, float]
    soundhole_rad_px: float
    nut_uv: tuple[float, float]
    neck_angle_rad: float
    scale_len_px: float
    fret_u_px: Tensor                           # (13,) calibrated fretwire u coords (0=nut .. 12)
    fret_v_px: Tensor                           # (13,) calibrated fretwire v coords
    string_perp_uv: tuple[float, float]         # unit vector across strings (bass +Y -> treble -Y)
    string_pitch_px: float
    calib_score: float
    crop_box: tuple[int, int, int, int]

@dataclass
class GuitarCapture:
    frames_rgb: np.ndarray
    lh_lm21_px: Tensor                          # guitarist's LEFT hand (fretboard, larger u in image)
    rh_lm21_px: Tensor                          # guitarist's RIGHT hand (soundhole, smaller u in image)
    lh_det_rate: float
    rh_det_rate: float
    calib: GuitarCalib
    extracted_events: list[GuitarNoteEvent]
    a_retarget: Tensor                          # (T, 32) retargeted bimanual Shadow Hand actions
    fret_stop_world: Tensor                     # (6, 13, 3) nominal world fretboard stop positions
    pluck_world: Tensor                         # (6, 3) nominal world soundhole pluck positions
    signals: dict[str, Any] = field(default_factory = dict)

    @property
    def total_steps(self):
        return len(self.frames_rgb)

    @property
    def string_counts(self):
        return {
            GUITAR_STRING_NAMES[s]: sum(ev.string_idx == s for ev in self.extracted_events)
            for s in range(N_GUITAR_STRINGS)
        }

    @property
    def polyphony_counts(self):
        chord_sizes = dict()
        for ev in self.extracted_events:
            chord_sizes[ev.chord_id] = ev.chord_size
        return {
            k: sum(sz == k for sz in chord_sizes.values())
            for k in (1, 2, 3)
        }

def ensure_guitar_clip(
    data_dir = 'data',
    start_sec = 4.5,
    duration_sec = 28.4,
    sample_rate = DEFAULT_SAMPLE_RATE,
    fps = 50,
    width = 640,
    height = 490,
    min_bytes = 100_000
):
    root = Path(data_dir)
    root.mkdir(parents = True, exist_ok = True)
    tag = f'{int(round(start_sec * 10))}_{int(duration_sec)}s'
    mp4_path = root / f'real_bach_bourree_bwv1002_{tag}.mp4'
    wav_path = root / f'real_bach_bourree_bwv1002_{tag}.wav'

    if (
        wav_path.exists() and wav_path.stat().st_size >= min_bytes
        and mp4_path.exists() and mp4_path.stat().st_size >= min_bytes
    ):
        return mp4_path, wav_path

    raw_webm = root / '_raw_bach_bwv1002.webm'
    if not raw_webm.exists() or raw_webm.stat().st_size < 1_000_000:
        req = urllib.request.Request(WIKIMEDIA_BACH_BWV1002_URL, headers = {'User-Agent': WIKIMEDIA_USER_AGENT})
        with urllib.request.urlopen(req, timeout = 90) as resp, open(raw_webm, 'wb') as out_f:
            while chunk := resp.read(1 << 20):
                out_f.write(chunk)

    if not wav_path.exists() or wav_path.stat().st_size < min_bytes:
        tmp_wav = root / '_tmp_gtr_raw.wav'
        # Strip sub-bass room rumble below classical guitar open E2 (82.4 Hz) with a clean 70 Hz high-pass
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', str(raw_webm),
            '-af', 'highpass=f=70', '-ar', str(sample_rate), '-ac', '1', str(tmp_wav)
        ])
        y, _ = librosa.load(str(tmp_wav), sr = sample_rate, mono = True)
        peak = float(np.max(np.abs(y)))
        if peak > 1e-6:
            y = np.clip(y / peak * 0.85, -1., 1.)
        write_wav(y, wav_path, sample_rate = sample_rate)
        tmp_wav.unlink(missing_ok = True)

    if not mp4_path.exists() or mp4_path.stat().st_size < min_bytes:
        tmp_vid = root / '_tmp_gtr_vid.mp4'
        cw, ch, cx, cy = BACH_BWV1002_CROP
        vf = f'crop={cw}:{ch}:{cx}:{cy},scale={width}:{height},fps={fps}'
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', str(raw_webm), '-vf', vf,
            '-c:v', 'libx264', '-crf', '18', '-an', str(tmp_vid)
        ])
        run_quiet([
            'ffmpeg', '-y', '-i', str(tmp_vid), '-i', str(wav_path),
            '-c:v', 'copy', '-c:a', 'aac', '-shortest', str(mp4_path)
        ])
        tmp_vid.unlink(missing_ok = True)

    return mp4_path, wav_path

class GuitarBimanualHandTracker(ROIBimanualHandTracker):
    """MediaPipe 42-pt bimanual tracker with horizontal soundhole/fretboard split and zoomed ROI fallback."""
    min_confidence = 0.14
    roi_half_w = 115
    roi_half_h = 115
    hand_ema = 0.82
    split_axis = 0
    first_is_lh = False
    sort_landmark = 9
    init_first_frac = (0.16, 0.72)
    init_second_frac = (0.58, 0.70)
    probe_max_frames = 160
    roi_margin_px = 35.
    failure_label = 'guitar'

class GuitarDetector:
    """Calibrate classical guitar neck axis, soundhole rosette, ivory nut, 6 strings & 12 silver fretwires."""
    median_samples = 45

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    def detect(self, frames_rgb, lh_lm21_px, rh_lm21_px):
        stride = max(1, len(frames_rgb) // self.median_samples)
        median_rgb = to_numpy(to_tensor(frames_rgb[::stride]).median(dim = 0).values.to(torch.uint8))
        gray = to_tensor(cv2.cvtColor(median_rgb, cv2.COLOR_RGB2GRAY))
        height, width = gray.shape

        # Tracked RH fingertips hover over soundhole; tracked LH fingertips fret along ebony neck
        rh_med = rh_lm21_px[:, [4, 8, 12, 16], :2].median(dim = 0).values.mean(dim = 0)
        lh_med = lh_lm21_px[:, [8, 12, 16, 20], :2].median(dim = 0).values.mean(dim = 0)

        # Estimate neck centerline from gleaming silver fretwire horizontal-gradient texture |dI/dx|
        # (completely immune to dark background / black shirt above the neck)
        gx = (gray[:, 2:] - gray[:, :-2]).abs()
        gx = F.pad(gx, (1, 1))
        # Also detect bright string-like horizontal edges |dI/dy| on the dark fingerboard
        gy = (gray[2:, :] - gray[:-2, :]).abs()
        gy = F.pad(gy, (0, 0, 1, 1))
        tex = gx + 0.6 * gy

        init_axis = lh_med - rh_med
        slope_init = max(-0.25, min(0.15, init_axis[1].item() / max(40., init_axis[0].item())))
        x_lo = max(16, int(rh_med[0].item() + 0.22 * width))
        x_hi = min(width - 16, int(lh_med[0].item() + 0.16 * width))
        col_xs, col_ys, col_ws = [], [], []
        for cx in range(x_lo, x_hi, 3):
            y_exp = lh_med[1].item() + slope_init * (cx - lh_med[0].item())
            y0 = max(12, int(y_exp - 44))
            y1 = min(height - 12, int(y_exp + 44))
            if y1 - y0 < 28:
                continue
            # Local patch texture score in a 24px tall x 9px wide window centered along fingerboard
            patch = tex[y0:y1, max(0, cx - 4) : min(width, cx + 5)].mean(dim = 1)
            win = 22
            if len(patch) <= win:
                continue
            conv = rearrange(F.avg_pool1d(rearrange(patch, 'l -> 1 1 l'), kernel_size = win, stride = 1), '1 1 l -> l')
            # prefer dark ebony background (mean gray < 130) with strong silver fretwire texture
            mean_g = rearrange(F.avg_pool1d(rearrange(gray[y0:y1, cx], 'l -> 1 1 l'), kernel_size = win, stride = 1), '1 1 l -> l')
            ebony_gate = ((145. - mean_g) / 80.).clamp(0.1, 1.2)
            score = conv * ebony_gate
            best_v, best_i = score.max(dim = 0)
            if best_v.item() > 8.0:
                col_xs.append(float(cx))
                col_ys.append(float(y0 + best_i.item() + 0.5 * win + 9.0))
                col_ws.append(best_v.item())

        if len(col_xs) >= 10:
            xs = np.asarray(col_xs)
            ys = np.asarray(col_ys)
            ws = np.asarray(col_ws)
            sy, iy = np.polyfit(xs, ys, 1, w = ws)
            for _ in range(3):
                resid = np.abs(ys - (sy * xs + iy))
                inliers = resid < max(3.5, float(np.percentile(resid, 65)))
                if inliers.sum() >= 8:
                    sy, iy = np.polyfit(xs[inliers], ys[inliers], 1, w = ws[inliers])
            sy = float(np.clip(sy, -0.25, 0.15))
            iy = float(np.median(ys - sy * xs))
            inlier_frac = float(np.mean(np.abs(ys - (sy * xs + iy)) < 8.))
        else:
            sy = float(np.clip(slope_init, -0.25, 0.15))
            iy = float(lh_med[1].item() - sy * lh_med[0].item())
            inlier_frac = 0.70

        # Unit vector pointing bridge -> nut along neck (+X) and perpendicular across strings
        n_len = math.hypot(1., sy)
        dir_u, dir_v = 1. / n_len, sy / n_len
        perp_u, perp_v = -dir_v, dir_u

        # Locate bright ivory nut ridge right along the calibrated fingerboard centerline (right of LH)
        nut_lo = int(min(width - 20, lh_med[0].item() + 0.04 * width))
        nut_hi = int(min(width - 14, lh_med[0].item() + 0.25 * width))
        nut_u = float(min(width - 40, lh_med[0].item() + 0.14 * width))
        if nut_hi - nut_lo > 16:
            best_nut_score = -1e9
            for cx in range(nut_lo, nut_hi):
                yc = int(round(sy * cx + iy))
                y0, y1 = max(2, yc - 14), min(height - 2, yc + 14)
                if y1 - y0 < 10:
                    continue
                col_mid = gray[y0:y1, cx].mean().item()
                col_l = gray[y0:y1, max(0, cx - 5) : max(1, cx - 2)].mean().item()
                col_r = gray[y0:y1, min(width - 2, cx + 3) : min(width, cx + 7)].mean().item()
                # Ivory nut is very bright (>150) cleanly separating dark ebony fretboard (left) & dark headstock (right)
                ridge = (col_mid - 0.5 * (col_l + col_r)) + 0.4 * max(0., col_mid - 140.)
                if col_mid > 135. and ridge > best_nut_score:
                    best_nut_score = ridge
                    nut_u = float(cx)
        nut_v = sy * nut_u + iy

        # Locate dark circular soundhole cavity along the neck line near RH (left of fretboard)
        sh_lo = max(20, int(rh_med[0].item() + 0.04 * width))
        sh_hi = min(int(nut_u - 150), int(rh_med[0].item() + 0.28 * width))
        sh_u = float(rh_med[0].item() + 0.12 * width)
        if sh_hi - sh_lo > 16:
            best_dark = 1e9
            for cx in range(sh_lo, sh_hi, 2):
                yc = int(round(sy * cx + iy))
                y0, y1 = max(2, yc - 16), min(height - 2, yc + 16)
                x0_s, x1_s = max(0, cx - 10), min(width, cx + 10)
                if y1 - y0 < 10:
                    continue
                val = gray[y0:y1, x0_s:x1_s].mean().item()
                if val < best_dark:
                    best_dark = val
                    sh_u = float(cx)
        sh_v = sy * sh_u + iy

        sh_to_nut_px = max(150., math.hypot(nut_u - sh_u, nut_v - sh_v))
        # Physical ratio: (NUT_X - SOUNDHOLE_X) / SCALE_LEN = 0.408 / 0.520 = 0.7846
        scale_len_px = sh_to_nut_px / ((NUT_X - SOUNDHOLE_X) / GUITAR_SCALE_LEN)
        bridge_u = nut_u - scale_len_px * dir_u
        bridge_v = nut_v - scale_len_px * dir_v

        fret_u = []
        fret_v = []
        for k in range(N_GUITAR_FRETS + 1):
            dist_frac = 1. - 2. ** (-k / 12.)
            d_px = scale_len_px * dist_frac
            fret_u.append(nut_u - d_px * dir_u)
            fret_v.append(nut_v - d_px * dir_v)

        hand_sep_ok = min(1., abs(lh_med[0].item() - rh_med[0].item()) / 140.)
        calib_score = min(0.99, 0.55 * inlier_frac + 0.45 * hand_sep_ok)
        return GuitarCalib(
            bridge_uv = (bridge_u, bridge_v),
            soundhole_uv = (sh_u, sh_v),
            soundhole_rad_px = scale_len_px * (0.044 / GUITAR_SCALE_LEN),
            nut_uv = (nut_u, nut_v),
            neck_angle_rad = math.atan2(dir_v, dir_u),
            scale_len_px = scale_len_px,
            fret_u_px = tensor(fret_u, dtype = torch.float32),
            fret_v_px = tensor(fret_v, dtype = torch.float32),
            string_perp_uv = (perp_u, perp_v),
            string_pitch_px = scale_len_px * (0.0115 / GUITAR_SCALE_LEN),
            calib_score = calib_score,
            crop_box = (0, 0, width, height)
        )

class GuitarAudioExtractor(SignalExtractor):
    """Extract polyphonic GuitarNoteEvents (single notes, double stops & 3-note chords) from real classical guitar audio."""
    modality = 'audio'
    onset_delta = 0.068
    min_chord_gap = 7                           # >= 140 ms between polyphonic chord attacks (captures crisp Baroque 8th notes)
    max_polyphony = 3                           # up to 3 simultaneous voices (bass + inner + melody)
    rise_thresh = 0.40
    peak_thresh = 0.58
    rel_chord_floor = 0.30                      # secondary chord voice must be >= 30% of primary attack strength
    harmonic_weights = ((12, 0.36), (19, 0.24), (24, 0.15))
    overtone_prune = ((12, 0.54), (19, 0.44), (24, 0.35))
    min_hold_steps = 10
    max_hold_steps = 40

    def __init__(self, calib = None, **overrides):
        self.calib = calib
        apply_overrides(self, overrides)

    def extract_guitar_notes(self, audio_wav, sr, lh_lm21_px, rh_lm21_px, calib, total_steps):
        audio_np = to_numpy(to_tensor(audio_wav))
        hop = int(round(sr * CTRL_DT))

        # 37-bin semitone CQT across full 3-octave guitar range E2 (40) .. E5 (76)
        cqt_37 = extract_cqt(audio_wav, sr, total_steps, GUITAR_MIDI_START, N_GUITAR_NOTES)

        # Gentle harmonic cleaning (attenuates string partials while preserving real Baroque octaves like B2+B3 & F#3+F#4)
        cqt_clean = cqt_37.clone()
        for shift, w_h in self.harmonic_weights:
            cqt_clean[shift:] = (cqt_clean[shift:] - w_h * cqt_37[:-shift]).clamp(min = 0.)

        # Combine broadband spectral onset flux + CQT positive flux for sensitive, clean Baroque pluck detection
        onset_env = librosa.onset.onset_strength(y = audio_np, sr = sr, hop_length = hop)[:total_steps]
        cqt_flux = to_numpy((cqt_clean[:, 1:] - cqt_clean[:, :-1]).clamp(min = 0.).sum(dim = 0))
        cqt_flux = np.pad(cqt_flux, (1, 0))[:total_steps]
        n_env = min(len(onset_env), len(cqt_flux))
        comb_env = (
            0.55 * (onset_env[:n_env] / (np.percentile(onset_env[:n_env], 95) + 1e-6))
            + 0.45 * (cqt_flux[:n_env] / (np.percentile(cqt_flux[:n_env], 95) + 1e-6))
        )
        raw_onsets = librosa.onset.onset_detect(
            onset_envelope = comb_env, sr = sr, hop_length = hop,
            backtrack = False, delta = self.onset_delta, wait = self.min_chord_gap,
            pre_max = 2, post_max = 2, pre_avg = 3, post_avg = 3
        )

        # Filter to clean onset beats separated by at least min_chord_gap and extract 1..3 polyphonic pitches per beat
        chord_beats = []
        last_t = -self.min_chord_gap - 1
        for raw_t in raw_onsets.tolist():
            t = int(raw_t)
            if t < 4 or t >= total_steps - 6 or (t - last_t) < self.min_chord_gap:
                continue

            # Fine-align onset by +/- 1 frame (20 ms) to peak positive CQT attack rise
            best_t, best_r = t, -1.0
            for cand_t in range(max(4, t - 1), min(total_steps - 6, t + 2)):
                p_c = cqt_clean[:, cand_t : min(total_steps, cand_t + 3)].mean(dim = 1)
                pr_c = cqt_clean[:, max(0, cand_t - 3) : cand_t].mean(dim = 1)
                val = (p_c - 0.62 * pr_c).clamp(min = 0.).max().item()
                if val > best_r:
                    best_r, best_t = val, cand_t
            t = best_t
            if (t - last_t) < self.min_chord_gap:
                continue

            post = cqt_clean[:, t : min(total_steps, t + 4)].mean(dim = 1)
            pre = cqt_clean[:, max(0, t - 3) : t].mean(dim = 1)
            rise = (post - 0.62 * pre).clamp(min = 0.)

            # Local spectral maxima in pitch
            pks = []
            for k in range(N_GUITAR_NOTES):
                v = rise[k].item()
                pk = post[k].item()
                if v < self.rise_thresh or pk < self.peak_thresh:
                    continue
                l_v = rise[k - 1].item() if k > 0 else 0.
                r_v = rise[k + 1].item() if k + 1 < N_GUITAR_NOTES else 0.
                if v >= l_v and v >= r_v:
                    pks.append((v, pk, k))
            if not pks:
                continue

            pks.sort(reverse = True)
            top_v = pks[0][0]

            # Prune residual overtone ghosts (+12, +19, +24) unless truly strong as an independent chord voice
            kept = []
            for v, pk, k in pks:
                if v < top_v * self.rel_chord_floor:
                    continue
                is_ghost = False
                for shift, ratio in self.overtone_prune:
                    if any((k - k0) == shift and v < v0 * ratio for v0, _, k0 in kept):
                        is_ghost = True
                        break
                if is_ghost:
                    continue
                # Avoid adjacent semitone spectral leakage from the exact same string attack
                if any(abs(k - k0) == 1 and v < v0 * 0.65 for v0, _, k0 in kept):
                    continue
                kept.append((v, pk, k))
                if len(kept) >= self.max_polyphony:
                    break

            if kept:
                midis = tuple(sorted(GUITAR_MIDI_START + k for _, _, k in kept))
                chord_beats.append((t, midis))
                last_t = t

        # Solve globally optimal ergonomic 6-string fretboard voicings via Viterbi DP
        voicings = solve_piece_voicings([midis for _, midis in chord_beats])

        events = []
        for c_id, ((onset, _), voicing) in enumerate(zip(chord_beats, voicings)):
            _, sf_pairs, lh_fingers, rh_fingers, _ = voicing
            next_onset = chord_beats[c_id + 1][0] if (c_id + 1) < len(chord_beats) else min(total_steps, onset + 22)
            gap = max(self.min_hold_steps, next_onset - onset)
            # Sustain cleanly until next chord; bass voices ring slightly longer like authentic Baroque guitar
            c_size = len(sf_pairs)
            for (s_idx, fret_k), lh_f, rh_f in zip(sf_pairs, lh_fingers, rh_fingers):
                midi = GUITAR_STRING_OPEN_MIDI[s_idx] + fret_k
                note_idx = midi - GUITAR_MIDI_START
                if not (0 <= note_idx < N_GUITAR_NOTES):
                    continue
                max_h = self.max_hold_steps if s_idx < 3 else 28
                base_hold = min(max_h, max(self.min_hold_steps, gap))
                hold = min(total_steps - onset, base_hold)
                end_step = min(total_steps, max(onset + hold, next_onset))
                events.append(GuitarNoteEvent(
                    note_idx = note_idx,
                    note_name = GUITAR_NOTE_NAMES[note_idx],
                    string_idx = s_idx,
                    fret = fret_k,
                    lh_finger = lh_f,
                    rh_finger = rh_f,
                    chord_id = c_id,
                    chord_size = c_size,
                    start_step = onset,
                    hold_steps = hold,
                    end_step = end_step,
                    hand = 0 if s_idx < 3 else 1,
                    finger_hint = lh_f if lh_f > 0 else rh_f
                ))

        events.sort(key = lambda ev: (ev.start_step, ev.string_idx, ev.note_idx))
        return events, cqt_37

    def extract(self, frames_rgb, lh_lm21_px, rh_lm21_px, **raw_signals):
        calib = self.calib if exists(self.calib) else GuitarDetector().detect(frames_rgb, lh_lm21_px, rh_lm21_px)
        audio_wav = to_tensor(raw_signals['audio_wav'])
        sr = raw_signals.get('sr', DEFAULT_SAMPLE_RATE)
        events, cqt_37 = self.extract_guitar_notes(
            audio_wav, sr, lh_lm21_px, rh_lm21_px, calib, len(frames_rgb)
        )
        return dict(
            events = events,
            cqt_real_37 = cqt_37,
            calib = calib,
            audio_wav = audio_wav,
            sr = sr,
            wav_path = raw_signals.get('wav_path')
        )

def group_guitar_chords(events):
    """Group GuitarNoteEvents by chord_id into chronologically ordered (start_step, list[GuitarNoteEvent])."""
    groups: dict[int, list[GuitarNoteEvent]] = dict()
    for ev in events:
        groups.setdefault(ev.chord_id, []).append(ev)
    chords = [(min(e.start_step for e in evs), sorted(evs, key = lambda e: e.string_idx)) for evs in groups.values()]
    chords.sort(key = lambda item: item[0])
    return chords

class GuitarHandRetargeter:
    """Retarget polyphonic classical guitar chords onto bimanual Shadow Hands with LH-before-RH lead & crisp p-i-m-a plucks."""
    lh_lead_steps = 5                           # LH seats multi-finger chord 100 ms before RH plucks (clean legato sustain)
    lh_lift_steps = 2                           # brief 40 ms classical close-hover lift on non-shared chord shifts
    pluck_pulse_steps = 5                       # crisp 100 ms finger-only p-i-m-a pluck stroke (absorbs latency + weak tendons)
    rh_pre_hover_steps = 3                      # RH aligns directly above target strings before plucking
    lh_wrist_sigma = 0.20
    rh_wrist_sigma = 0.12

    def __init__(self, ik = None, **overrides):
        self.ik = default(ik, GuitarHandIK())
        apply_overrides(self, overrides)

    def retarget(self, events, total_steps):
        model = build_guitar_model()
        layout = guitar_layout()
        chords = group_guitar_chords(events)

        lh_cache = dict()
        lh_lift_cache = dict()
        rh_pluck_cache = dict()
        rh_hover_cache = dict()

        for _, c_evs in chords:
            lh_key = tuple((e.string_idx, e.fret, e.lh_finger) for e in c_evs if e.fret > 0)
            rh_key = tuple((e.string_idx, e.rh_finger) for e in c_evs)
            if lh_key not in lh_cache:
                lh_p = self.ik.solve_left_chord(lh_key, model = model, layout = layout, settle_verify = True)
                lh_cache[lh_key] = lh_p
                # Classical guitarist close-hover lift: keep J2 string-arch intact, lift only tz+7mm & J3-0.24 (5x faster settling)
                lh_up = lh_p.clone()
                lh_up[2] = min(GUITAR_ACT_HIGH_LH[2].item(), lh_p[2].item() + 0.007)
                lh_up[10:14] = (lh_p[10:14] - 0.24).clamp(min = 0.10)
                lh_lift_cache[lh_key] = lh_up
            if rh_key not in rh_pluck_cache:
                rh_p = self.ik.solve_right_pluck(rh_key, model = model, layout = layout, settle_verify = True, hover = False)
                rh_pluck_cache[rh_key] = rh_p
                # Keep RH wrist height CONSTANT & hover ~12 mm relative above target strings (3x faster p-i-m-a plunge, zero E2 swipe)
                hov = rh_p.clone()
                hov[9] = max(0.20, rh_p[9].item() - 0.26)
                hov[10:14] = (rh_p[10:14] - 0.28).clamp(min = 0.14)
                rh_hover_cache[rh_key] = hov

        first_lh_key = tuple((e.string_idx, e.fret, e.lh_finger) for e in chords[0][1] if e.fret > 0) if chords else ()
        first_rh_key = tuple((e.string_idx, e.rh_finger) for e in chords[0][1]) if chords else ()
        init_lh = lh_cache[first_lh_key] if chords else GUITAR_NEUTRAL_LH
        init_rh = rh_hover_cache[first_rh_key] if chords else GUITAR_NEUTRAL_RH
        traj_lh = repeat(init_lh, 'a -> t a', t = total_steps).clone()
        traj_rh = repeat(init_rh, 'a -> t a', t = total_steps).clone()

        prev_p_end = 0
        for c_i, (onset, c_evs) in enumerate(chords):
            lh_key = tuple((e.string_idx, e.fret, e.lh_finger) for e in c_evs if e.fret > 0)
            rh_key = tuple((e.string_idx, e.rh_finger) for e in c_evs)
            lh_pose = lh_cache[lh_key]
            rh_pluck = rh_pluck_cache[rh_key]
            rh_hover = rh_hover_cache[rh_key]

            prev_onset = chords[c_i - 1][0] if c_i > 0 else 0
            next_onset = chords[c_i + 1][0] if (c_i + 1) < len(chords) else total_steps
            prev_lh_key = tuple((e.string_idx, e.fret, e.lh_finger) for e in chords[c_i - 1][1] if e.fret > 0) if c_i > 0 else lh_key

            # LH leads RH by lh_lead_steps (100 ms), never colliding with previous chord's RH pluck pulse
            lh_floor = max(prev_onset + 3, prev_p_end) if c_i > 0 else 0
            lh_start = max(lh_floor, onset - self.lh_lead_steps)
            need_lift = (
                c_i > 0
                and bool(lh_key)
                and not set(lh_key).issubset(set(prev_lh_key))
                and (lh_start - lh_floor) >= self.lh_lift_steps
            )
            if need_lift:
                lift_s = max(lh_floor, lh_start - self.lh_lift_steps)
                traj_lh[lift_s:lh_start] = lh_lift_cache[lh_key]

            # RH hovers cleanly over target strings (constant tz), executes crisp finger pluck, then lifts
            p_start = max(0, onset - 1)
            p_lim = (next_onset - 3) if (c_i + 1) < len(chords) else total_steps
            p_end = min(total_steps, max(p_start + 3, min(p_lim, p_start + self.pluck_pulse_steps)))
            lh_end = min(total_steps, max(p_end, next_onset - self.lh_lead_steps))
            if lh_end > lh_start:
                traj_lh[lh_start:lh_end] = lh_pose

            hov_start = max(prev_p_end, p_start - self.rh_pre_hover_steps)
            if p_start > hov_start:
                traj_rh[hov_start:p_start] = rh_hover
            if p_end > p_start:
                traj_rh[p_start:p_end] = rh_pluck
            prev_p_end = p_end
            next_p_start = max(p_end, next_onset - 1) if (c_i + 1) < len(chords) else total_steps
            if next_p_start > p_end:
                if (c_i + 1) < len(chords):
                    nxt_rh_key = tuple((e.string_idx, e.rh_finger) for e in chords[c_i + 1][1])
                    nxt_hover = rh_hover_cache[nxt_rh_key]
                    mid_t = min(next_p_start, p_end + 2)
                    traj_rh[p_end:mid_t] = rh_hover
                    if next_p_start > mid_t:
                        traj_rh[mid_t:next_p_start] = nxt_hover
                else:
                    traj_rh[p_end:next_p_start] = rh_hover

        # Very light wrist smoothing (preserve razor-sharp LH chord snaps & RH p-i-m-a pluck impulses)
        traj_lh[:, :3] = gaussian_smooth_1d(traj_lh[:, :3], sigma = self.lh_wrist_sigma, dim = 0)
        traj_rh[:, :3] = gaussian_smooth_1d(traj_rh[:, :3], sigma = self.rh_wrist_sigma, dim = 0)
        return cat((traj_lh, traj_rh), dim = -1).clamp(GUITAR_ACT_LOW, GUITAR_ACT_HIGH)

def run_guitar_human2sim(
    data_dir = 'data',
    start_sec = 4.5,
    duration_sec = 28.4,
    use_cache = True,
    video_path = None,
    audio_path = None
):
    if exists(video_path) and exists(audio_path):
        mp4_path, wav_path = Path(video_path), Path(audio_path)
    else:
        mp4_path, wav_path = ensure_guitar_clip(data_dir, start_sec = start_sec, duration_sec = duration_sec)
    frames_rgb = load_video_frames(mp4_path)
    audio_np, sr = librosa.load(str(wav_path), sr = DEFAULT_SAMPLE_RATE, mono = True)

    tag = f'{mp4_path.stem}_{int(round(start_sec * 10))}_{int(duration_sec)}s' if exists(video_path) else f'{int(round(start_sec * 10))}_{int(duration_sec)}s'
    cache_path = Path(data_dir) / f'real_guitar_mp_cache_{tag}.npz'
    mp_out = None
    if use_cache and cache_path.exists():
        cached = np.load(cache_path)
        if cached['lh_lm21_px'].shape[0] == len(frames_rgb):
            mp_out = {k: to_tensor(cached[k]) for k in cached.files}

    if not exists(mp_out):
        mp_out = GuitarBimanualHandTracker(data_dir = data_dir).track(frames_rgb)
        if use_cache:
            np.savez_compressed(cache_path, **{k: to_numpy(v) for k, v in mp_out.items()})

    calib = GuitarDetector().detect(frames_rgb, mp_out['lh_lm21_px'], mp_out['rh_lm21_px'])
    extracted = GuitarAudioExtractor(calib = calib).extract(
        frames_rgb, mp_out['lh_lm21_px'], mp_out['rh_lm21_px'],
        audio_wav = to_tensor(audio_np), sr = sr, wav_path = wav_path
    )
    events = extracted.pop('events')
    layout = guitar_layout()
    a_retarget = GuitarHandRetargeter().retarget(events, len(frames_rgb))

    return GuitarCapture(
        frames_rgb = frames_rgb,
        lh_lm21_px = mp_out['lh_lm21_px'],
        rh_lm21_px = mp_out['rh_lm21_px'],
        lh_det_rate = mp_out['lh_det_rate'][0].item(),
        rh_det_rate = mp_out['rh_det_rate'][0].item(),
        calib = calib,
        extracted_events = events,
        a_retarget = a_retarget,
        fret_stop_world = layout['fret_stop_world'],
        pluck_world = layout['pluck_world'],
        signals = dict(audio = extracted)
    )

# strictly causal classical guitar physics extractor, polyphonic Helmholtz plucked-string synth & pure-audio judge

_GUITAR_KIN_CACHE: dict[str, GuitarKinematics] = dict()

def _get_guitar_kin():
    if 'kin' not in _GUITAR_KIN_CACHE:
        _GUITAR_KIN_CACHE['kin'] = GuitarKinematics(build_guitar_model())
    return _GUITAR_KIN_CACHE['kin']

def extract_guitar_physical_state(qpos_seq, guitar_params = None):
    """
    Strictly causal physical classical guitar state extractor from MuJoCo qpos (T, 52):
    - [0:6]  q_fret  + LH 3-D fingertip FK -> discrete fret (0..12), fret buzz [0..1] & LH accidental muting.
    - [6:12] q_pluck + RH 3-D fingertip FK -> velocity-gated p-i-m-a pluck impulses, sul ponticello/tasto beta,
                                              natural nylon ring-out & physical RH resting-finger damping.
    - Zero future lookahead: modifying qpos[t >= k] never alters phys_state[:k] or any pluck[:k].
    """
    qpos = to_tensor(qpos_seq)
    total_steps = size(qpos, '[t] d')
    q_fret = qpos[:, :N_GUITAR_STRINGS]
    q_pluck = qpos[:, N_GUITAR_STRINGS : N_GUITAR_DOFS]
    q_hand = qpos[:, GUITAR_HAND_DOF_START : GUITAR_HAND_DOF_START + N_HAND_DOFS]

    kin = _get_guitar_kin()
    with torch.no_grad():
        tips_world = kin(q_hand)                # (T, 2, 5, 3)

    p = default(guitar_params, GuitarPhysicsParams())
    # Transform fingertips into guitar_frame local coordinates (handling hidden pose shift & yaw)
    tips_loc = world_to_frame_points(
        tips_world, p.guitar_dx, p.guitar_dy, p.guitar_dz, p.guitar_yaw, origin = GUITAR_FRAME_POS
    )
    lh_tips = tips_loc[:, 0, 1:5, :].numpy()    # (T, 4, 3) FF..LF in guitar_frame
    rh_tips = tips_loc[:, 1, :, :].numpy()      # (T, 5, 3) p,i,m,a,c in guitar_frame
    qf_np = q_fret.numpy()
    qp_np = q_pluck.numpy()

    # Per-string natural nylon decay factors per 20 ms control step (bass E2 ~1.65s, treble E4 ~0.82s)
    decay_per_step = tuple(math.exp(-CTRL_DT / tau) for tau in (1.65, 1.50, 1.32, 1.15, 0.98, 0.82))

    fret_arr = np.zeros((total_steps, N_GUITAR_STRINGS), dtype = np.int64)
    midi_arr = np.zeros((total_steps, N_GUITAR_STRINGS), dtype = np.int64)
    buzz_arr = np.zeros((total_steps, N_GUITAR_STRINGS), dtype = np.float32)
    ring_env = np.zeros((total_steps, N_GUITAR_STRINGS), dtype = np.float32)
    ring_midi_arr = np.zeros((total_steps, N_GUITAR_STRINGS), dtype = np.int64)
    ring_buzz_arr = np.zeros((total_steps, N_GUITAR_STRINGS), dtype = np.float32)
    pluck_impulses = []                         # list of dicts: (step, string_idx, midi, amp, beta, buzz)

    # Strictly causal per-string physical state registers
    armed = [True] * N_GUITAR_STRINGS
    last_pluck_t = [-10] * N_GUITAR_STRINGS
    contact_hold = [0] * N_GUITAR_STRINGS
    energy = [0.0] * N_GUITAR_STRINGS
    cur_ring_midi = list(GUITAR_STRING_OPEN_MIDI)
    cur_ring_fret = [0] * N_GUITAR_STRINGS
    cur_ring_buzz = [0.0] * N_GUITAR_STRINGS

    for t in range(total_steps):
        for s in range(N_GUITAR_STRINGS):
            sy = GUITAR_STRING_Y[s]
            qf_s = float(qf_np[t, s])
            qp_s = float(qp_np[t, s])
            qp_prev = float(qp_np[t - 1, s]) if t > 0 else 0.0
            dq_pluck = max(0.0, (qp_s - qp_prev) / CTRL_DT)

            # 1. Left-hand physical fretting, fret-zone buzz & accidental muting
            lh_muted = False
            if qf_s >= FRET_STOP_THRESH:
                # Find LH fingertips physically contacting string s (exact 2-D capsule-sphere radial check prevents neighbor bleed)
                cands = []
                sz_cur = STRING_Z - qf_s
                rad_lim = FRET_COL_RAD + LH_TIP_RAD + 0.0008
                for f_i in range(4):
                    fx, fy, fz = lh_tips[t, f_i]
                    if math.hypot(fy - sy, fz - sz_cur) <= rad_lim:
                        cands.append((fx, abs(fy - sy)))
                if not cands:
                    # Fallback to closest LH fingertip radially when contact rail is physically deflected
                    best_f = min(range(4), key = lambda f_i: math.hypot(lh_tips[t, f_i, 1] - sy, lh_tips[t, f_i, 2] - sz_cur))
                    cands.append((lh_tips[t, best_f, 0], abs(lh_tips[t, best_f, 1] - sy)))
                stop_x = min(c[0] for c in cands)
                fret_k, buzz_k = x_local_to_fret_and_buzz(stop_x, qf_s)
                if qf_s > FRET_OVERPRESS_THRESH:
                    buzz_k = max(buzz_k, min(1.0, (qf_s - FRET_OVERPRESS_THRESH) / 0.0030))
                midi_s = GUITAR_STRING_OPEN_MIDI[s] + fret_k
            elif qf_s >= FRET_MUTE_LO:
                # Partial half-press / accidental fingertip graze -> physical string mute & buzz
                lh_muted = True
                fret_k = 0
                buzz_k = 0.80
                midi_s = GUITAR_STRING_OPEN_MIDI[s]
            else:
                fret_k = 0
                buzz_k = 0.0
                midi_s = GUITAR_STRING_OPEN_MIDI[s]

            fret_arr[t, s] = fret_k
            midi_arr[t, s] = midi_s
            buzz_arr[t, s] = buzz_k

            # 2. Right-hand velocity-gated p-i-m-a pluck trigger & resting-finger damping
            if qp_s <= PLUCK_RELEASE:
                armed[s] = True
                contact_hold[s] = 0
            elif qp_s >= PLUCK_MUTE_THRESH:
                contact_hold[s] += 1

            # Check if a fresh crisp pluck fires on string s
            plucked_now = False
            if armed[s] and qp_s >= PLUCK_THRESH and (t - last_pluck_t[s]) >= 3:
                # Peak upward velocity over last 2 steps (strictly causal: uses only t-2..t)
                dq_2 = max(0.0, (qp_s - float(qp_np[max(0, t - 2), s])) / (2. * CTRL_DT)) if t >= 2 else dq_pluck
                v_strike = max(dq_pluck, dq_2)
                if v_strike >= PLUCK_VEL_MIN:
                    armed[s] = False
                    last_pluck_t[s] = t
                    contact_hold[s] = 1
                    plucked_now = True

                    # Pluck point along vibrating length -> Helmholtz beta (sul ponticello vs sul tasto)
                    rh_cands = [
                        (abs(rh_tips[t, f_i, 1] - sy), rh_tips[t, f_i, 0])
                        for f_i in range(N_FINGERS)
                    ]
                    pluck_x = min(rh_cands)[1]
                    vib_len = max(0.20, fret_wire_x_local(fret_k) - BRIDGE_X)
                    beta = max(0.08, min(0.38, (pluck_x - BRIDGE_X) / vib_len))

                    vel_frac = min(1.0, max(0.0, (v_strike - PLUCK_VEL_MIN) / 0.20))
                    amp = 0.58 + 0.42 * (vel_frac ** 0.65)
                    if lh_muted:
                        # Plucking a half-pressed/accidentally muted string produces a dead muffled thud
                        amp *= 0.18
                        buzz_k = 0.90
                    elif buzz_k > 0.35:
                        amp *= max(0.45, 1.0 - 0.45 * buzz_k)

                    energy[s] = amp
                    cur_ring_midi[s] = midi_s
                    cur_ring_fret[s] = fret_k
                    cur_ring_buzz[s] = buzz_k
                    pluck_impulses.append(dict(
                        step = t,
                        string_idx = s,
                        midi = midi_s,
                        fret = fret_k,
                        amp = amp,
                        beta = beta,
                        buzz = buzz_k,
                        lh_muted = lh_muted
                    ))

            # 3. Natural nylon decay + causal physical damping (RH resting finger, LH mute, or early fret lift)
            if not plucked_now and energy[s] > 1e-4:
                energy[s] *= decay_per_step[s]
                # RH resting finger lingers > 4 steps (80ms) or touches ringing string gently -> damps string
                if contact_hold[s] >= 5 or (armed[s] and qp_s >= PLUCK_MUTE_THRESH and dq_pluck < PLUCK_VEL_MIN):
                    energy[s] *= 0.32
                # LH accidentally grazes string -> physical muting
                if lh_muted:
                    energy[s] *= 0.28
                # LH lifts/changes fret on a ringing fretted string -> smooth natural finger-lift decay (70 ms release)
                if cur_ring_fret[s] > 0 and fret_k != cur_ring_fret[s]:
                    energy[s] *= 0.52
                if energy[s] < 0.015:
                    energy[s] = 0.0

            ring_env[t, s] = energy[s]
            ring_midi_arr[t, s] = cur_ring_midi[s]
            ring_buzz_arr[t, s] = cur_ring_buzz[s]

    return dict(
        q_fret = q_fret,
        q_pluck = q_pluck,
        fret = to_tensor(fret_arr, dtype = torch.long),
        midi = to_tensor(midi_arr, dtype = torch.long),
        buzz = to_tensor(buzz_arr, dtype = torch.float32),
        ring_env = to_tensor(ring_env, dtype = torch.float32),
        ring_midi = to_tensor(ring_midi_arr, dtype = torch.long),
        ring_buzz = to_tensor(ring_buzz_arr, dtype = torch.float32),
        plucks = pluck_impulses
    )

def extract_guitar_note_events_from_state(phys_state, max_buzz = 0.45, min_amp = 0.35):
    """Extract clean sounded discrete (onset_step, note_idx) events strictly from causal physical guitar state."""
    onsets = []
    for plk in phys_state['plucks']:
        if plk['lh_muted'] or plk['buzz'] > max_buzz or plk['amp'] < min_amp:
            continue
        note_idx = int(plk['midi']) - GUITAR_MIDI_START
        if 0 <= note_idx < N_GUITAR_NOTES:
            onsets.append((int(plk['step']), note_idx))
    return sorted(onsets)

def evaluate_guitar_performance(qpos_seq, events, guitar_params = None, onset_tol_steps = 6):
    """Score polyphonic classical guitar rollout physically from MuJoCo fretting, plucking & fret-buzz."""
    phys = extract_guitar_physical_state(qpos_seq, guitar_params = guitar_params)
    return match_onsets(extract_guitar_note_events_from_state(phys), events, onset_tol_steps = onset_tol_steps), phys

class GuitarSynthesizer:
    """
    Physics-driven polyphonic concert nylon-string classical guitar synthesizer:
    - 12-harmonic Helmholtz plucked-string modal synthesis sin(h * pi * beta) / h^1.48 with nylon dispersion
      inharmonicity, initial pluck pitch-settle bloom, and dual-polarization acoustic beating.
    - Cedar/spruce soundboard body formants (A0=98Hz, T1=196Hz, T2=385Hz, T3=760Hz) + warm wooden tap transient
      + causal studio cedar-box & concert-room early reflections (strictly zero when silent).
    - Real-time causal string damping envelope + metallic fret-buzz rattle when LH under-presses or misses fret zone.
    """
    sample_rate = DEFAULT_SAMPLE_RATE
    ctrl_dt = CTRL_DT
    n_harmonics = 12
    # Concert classical guitar cedar soundboard & Helmholtz cavity formants: (center_hz, bandwidth_hz, gain)
    body_formants = (
        (98., 35., 0.42),
        (196., 65., 0.45),
        (410., 130., 0.72),
        (820., 260., 0.55),
        (1550., 500., 0.24)
    )
    str_voicing = (0.82, 0.88, 0.96, 1.12, 1.24, 1.40)     # singing concert treble melody over warm bass
    tau_base = (1.65, 1.50, 1.32, 1.15, 0.98, 0.82)
    tau_attack = 0.0032                         # crisp 3.2 ms classical fingernail/flesh pluck transient
    note_gain = 0.24
    buzz_gain = 0.95
    room_wet = 0.15                             # subtle causal cedar-box & studio early reflections
    norm_floor = 0.85
    norm_gain = 0.88
    eps = 1e-6

    def __init__(self, sample_rate = DEFAULT_SAMPLE_RATE, ctrl_dt = CTRL_DT, **overrides):
        self.sample_rate = sample_rate
        self.ctrl_dt = ctrl_dt
        apply_overrides(self, overrides)

    def _body_gain(self, hz):
        g = 0.42
        for f0, bw, amp in self.body_formants:
            g += amp / (1. + ((hz - f0) / bw) ** 2)
        return g

    def synthesize_from_state(self, phys_state, out_path = None):
        ring_env = to_tensor(phys_state['ring_env']).double()
        plucks = phys_state['plucks']
        num_steps = size(ring_env, '[t] s')
        hop = int(round(self.ctrl_dt * self.sample_rate))
        num_samples = num_steps * hop
        audio = np.zeros(num_samples, dtype = np.float64)

        if not plucks:
            out = zeros(num_samples, dtype = torch.float32)
            if exists(out_path):
                write_wav(out, out_path, sample_rate = self.sample_rate)
            return out

        rng = np.random.default_rng(2028)
        by_str: list[list[dict[str, Any]]] = [[] for _ in range(N_GUITAR_STRINGS)]
        for plk in plucks:
            by_str[int(plk['string_idx'])].append(plk)

        for s_idx, s_plucks in enumerate(by_str):
            s_plucks.sort(key = lambda p: p['step'])
            env_col = ring_env[:, s_idx].numpy()
            b_inharm = 1.6e-5 if s_idx < 3 else 2.8e-5
            str_gain = self.note_gain * self.str_voicing[s_idx]
            for idx_p, plk in enumerate(s_plucks):
                t0 = int(plk['step'])
                t_next = int(s_plucks[idx_p + 1]['step']) if (idx_p + 1) < len(s_plucks) else num_steps
                t1 = t0 + 1
                while t1 < t_next and env_col[t1] > 0.015:
                    t1 += 1
                t1 = min(t_next, max(t0 + 2, t1 + 3))
                s0 = t0 * hop
                s1 = min(num_samples, t1 * hop)
                n_s = s1 - s0
                if n_s <= 8:
                    continue

                f0 = midi_to_hz(int(plk['midi']))
                beta = float(plk['beta'])
                amp = float(plk['amp'])
                buzz = float(plk['buzz'])
                times = np.arange(n_s, dtype = np.float64) / self.sample_rate

                # Interpolate causal MuJoCo damping envelope onto audio samples
                env_steps = np.maximum(0., env_col[t0:t1])
                peak_e = max(self.eps, float(env_steps[0]))
                rel_env_ctrl = np.clip(env_steps / peak_e, 0., 1.2)
                if len(rel_env_ctrl) >= 2:
                    t_grid = np.linspace(0., float(len(rel_env_ctrl) - 1), n_s, dtype = np.float64)
                    i0 = np.clip(t_grid.astype(np.int64), 0, len(rel_env_ctrl) - 2)
                    frac = t_grid - i0
                    damp_env = rel_env_ctrl[i0] * (1. - frac) + rel_env_ctrl[i0 + 1] * frac
                else:
                    damp_env = np.full(n_s, float(rel_env_ctrl[0]), dtype = np.float64)

                atk_env = 1. - np.exp(-times / self.tau_attack)
                if idx_p + 1 < len(s_plucks) and n_s > 440:
                    fade_n = min(440, n_s // 3)
                    damp_env[-fade_n:] *= np.linspace(1., 0., fade_n)

                # Modal nylon synthesis with stiffness inharmonicity, pluck tension settle & dual-polarization bloom
                wave = np.zeros(n_s, dtype = np.float64)
                phase_stretch = 2. * math.pi * f0 * (times + 0.0014 * 0.015 * (1. - np.exp(-times / 0.015)))
                for h in range(1, self.n_harmonics + 1):
                    hf = f0 * h * math.sqrt(1. + b_inharm * h * h)
                    if hf >= 0.42 * self.sample_rate:
                        break
                    helm = abs(math.sin(h * math.pi * beta)) / (h ** 1.62)
                    w_h = (0.48 if h == 1 else (0.04 if h == 2 else 0.02 / h)) + 0.85 * helm
                    w_h *= self._body_gain(hf)
                    tau_h = self.tau_base[s_idx] / (1. + 0.52 * ((h - 1) ** 1.70))
                    det = 1.0 + (0.00045 if (h % 2 == 0) else -0.00038)
                    env_h = 0.68 * np.exp(-times / tau_h) + 0.32 * np.exp(-times / (0.28 * tau_h))
                    phi0 = rng.uniform(0., 2. * math.pi)
                    h_phase = (hf / f0) * phase_stretch + phi0
                    wave += w_h * env_h * (0.76 * np.sin(h_phase) + 0.24 * np.sin(det * h_phase + 0.6))

                # Warm cedar soundboard tap + soft low-passed flesh/nail pluck brush
                thump = 0.14 * np.exp(-times / 0.013) * np.sin(2. * math.pi * (145. + 35. * s_idx) * times)
                noise = rng.standard_normal(n_s)
                brush = np.convolve(noise * np.exp(-times / 0.0042), np.array([0.2, 0.3, 0.3, 0.2]), mode = 'same')
                pluck_tr = thump + 0.08 * brush

                if buzz > 0.05:
                    # Metallic fretwire buzz: amplitude-modulated broadband rattle synced at 2*f0 + tonal collapse
                    omega0 = 2. * math.pi * f0 * times
                    rattle = (0.5 + 0.5 * np.sin(2. * omega0)) * (
                        0.55 * np.sin(2. * math.pi * 2350. * times + 2.2 * noise) + 0.65 * noise
                    )
                    tonal_keep = max(0.08, 1.0 - 0.88 * buzz)
                    sig = tonal_keep * wave + buzz * self.buzz_gain * rattle * np.exp(-times / 0.18)
                else:
                    sig = wave

                audio[s0:s1] += str_gain * amp * atk_env * damp_env * (sig + pluck_tr)

        # Causal cedar-box & studio room early reflections (zero lookahead, zero output when silent)
        if self.room_wet > 0. and num_samples > 64:
            ir_len = min(num_samples, int(0.18 * self.sample_rate))
            ir_t = np.arange(ir_len, dtype = np.float64) / self.sample_rate
            ir = np.zeros(ir_len, dtype = np.float64)
            ir[0] = 1.0
            for d_ms, g_r in ((7.5, 0.14), (14.2, 0.11), (23.8, 0.08), (37.0, 0.06), (54.5, 0.04)):
                di = int(d_ms * 1e-3 * self.sample_rate)
                if di < ir_len:
                    ir[di] += g_r
            diff = rng.standard_normal(ir_len) * np.exp(-ir_t / 0.065)
            diff = np.convolve(diff, np.ones(11) / 11., mode = 'same')
            ir += 0.014 * diff
            ir[0] = 1.0
            n_fft = 1 << (num_samples + ir_len - 1).bit_length()
            wet = np.fft.irfft(np.fft.rfft(audio, n = n_fft) * np.fft.rfft(ir, n = n_fft), n = n_fft)[:num_samples]
            audio = (1. - self.room_wet) * audio + self.room_wet * wet

        peak = float(np.abs(audio).max())
        if peak > self.eps:
            audio = np.tanh(1.10 * audio / max(peak, self.norm_floor)) * self.norm_gain

        out = torch.from_numpy(audio.astype(np.float32))
        if exists(out_path):
            write_wav(out, out_path, sample_rate = self.sample_rate)
        return out

    def synthesize(self, qpos_seq, guitar_params = None, out_path = None):
        phys = extract_guitar_physical_state(qpos_seq, guitar_params = guitar_params)
        return self.synthesize_from_state(phys, out_path = out_path)

    def synthesize_ideal_events(self, events, total_steps, out_path = None):
        """Synthesize an ideal polyphonic ceiling reference directly from target GuitarNoteEvents."""
        ring_env = zeros((total_steps, N_GUITAR_STRINGS))
        plucks = []
        decay_per_step = tuple(math.exp(-CTRL_DT / tau) for tau in self.tau_base)
        by_str: list[list[GuitarNoteEvent]] = [[] for _ in range(N_GUITAR_STRINGS)]
        for ev in events:
            by_str[ev.string_idx].append(ev)
        for s_idx, s_evs in enumerate(by_str):
            s_evs.sort(key = lambda e: e.start_step)
            for idx_e, ev in enumerate(s_evs):
                t0 = ev.start_step
                t_next = s_evs[idx_e + 1].start_step if (idx_e + 1) < len(s_evs) else total_steps
                t1 = min(t_next, min(total_steps, t0 + max(ev.hold_steps, 40)))
                if t1 <= t0:
                    continue
                e_cur = 0.88
                for t in range(t0, t1):
                    ring_env[t, s_idx] = e_cur
                    e_cur *= decay_per_step[s_idx]
                plucks.append(dict(
                    step = t0,
                    string_idx = s_idx,
                    midi = GUITAR_MIDI_START + ev.note_idx,
                    fret = ev.fret,
                    amp = 0.88,
                    beta = 0.19 if s_idx < 3 else 0.22,
                    buzz = 0.0,
                    lh_muted = False
                ))
        return self.synthesize_from_state(dict(ring_env = ring_env, plucks = plucks), out_path = out_path)

class GuitarTranscriber(CQTTranscriber):
    """Pure-audio polyphonic CQT classical guitar transcriber tuned for concert nylon-string harmonics."""
    harmonic_weights = ((12, 0.40), (19, 0.21), (24, 0.11))
    attack_thresh = staticmethod(lambda midi: 0.14 if midi <= 52 else 0.25)
    peak_thresh = 0.48
    min_gap = 5
    post_win = 4
    tail_margin = 2
    neighbor_ratio = 0.44
    check_intonation = True
    intonation_center_ratio = 0.73
    prune_overtone_shifts = (12, 19, 24)
    overtone_fund_ratio = 2.40
    return_cents = True

    def transcribe(self, audio_robot, sr, total_steps, n_bins = N_GUITAR_NOTES, midi_base = GUITAR_MIDI_START):
        return super().transcribe(audio_robot, sr, total_steps, n_bins = n_bins, midi_base = midi_base)

    def __call__(self, audio_robot, sr, total_steps, n_bins = N_GUITAR_NOTES, midi_base = GUITAR_MIDI_START):
        return self.transcribe(audio_robot, sr, total_steps, n_bins = n_bins, midi_base = midi_base)

class GuitarAudioJudge(AudioReconstructionJudge):
    """Pure-audio SignalJudge for Shadow Hands Classical Guitar (never peeks at joint angles or ground truth)."""

    def __init__(
        self,
        cqt_real_ref,
        audio_human_ref,
        target_events,
        sr = DEFAULT_SAMPLE_RATE,
        onset_tol_steps = 6,
        transcriber = None,
        synthesizer = None,
        **overrides
    ):
        synth = default(synthesizer, GuitarSynthesizer(sample_rate = sr))
        super().__init__(
            audio_human_ref = audio_human_ref,
            sr = sr,
            cqt_real_ref = cqt_real_ref,
            target_events = target_events,
            midi_base = GUITAR_MIDI_START,
            chroma_octaves = 3,
            onset_tol_steps = onset_tol_steps,
            transcriber = default(transcriber, GuitarTranscriber(silence_thresh = self.silence_thresh)),
            synthesizer = synth,
            audio_from_report = lambda rep, wav_out = None: synth.synthesize_from_state(rep.signals['phys_state'], out_path = wav_out),
            **overrides
        )


# rollout, hidden GuitarRealRobotEnv, gap measurement & GPU CEM GuitarSysIDSolver

class GuitarRolloutTrace(NamedTuple):
    actions_sent: Tensor
    qpos: Tensor
    qvel: Tensor
    string_q: Tensor                            # (T, 12): [0:6] fret stops, [6:12] soundhole plucks

@dataclass
class GuitarRealTestReport:
    test_name: str
    actions_sent: Tensor
    qpos_obs: Tensor
    qvel_obs: Tensor
    string_q: Tensor                            # (T, 12) physical guitar string deflections
    score_eval: ScoreEval
    rgb_hero: np.ndarray | None = None
    signals: dict[str, Any] = field(default_factory = dict)

    @property
    def key_angles(self):
        return self.string_q

def rollout_guitar(model, params, step_fn, a_init, total_steps, gen = None, vel_noise_mult = 5.):
    trace = rollout_bimanual(
        model, params, step_fn, a_init, total_steps,
        hand_dof_start = GUITAR_HAND_DOF_START, n_env_dofs = N_GUITAR_DOFS,
        act_low = GUITAR_ACT_LOW, act_high = GUITAR_ACT_HIGH,
        synergy_fn = guitar_synergy_2h_to_ctrl_40, gen = gen, vel_noise_mult = vel_noise_mult,
        vision_fovy = GUITAR_VISION_FOVY
    )
    return GuitarRolloutTrace(trace.actions_sent, trace.qpos, trace.qvel, trace.key_angles)

class GuitarRealRobotEnv:
    """Isolated hidden vanilla MuJoCo C real-robot classical guitar evaluator (zero peeking)."""

    def __init__(self, target_events, total_steps, hidden_params = None, seed = 2026, eval_seed_stride = 100):
        self.__true_params = default(hidden_params, DEFAULT_REAL_GUITAR_PARAMS).copy()
        self._model = build_guitar_model(params = self.__true_params)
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
        a_init_32,
        test_name,
        render_hero = False,
        render_width = 480,
        render_height = 368,
        render_stride = 2,
        render_max_steps = 1420
    ):
        self._eval_count += 1
        gen = make_generator(self._seed + self._eval_seed_stride * self._eval_count)
        trace = rollout_guitar(self._model, self.__true_params, policy_step_fn, a_init_32, self._total_steps, gen = gen)

        rgb_hero = None
        if render_hero:
            rgb_hero = render_shadow_frames(
                self._model, trace.qpos, camera = 'cam_hero',
                width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
            )

        score, phys_state = evaluate_guitar_performance(
            trace.qpos, self._gt_events, guitar_params = self.__true_params
        )
        audio_wav = GuitarSynthesizer().synthesize_from_state(phys_state)
        return GuitarRealTestReport(
            test_name = test_name,
            actions_sent = trace.actions_sent,
            qpos_obs = trace.qpos,
            qvel_obs = trace.qvel,
            string_q = trace.string_q,
            score_eval = score,
            rgb_hero = rgb_hero,
            signals = dict(string_q = trace.string_q, phys_state = phys_state, audio_wav = audio_wav)
        )

def measure_guitar_sim_vs_real_gap(sim_params, report):
    model = build_guitar_model(params = sim_params)
    data = mujoco.MjData(model)
    data.qpos[:] = to_numpy(report.qpos_obs[0])
    data.qvel[:] = to_numpy(report.qvel_obs[0])
    mujoco.mj_forward(model, data)

    latency = max(0, sim_params.action_latency)
    finger_bias = tensor(sim_params.finger_bias, dtype = torch.float32)
    q_sim = [report.qpos_obs[0]]

    for step in range(1, size(report.actions_sent, '[t] a')):
        act = report.actions_sent[max(0, step - latency)]
        data.ctrl[:] = to_numpy(guitar_synergy_2h_to_ctrl_40(act, finger_bias_10 = finger_bias))
        mujoco.mj_step(model, data, nstep = SUBSTEPS)
        q_sim.append(to_tensor(data.qpos))

    q_sim_all = stack(q_sim)
    hand_diff = q_sim_all[1:, GUITAR_HAND_DOF_START:] - report.qpos_obs[1:, GUITAR_HAND_DOF_START:]
    str_diff = q_sim_all[1:, :N_GUITAR_DOFS] - report.qpos_obs[1:, :N_GUITAR_DOFS]

    thresh = tensor([FRET_STOP_THRESH] * N_GUITAR_STRINGS + [PLUCK_THRESH] * N_GUITAR_STRINGS)
    sim_on = q_sim_all[1:, :N_GUITAR_DOFS] >= thresh
    real_on = report.qpos_obs[1:, :N_GUITAR_DOFS] >= thresh

    return dict(
        hand_rmse = hand_diff.square().mean().sqrt().item(),
        string_rmse = str_diff.square().mean().sqrt().item(),
        contact_binary_acc = (sim_on == real_on).float().mean().item()
    )

class GuitarSysIDLossWeights(NamedTuple):
    hand_pos: float
    hand_vel: float
    str_pos: float
    str_bin: float
    audio_fret: float = 0.

class GuitarSysIDRun(NamedTuple):
    engine: Any
    model: Any
    hand_weights_sq: Tensor
    lo: Tensor
    hi: Tensor
    min_std: Tensor
    num_elites: int
    gen: torch.Generator
    audio_anchors: list[Any] = ()

class GuitarSysIDSolver:
    """GPU-batched CEM System Identification for hidden guitar pose, string tension & Shadow Hand dynamics."""
    n_candidates = 96
    n_generations = 5
    elite_frac = 0.16
    min_elites = 10
    eval_stride = 2
    window_steps = 360
    probe_steps = 220
    max_reports = 2
    latency_cands = (0, 1, 2)
    refit_gens = 3
    refit_std_scale = 0.45
    joint_std_scale = 0.35
    finger_init_std = 0.055
    finger_refine_std = 0.014
    finger_refine_gens = 2
    hand_vel_scale = 0.06
    slide_xy_weight = 14.
    slide_z_sag_weight = 38.
    bias_dof_weight = 3.2
    contact_str_thresh = 0.0012
    contact_frame_weight = 0.65
    free_frame_weight = 1.35
    active_str_thresh = 0.0008
    active_str_weight = 42.
    mean_ema = 0.75
    std_ema = 0.65
    std_decay = 0.62
    finger_mean_ema = 0.78
    finger_std_decay = 0.55
    finger_min_std = 0.0020
    global_init_std = (0.0060, 0.0055, 0.0050, 0.016, 0.55, 0.42, 0.28, 0.30, 0.35)
    global_min_std = (0.00025, 0.00025, 0.00025, 0.0010, 0.025, 0.025, 0.012, 0.012, 0.018)

    search_bounds = dict(
        guitar_dx = (-0.015, 0.015),
        guitar_dy = (-0.015, 0.015),
        guitar_dz = (-0.012, 0.012),
        guitar_yaw = (-0.045, 0.045),
        string_stiffness_scale = (0.50, 2.60),
        string_damping_scale = (0.50, 2.40),
        wrist_kp_scale = (0.40, 1.50),
        finger_kp_scale = (0.40, 1.50),
        hand_damping_scale = (0.50, 2.20),
        finger_bias = (-0.11, 0.11)
    )
    loss_weights = dict(
        hand_global = GuitarSysIDLossWeights(24., 14., 80., 0.00, 0.00),
        guitar = GuitarSysIDLossWeights(4., 0., 2800., 1.35, 1.40),
        joint = GuitarSysIDLossWeights(18., 10., 2200., 1.00, 1.00),
        fingers = GuitarSysIDLossWeights(18., 10., 2200., 1.00, 0.00)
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
        weights[PRESS_DOFS_10] = self.bias_dof_weight
        return weights.square()

    @staticmethod
    def _build_audio_fret_anchors(model, reports):
        """
        Extract pure-audio fretted pitch & fretwire-buzz anchors directly from real-robot microphone audio
        + observable joint/string proprioception (zero hidden-parameter peeking).
        Makes longitudinal guitar_dx observable from sharp fret landings and fretwire buzz.
        """
        kin = GuitarKinematics(model)
        trans = GuitarTranscriber()
        hop = int(round(CTRL_DT * DEFAULT_SAMPLE_RATE))
        anchors = []

        for report in reports:
            audio_wav = report.signals.get('audio_wav')
            if not exists(audio_wav):
                anchors.append(None)
                continue
            num_steps = size(report.qpos_obs, '[t] d')
            qf = report.qpos_obs[:num_steps, :N_GUITAR_STRINGS]
            qp = report.qpos_obs[:num_steps, N_GUITAR_STRINGS:N_GUITAR_DOFS]
            onsets, *_ = trans.transcribe(audio_wav, DEFAULT_SAMPLE_RATE, num_steps)

            # Frame-aligned broadband fret-buzz ratio E(1.7-4.5 kHz) / E(75-1200 Hz) purely from mic waveform
            y = to_numpy(audio_wav).astype(np.float32)
            S = np.abs(librosa.stft(y, n_fft = 1024, hop_length = hop)) ** 2
            freqs = librosa.fft_frequencies(sr = DEFAULT_SAMPLE_RATE, n_fft = 1024)
            hi_e = S[(freqs >= 1700.) & (freqs <= 4500.)].sum(axis = 0)
            lo_e = S[(freqs >= 75.) & (freqs <= 1200.)].sum(axis = 0) + 1e-8
            buzz_ratio = hi_e / lo_e

            with torch.no_grad():
                all_tips = kin(report.qpos_obs[:num_steps, GUITAR_HAND_DOF_START:])[:, 0, 1:5]

            sel_ts, sel_s, sel_k, sel_buzz = [], [], [], []
            armed = [True] * N_GUITAR_STRINGS
            last_t = [-10] * N_GUITAR_STRINGS
            base_pos = tensor(GUITAR_FRAME_POS, dtype = torch.float32)

            for t in range(2, num_steps - 3):
                for s in range(N_GUITAR_STRINGS):
                    qps = qp[t, s].item()
                    if qps <= PLUCK_RELEASE:
                        armed[s] = True
                    if armed[s] and qps >= PLUCK_THRESH and (t - last_t[s]) >= 4:
                        dq = max(0., (qps - qp[max(0, t - 2), s].item()) / (2. * CTRL_DT))
                        if dq >= PLUCK_VEL_MIN:
                            armed[s] = False
                            last_t[s] = t
                            # Firm fretted stop (>= 3.1mm rules out depth-buzz -> pitch & buzz directly reflect X)
                            if qf[t, s].item() >= 0.0031:
                                tips_t = all_tips[t] - base_pos
                                sy = GUITAR_STRING_Y[s]
                                on_f = [tips_t[fi, 0].item() for fi in range(4) if abs(tips_t[fi, 1].item() - sy) <= 0.015]
                                nom_x = (
                                    min(on_f) if on_f
                                    else tips_t[min(range(4), key = lambda fi: abs(tips_t[fi, 1].item() - sy)), 0].item()
                                )
                                open_m = GUITAR_STRING_OPEN_MIDI[s]
                                cands_k = sorted(set(
                                    (GUITAR_MIDI_START + n_idx) - open_m
                                    for o_t, n_idx in onsets
                                    if abs(o_t - t) <= 3
                                    and 1 <= ((GUITAR_MIDI_START + n_idx) - open_m) <= N_GUITAR_FRETS
                                    and abs(fret_stop_x_local((GUITAR_MIDI_START + n_idx) - open_m) - nom_x) <= 0.028
                                ))
                                br = float(buzz_ratio[min(t, len(buzz_ratio) - 1) : min(t + 3, len(buzz_ratio))].max()) if len(buzz_ratio) > 0 else 0.
                                if len(cands_k) == 1:
                                    sel_ts.append(t)
                                    sel_s.append(s)
                                    sel_k.append(cands_k[0])
                                    sel_buzz.append(1.0 if br > 0.22 else 0.0)
                                elif len(cands_k) == 0 and br > 0.25:
                                    sel_ts.append(t)
                                    sel_s.append(s)
                                    sel_k.append(-1)
                                    sel_buzz.append(1.0)

            if len(sel_ts) < 6:
                anchors.append(None)
                continue

            ts_t = tensor(sel_ts, dtype = torch.long)
            anchors.append(dict(
                lh_tips = all_tips[ts_t].double(),
                str_y = tensor([GUITAR_STRING_Y[s] for s in sel_s], dtype = torch.float64),
                k_obs = tensor(sel_k, dtype = torch.long),
                is_buzz = tensor(sel_buzz, dtype = torch.float64)
            ))
        return anchors

    @staticmethod
    def _audio_fret_loss(candidates, audio_anchors):
        """Vectorized fret-cell & fretwire-buzz consistency loss over all W CEM candidates (observes guitar_dx)."""
        w = size(candidates, '[w] d')
        dx, dy, dz, yaw = candidates[:, 0], candidates[:, 1], candidates[:, 2], candidates[:, 3]
        base = tensor(GUITAR_FRAME_POS, dtype = torch.float64)
        orig = stack((base[0] + dx, base[1] + dy, base[2] + dz), dim = -1)      # (W, 3)
        cy, sy = torch.cos(-yaw), torch.sin(-yaw)
        wires = tensor([fret_wire_x_local(k) for k in range(N_GUITAR_FRETS + 1)], dtype = torch.float64)

        loss_acc = zeros(w, dtype = torch.float64)
        n_valid = 0
        for anc in audio_anchors:
            if not exists(anc):
                continue
            rel = rearrange(anc['lh_tips'], 'n f c -> 1 n f c') - rearrange(orig, 'w c -> w 1 1 c')
            cy_b, sy_b = rearrange(cy, 'w -> w 1 1'), rearrange(sy, 'w -> w 1 1')
            lx = cy_b * rel[..., 0] - sy_b * rel[..., 1]
            ly = sy_b * rel[..., 0] + cy_b * rel[..., 1]
            str_y = rearrange(anc['str_y'], 'n -> 1 n 1')
            on_s = (ly - str_y).abs() <= 0.0115
            xm = where(on_s, lx, full(lx.shape, 1e3, dtype = torch.float64))
            min_x = xm.min(dim = -1).values
            fb_x = rearrange(lx.gather(-1, (ly - str_y).abs().argmin(dim = -1, keepdim = True)), 'w n 1 -> w n')
            stop_x = where(on_s.any(dim = -1), min_x, fb_x)                     # (W, N)

            k_obs = anc['k_obs']
            is_b = anc['is_buzz']
            has_k = (k_obs > 0)
            k_c = k_obs.clamp(1, N_GUITAR_FRETS)
            xk = rearrange(wires[k_c], 'n -> 1 n')
            xp = rearrange(wires[k_c - 1], 'n -> 1 n')
            cw = (xp - xk).clamp(min = 0.008)
            lo_clean = xk + 0.045 * cw
            hi_clean = xk + 0.82 * cw

            # capped boundary violation: clean notes sit inside [xk, xp] and buzz-free zone; buzzes sit near wires
            out_cell = ((xk - stop_x).clamp(min = 0.) + (stop_x - xp).clamp(min = 0.)).clamp(max = 0.012)
            out_clean = ((lo_clean - stop_x).clamp(min = 0.) + (stop_x - hi_clean).clamp(min = 0.)).clamp(max = 0.012)
            clean_loss = ((out_cell * 200.).square() + (out_clean * 110.).square()) * rearrange(has_k.double() * (1. - is_b), 'n -> 1 n')
            dist_wire = (rearrange(stop_x, 'w n -> w n 1') - rearrange(wires[1:], 'f -> 1 1 f')).abs().min(dim = -1).values
            buzz_loss = ((dist_wire - 0.0018).clamp(min = 0., max = 0.010) * 140.).square() * rearrange(is_b, 'n -> 1 n')
            loss_acc = loss_acc + (clean_loss + buzz_loss).mean(dim = 1)
            n_valid += 1

        return loss_acc / max(1, n_valid)

    def _evaluate(self, engine, model, reports, latency, window, hand_weights_sq, candidates, loss_mode, audio_anchors = ()):
        w = size(candidates, '[w] d')
        n_global = len(GUITAR_GLOBAL_KEYS)
        world_tables = {key: candidates[:, idx].float() for idx, key in enumerate(GUITAR_GLOBAL_KEYS)}
        apply_guitar_world_params_to_engine(engine, model, world_tables)

        finger_bias = candidates[:, n_global:].float()
        weights = self.loss_weights[loss_mode]
        t_start, t_end = window
        window_len = t_end - t_start
        thresh = tensor([FRET_STOP_THRESH] * N_GUITAR_STRINGS + [PLUCK_THRESH] * N_GUITAR_STRINGS, dtype = torch.float64)
        total_losses = 0.
        finger_losses = 0.

        for report in reports:
            q0 = repeat(report.qpos_obs[t_start - 1], 'd -> w d', w = w)
            v0 = repeat(report.qvel_obs[t_start - 1], 'd -> w d', w = w)
            engine.set_state(to_numpy(q0), to_numpy(v0))

            hand_pos_loss = 0.
            hand_vel_loss = 0.
            str_pos_loss = 0.
            str_bin_loss = 0.
            finger_loss = 0.
            num_checks = 0

            for offset in range(window_len):
                act = repeat(report.actions_sent[max(0, t_start + offset - latency)], 'a -> w a', w = w)
                ctrl = guitar_synergy_2h_to_ctrl_40(act, finger_bias_10 = finger_bias)
                engine.step(ctrl = to_engine_ctrl(ctrl), substeps = SUBSTEPS)

                if not divisible_by(offset, self.eval_stride) and offset != window_len - 1:
                    continue

                num_checks += 1
                q_sim_np, v_sim_np = engine.get_state()
                q_sim = to_tensor(q_sim_np, dtype = torch.float64)
                v_sim = to_tensor(v_sim_np, dtype = torch.float64)
                q_real = report.qpos_obs[t_start + offset].double()
                v_real = report.qvel_obs[t_start + offset].double()

                hand_pos_err = q_sim[:, GUITAR_HAND_DOF_START:] - q_real[GUITAR_HAND_DOF_START:]
                hand_vel_err = v_sim[:, GUITAR_HAND_DOF_START:] - v_real[GUITAR_HAND_DOF_START:]
                real_s = q_real[:N_GUITAR_DOFS]
                sim_s = q_sim[:, :N_GUITAR_DOFS]

                if loss_mode in ('hand_global', 'fingers'):
                    in_contact = real_s.max().item() > self.contact_str_thresh
                    frame_w = self.contact_frame_weight if in_contact else self.free_frame_weight
                else:
                    frame_w = 1.

                hand_pos_loss = hand_pos_loss + frame_w * (hand_weights_sq * hand_pos_err.square()).mean(dim = 1)
                vel_sq = (hand_vel_err * self.hand_vel_scale).square()
                hand_vel_loss = hand_vel_loss + frame_w * (hand_weights_sq * vel_sq).mean(dim = 1)
                finger_loss = finger_loss + frame_w * hand_pos_err[:, PRESS_DOFS_10].square()

                active_s = (real_s > self.active_str_thresh) | (sim_s > self.active_str_thresh)
                str_w = 1. + self.active_str_weight * active_s.double()
                str_pos_loss = str_pos_loss + (str_w * (sim_s - real_s).square()).mean(dim = 1)

                sim_on = (sim_s >= thresh).double()
                real_on = (real_s >= thresh).double()
                str_bin_loss = str_bin_loss + (sim_on - real_on).abs().mean(dim = 1)

            norm = num_checks * len(reports)
            weighted = (
                weights.hand_pos * hand_pos_loss + weights.hand_vel * hand_vel_loss
                + weights.str_pos * str_pos_loss + weights.str_bin * str_bin_loss
            )
            total_losses = total_losses + weighted / norm
            finger_losses = finger_losses + finger_loss / norm

        if weights.audio_fret > 0. and any(exists(a) for a in audio_anchors):
            total_losses = total_losses + weights.audio_fret * self._audio_fret_loss(candidates, audio_anchors)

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

            losses, _ = self._evaluate(
                run.engine, run.model, reports, latency, window, run.hand_weights_sq, cands, loss_mode,
                audio_anchors = run.audio_anchors
            )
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
        n_global = len(GUITAR_GLOBAL_KEYS)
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

    def _select_richest_window(self, report):
        """Automatically select the window with highest 6-string fretting + p-i-m-a polyphonic diversity."""
        num_steps = size(report.actions_sent, '[t] a')
        win_len = min(self.window_steps, max(4, num_steps - 2))
        if num_steps <= win_len + 4:
            return 2, num_steps

        q_on = report.string_q >= 0.0020
        best_score = -1.
        best_start = 2
        stride = max(10, win_len // 8)
        for s in range(2, num_steps - win_len + 1, stride):
            e = s + win_len
            rates = q_on[s:e].float().mean(dim = 0)
            n_distinct = (rates > 0.015).float().sum().item()
            transitions = q_on[s + 1 : e].ne(q_on[s : e - 1]).float().mean().item() * 20.
            score = n_distinct + transitions + rates.sum().item()
            if score > best_score:
                best_score = score
                best_start = s
        return best_start, min(num_steps, best_start + win_len)

    def identify(
        self,
        reports,
        prior_params,
        identify_finger_bias = True,
        init_scale = 1.,
        prioritize_gravity_sag = True,
        seed = 0,
        verbose = True
    ):
        t0 = time.perf_counter()
        use_reports = reports[-self.max_reports:]
        win_start, win_end = self._select_richest_window(use_reports[-1])

        model = build_guitar_model()
        sb = self.search_bounds
        audio_anchors = self._build_audio_fret_anchors(model, use_reports)
        run = GuitarSysIDRun(
            engine = BatchedEngine(model, nworld = self.n_candidates),
            model = model,
            hand_weights_sq = self._hand_weights_sq(prioritize_gravity_sag),
            lo = tensor([sb[k][0] for k in GUITAR_GLOBAL_KEYS] + [sb['finger_bias'][0]] * N_FINGERS_TOTAL, dtype = torch.float64),
            hi = tensor([sb[k][1] for k in GUITAR_GLOBAL_KEYS] + [sb['finger_bias'][1]] * N_FINGERS_TOTAL, dtype = torch.float64),
            min_std = tensor([*self.global_min_std, *([self.finger_min_std] * N_FINGERS_TOTAL)], dtype = torch.float64),
            num_elites = max(self.min_elites, int(round(self.n_candidates * self.elite_frac))),
            gen = make_generator(seed),
            audio_anchors = audio_anchors
        )

        n_global = len(GUITAR_GLOBAL_KEYS)
        cur_vec = tensor([getattr(prior_params, k) for k in GUITAR_GLOBAL_KEYS] + list(prior_params.finger_bias), dtype = torch.float64)
        base_std = tensor(
            [*self.global_init_std, *([self.finger_init_std] * N_FINGERS_TOTAL)],
            dtype = torch.float64
        ) * init_scale

        dims = arange(n_global + N_FINGERS_TOTAL)
        mask_hand = (dims >= 6) & (dims < n_global)
        mask_gtr = dims < 6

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
            run, cur_vec, base_std, mask_gtr, 'guitar', max(self.n_generations, len(loss_a1)),
            use_reports, best_latency, full_win
        )
        cur_vec, loss_c = self._cem_stage(
            run, cur_vec, base_std * self.joint_std_scale, mask_hand | mask_gtr, 'joint', self.refit_gens,
            use_reports, best_latency, full_win
        )

        if identify_finger_bias:
            cur_vec, loss_fb = self._finger_cem(
                run, cur_vec, self.finger_refine_std * init_scale, self.finger_refine_gens, use_reports, best_latency, full_win
            )
            loss_a2.extend(loss_fb)

        identified = GuitarPhysicsParams(
            **{key: cur_vec[idx].item() for idx, key in enumerate(GUITAR_GLOBAL_KEYS)},
            action_latency = best_latency,
            finger_bias = tuple(cur_vec[n_global:].tolist()),
            obs_noise_std = prior_params.obs_noise_std
        )
        elapsed = time.perf_counter() - t0

        if verbose:
            a2_tag = f' A2:{loss_a2[0]:.5f}->{loss_a2[-1]:.5f}' if loss_a2 else ''
            print(
                f'  [GuitarSysID] {elapsed:.1f}s | lat={best_latency} | '
                f'A1:{loss_a1[0]:.4f}->{loss_a1[-1]:.4f}{a2_tag} B:{loss_b[0]:.4f}->{loss_b[-1]:.4f} C:{loss_c[-1]:.4f}\n'
                f'      dx={identified.guitar_dx * 1000.:+.2f}mm dy={identified.guitar_dy * 1000.:+.2f}mm '
                f'dz={identified.guitar_dz * 1000.:+.2f}mm yaw={identified.guitar_yaw:+.3f} | '
                f's_stiff={identified.string_stiffness_scale:.2f} w_kp={identified.wrist_kp_scale:.2f} '
                f'f_kp={identified.finger_kp_scale:.2f} h_damp={identified.hand_damping_scale:.2f}',
                flush = True
            )

        return identified, dict(elapsed_s = elapsed, loss_a1 = loss_a1, loss_a2 = loss_a2, loss_b = loss_b, loss_c = loss_c)

def build_guitar_failure_digest(
    round_idx,
    report,
    signal_evals,
    events,
    fret_stop_world,
    current_params,
    gap,
    tail_steps = 4
):
    """Build typed FailureDigest JSON for pydantic-ai RealToSimAgent (reusing core agent unchanged)."""
    score = report.score_eval
    num_steps = size(report.string_q, '[t] k')

    missed_samples = []
    for idx in score.missed_event_indices:
        if 0 <= idx < len(events):
            ev = events[idx]
            lo = max(0, ev.start_step - 2)
            hi = min(num_steps, ev.start_step + tail_steps + 2)
            qp_pk = float(report.string_q[lo:hi, N_GUITAR_STRINGS + ev.string_idx].max().item()) if hi > lo else 0.
            qf_pk = float(report.string_q[lo:hi, ev.string_idx].max().item()) if (hi > lo and ev.fret > 0) else 0.005
            # Identify bottleneck hand: weak RH pluck vs weak LH fret stop
            if qp_pk < PLUCK_THRESH:
                hand_lbl = 'RH'
                f_idx = ev.rh_finger
                eff_resp = qp_pk * 12.
            else:
                hand_lbl = 'LH'
                f_idx = max(1, ev.lh_finger)
                eff_resp = qf_pk * 12.
            missed_samples.append(MissedEvent(
                event_idx = idx,
                hand = hand_lbl,
                target_name = f'{ev.note_name}({GUITAR_STRING_NAMES[ev.string_idx]}:f{ev.fret})',
                finger_idx = max(0, min(N_FINGERS - 1, f_idx)),
                start_step = ev.start_step,
                peak_response = round(eff_resp, 4)
            ))

    extra_samples = []
    for extra_step, contact_idx in score.extra_onsets:
        nearest_idx = min(
            range(len(events)),
            key = lambda i: abs(extra_step - events[i].start_step)
        )
        target = events[nearest_idx]
        c_idx = max(0, min(N_GUITAR_NOTES - 1, contact_idx))
        extra_samples.append(ExtraContact(
            nearest_event_idx = nearest_idx,
            hand = 'RH' if target.fret == 0 else 'LH',
            target_name = target.note_name,
            contact_name = GUITAR_NOTE_NAMES[c_idx],
            step = extra_step,
            dx_toward_target_mm = 0.,
            dy_toward_target_mm = 0.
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
        sim_vs_real_key_rmse_mrad = round(gap['string_rmse'] * 1000., 3),
        current_params_summary = dict(
            guitar_dx_mm = round(p.guitar_dx * 1000., 2),
            guitar_dy_mm = round(p.guitar_dy * 1000., 2),
            guitar_dz_mm = round(p.guitar_dz * 1000., 2),
            guitar_yaw_rad = round(p.guitar_yaw, 4),
            string_stiffness_scale = round(p.string_stiffness_scale, 3),
            wrist_kp_scale = round(p.wrist_kp_scale, 3),
            finger_kp_scale = round(p.finger_kp_scale, 3),
            hand_damping_scale = round(p.hand_damping_scale, 3),
            action_latency = p.action_latency
        ),
        missed_samples = missed_samples,
        extra_samples = extra_samples
    )

def apply_guitar_proposal_to_edits(
    edits,
    proposal,
    verbose = True,
    hit_clamp = (1., 2.5),
    extra_clamp = (1., 3.2),
    depth_clamp = (0.0040, 0.0062),
    z_clamp = (0., 0.0035),
    weight_clamp = (1., 4.)
):
    return apply_proposal_to_edits(
        edits, proposal, verbose = verbose,
        hit_clamp = hit_clamp, extra_clamp = extra_clamp,
        ang_clamp = depth_clamp, target_ang_scale = 0.06,
        x_clamp = (-0.004, 0.004), y_clamp = (-0.003, 0.003), z_clamp = z_clamp, weight_clamp = weight_clamp
    )

# bimanual guitar schedule, BC, Metal GPU PPO trainer & sim evaluation

class GuitarSimEvalResult(NamedTuple):
    qpos: Tensor
    string_q: Tensor
    phys_state: dict[str, Any]
    score_eval: ScoreEval
    renders: dict[str, np.ndarray]

def _pack_guitar_state(qpos, qvel):
    return cat((qpos[:, GUITAR_HAND_DOF_START:], qvel[:, GUITAR_HAND_DOF_START:], qpos[:, :N_GUITAR_DOFS]), dim = -1)

def _transform_guitar_targets(base_pts, world_params):
    orig_shape = base_pts.shape[:-1]
    flat = base_pts.reshape(-1, 3)
    out = transform_frame_points(
        flat, world_params['guitar_dx'], world_params['guitar_dy'],
        world_params['guitar_dz'], world_params['guitar_yaw'], origin = GUITAR_FRAME_POS
    )
    return out.reshape(out.shape[0], *orig_shape, 3)

def pack_guitar_sim_context(world_params, pos_scale = 100., yaw_scale = 25., lat_scale = 0.5, bias_scale = 15.):
    global_ctx = stack((
        world_params['guitar_dx'] * pos_scale,
        world_params['guitar_dy'] * pos_scale,
        world_params['guitar_dz'] * pos_scale,
        world_params['guitar_yaw'] * yaw_scale,
        world_params['string_stiffness_scale'] - 1.,
        world_params['string_damping_scale'] - 1.,
        world_params['wrist_kp_scale'] - 1.,
        world_params['finger_kp_scale'] - 1.,
        world_params['hand_damping_scale'] - 1.,
        world_params['latency'].float() * lat_scale
    ), dim = -1)
    return cat((global_ctx, world_params['finger_bias'] * bias_scale), dim = -1)

class GuitarRewardWeights:
    fret_progress = 9.5                         # monotonic LH fret-stop depth progress across all active strings
    fret_min_progress = 5.5                     # bottleneck weakest fretted string in polyphonic chord
    fret_seal = 8.5                             # binary firm fret-stop bonus (1.4x pre-seat boost before RH plucks)
    lh_reach = 8.0                              # dense 3-D LH reach to exact buzz-free fret center & target depth
    lh_open_clear = 8.5                         # zero accidental LH muting of non-fretted strings
    lh_idle_clear = 24.0                        # smooth Z-clearance (in meters, Piano/Violin scale) for idle LH fingers
    pluck_progress = 15.0                       # strong balanced RH p-i-m-a pluck progress (zero LH/RH deadlock)
    pluck_min_progress = 8.0                    # bottleneck weakest plucked string in simultaneous chord
    pluck_hit = 13.0                            # unconditional binary pluck trigger bonus (fast RH convergence)
    premature_pluck = 10.0                      # penalize RH crossing pluck threshold BEFORE LH seals (including onset-1/onset)
    rh_reach = 11.0                             # dense 3-D RH reach into target pluck depth (eliminates contact cliff)
    rh_hover_align = 5.0                        # continuous RH hover alignment tracking upcoming strings between plucks
    rh_open_clear = 9.5                         # zero extra RH string grazes during pluck & clean lift during ring-out
    rh_idle_clear = 28.0                        # smooth Z-clearance (in meters, Piano/Violin scale) for idle RH fingers
    bimanual_harmony = 15.0                     # coupled LH exact buzz-free chord + RH exact p-i-m-a pluck/clear bonus
    overpress = 4.0                             # keep strings cleanly in buzz-free 4.2-6.2mm sweet spot
    smooth = 0.03

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

class GuitarSchedule(Module):
    pre_offset = 5
    time_norm = 16.
    obs_q_scale = 1.2
    obs_dq_scale = 4.5
    obs_str_scale = 140.                        # maps 0..0.009 m string travel into 0..1.26
    obs_q_clip = (-2., 2.)
    obs_str_clip = (-0.5, 2.)
    target_str_depth = 0.0046
    overpress_depth = 0.0062                    # crisp 6.2mm ceiling prevents both fret overpress buzz & deep-pluck neighbor grazes
    # Generous residual authority on top of retargeted prior (zero tanh saturation under weak tendons + 1-step latency)
    residual_scale_lh = (
        0.018, 0.018, 0.018, 0.12, 0.12,
        0.16, 0.16, 0.16, 0.16, 0.10,
        0.55, 0.55, 0.55, 0.55,
        0.34, 0.34, 0.34, 0.34
    )
    residual_scale_rh = (
        0.016, 0.018, 0.018, 0.12, 0.22,
        0.18, 0.18, 0.18, 0.18, 0.65,
        0.65, 0.65, 0.65, 0.65
    )

    def __init__(
        self,
        events,
        fret_stop_world,
        pluck_world,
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
        self.weights = default(weights, GuitarRewardWeights())

        self.fret_stop_world_t = to_tensor(fret_stop_world)
        self.pluck_world_t = to_tensor(pluck_world)
        self.a_retarget_t = to_tensor(a_retarget)

        sched_tensors = self._build_schedule_tensors(events, total_steps, self.time_norm)
        act_norm = guitar_act_to_norm(self.a_retarget_t)
        if use_human_prior:
            steps = arange(total_steps)
            ret_now = act_norm
            ret_d1 = act_norm[(steps + 1).clamp(max = total_steps - 1)] - act_norm
            ret_d2 = act_norm[(steps + 2).clamp(max = total_steps - 1)] - act_norm
        else:
            ret_now = torch.zeros_like(act_norm)
            ret_d1 = torch.zeros_like(act_norm)
            ret_d2 = torch.zeros_like(act_norm)

        self.event_start_steps = tensor([max(0, ev.start_step - self.pre_offset) for ev in events], dtype = torch.long)
        self.event_init_a = self.a_retarget_t[self.event_start_steps].clone()

        buffers = dict(
            a_retarget = self.a_retarget_t,
            a_ret_now = ret_now,
            a_ret_d1 = ret_d1,
            a_ret_d2 = ret_d2,
            fret_stop_world = self.fret_stop_world_t,
            pluck_world = self.pluck_world_t,
            act_low = GUITAR_ACT_LOW,
            act_high = GUITAR_ACT_HIGH,
            act_mid = GUITAR_ACT_MID,
            act_half = GUITAR_ACT_HALF,
            res_scale = cat((tensor(self.residual_scale_lh), tensor(self.residual_scale_rh))),
            **sched_tensors
        )
        for name, buf in buffers.items():
            self.register_buffer(name, buf)

    @staticmethod
    def _build_schedule_tensors(events, total_steps, time_norm):
        cur_lh_mask = zeros((total_steps, N_GUITAR_STRINGS))
        lh_forbid_mask = ones((total_steps, N_GUITAR_STRINGS))
        cur_lh_fret = zeros((total_steps, N_GUITAR_STRINGS), dtype = torch.long)
        cur_lh_finger = ones((total_steps, N_GUITAR_STRINGS), dtype = torch.long)
        cur_lh_fin_mask = zeros((total_steps, 4))
        cur_rh_pluck = zeros((total_steps, N_GUITAR_STRINGS))
        rh_forbid_mask = ones((total_steps, N_GUITAR_STRINGS))
        cur_rh_finger = zeros((total_steps, N_GUITAR_STRINGS), dtype = torch.long)
        cur_rh_fin_mask = zeros((total_steps, N_FINGERS))
        next_lh_mask = zeros((total_steps, N_GUITAR_STRINGS))
        next_rh_pluck = zeros((total_steps, N_GUITAR_STRINGS))
        hover_rh_pluck = zeros((total_steps, N_GUITAR_STRINGS))
        hover_rh_finger = zeros((total_steps, N_GUITAR_STRINGS), dtype = torch.long)
        event_id = zeros(total_steps, dtype = torch.long)
        is_lh_active = zeros(total_steps)
        is_rh_pluck = zeros(total_steps)
        is_rh_peak = zeros(total_steps)
        chord_phase = zeros(total_steps)
        time_to_next = ones(total_steps)

        chords = group_guitar_chords(events)
        ev_to_idx = {id(ev): i for i, ev in enumerate(events)}

        if chords:
            def chord_masks(c_evs):
                lm = zeros(N_GUITAR_STRINGS)
                lf = zeros(N_GUITAR_STRINGS, dtype = torch.long)
                lfin = ones(N_GUITAR_STRINGS, dtype = torch.long)
                lfm = zeros(4)
                rm = zeros(N_GUITAR_STRINGS)
                rfin = zeros(N_GUITAR_STRINGS, dtype = torch.long)
                rfm = zeros(N_FINGERS)
                for e in c_evs:
                    rm[e.string_idx] = 1.
                    rfin[e.string_idx] = e.rh_finger
                    rfm[max(0, min(N_FINGERS - 1, e.rh_finger))] = 1.
                    if e.fret > 0:
                        lm[e.string_idx] = 1.
                        lf[e.string_idx] = e.fret
                        lf_i = max(1, min(4, e.lh_finger))
                        lfin[e.string_idx] = lf_i
                        lfm[lf_i - 1] = 1.
                return lm, lf, lfin, lfm, rm, rfin, rfm

            lm0, lf0, lfin0, lfm0, rm0, rfin0, rfm0 = chord_masks(chords[0][1])
            cur_lh_mask[:] = lm0
            lh_forbid_mask[:] = 1. - lm0
            cur_lh_fret[:] = lf0
            cur_lh_finger[:] = lfin0
            cur_lh_fin_mask[:] = lfm0
            next_lh_mask[:] = lm0
            next_rh_pluck[:] = rm0
            hover_rh_pluck[:] = rm0
            hover_rh_finger[:] = rfin0

            prev_lm = lm0
            prev_lfm = lfm0
            prev_p_hi = 0
            for c_i, (onset, c_evs) in enumerate(chords):
                lm, lf, lfin, lfm, rm, rfin, rfm = chord_masks(c_evs)
                nxt_evs = chords[min(c_i + 1, len(chords) - 1)][1]
                n_lm, _, _, _, n_rm, n_rfin, _ = chord_masks(nxt_evs)
                next_onset = chords[c_i + 1][0] if (c_i + 1) < len(chords) else total_steps
                rep_ev_idx = ev_to_idx[id(c_evs[0])]

                # LH fretting window: seat up to 4 steps (80 ms) before pluck without colliding with previous RH pluck
                lh_lo = max(prev_p_hi if c_i > 0 else 0, onset - 4)
                p_lo = max(0, onset - 1)
                p_lim = (next_onset - 3) if (c_i + 1) < len(chords) else total_steps
                p_hi = min(total_steps, max(p_lo + 3, min(p_lim, onset + 4)))
                lh_hi = min(total_steps, max(p_hi, next_onset - 4))
                if lh_hi > lh_lo:
                    cur_lh_mask[lh_lo:lh_hi] = lm
                    lh_forbid_mask[lh_lo:lh_hi] = 1. - lm
                    gr_hi = min(lh_hi, lh_lo + 2)
                    lh_forbid_mask[lh_lo:gr_hi] = (1. - lm) * (1. - prev_lm)
                    cur_lh_fret[lh_lo:lh_hi] = lf
                    cur_lh_finger[lh_lo:lh_hi] = lfin
                    cur_lh_fin_mask[lh_lo:lh_hi] = lfm
                    cur_lh_fin_mask[lh_lo:gr_hi] = torch.maximum(lfm, prev_lfm)
                    next_lh_mask[lh_lo:lh_hi] = n_lm
                    next_rh_pluck[lh_lo:lh_hi] = n_rm
                    event_id[lh_lo:lh_hi] = rep_ev_idx
                    if lm.sum().item() > 0.5:
                        is_lh_active[lh_lo:lh_hi] = 1.

                # RH crisp pluck pulse [onset - 1, p_hi); 2-step spring-rebound grace [p_hi, reb_hi)
                reb_hi = min(total_steps, min(next_onset - 1 if (c_i + 1) < len(chords) else total_steps, p_hi + 2))
                # Pre-pluck hover ALWAYS prepares directly above the upcoming chord c_i (never c_{i+1})
                if p_lo > prev_p_hi:
                    hover_rh_pluck[prev_p_hi:p_lo] = rm
                    hover_rh_finger[prev_p_hi:p_lo] = rfin
                if p_hi > p_lo:
                    cur_rh_pluck[p_lo:p_hi] = rm
                    cur_rh_finger[p_lo:p_hi] = rfin
                    cur_rh_fin_mask[p_lo:p_hi] = rfm
                    hover_rh_pluck[p_lo:p_hi] = rm
                    hover_rh_finger[p_lo:p_hi] = rfin
                    rh_forbid_mask[p_lo:p_hi] = 1. - rm
                    is_rh_pluck[p_lo:p_hi] = 1.
                    event_id[p_lo:p_hi] = rep_ev_idx
                # Peak pluck evaluation window: [onset + 1, p_hi) (after physical drop + latency)
                pk_lo = min(total_steps, onset + 1)
                pk_hi = min(total_steps, p_hi)
                if pk_hi > pk_lo:
                    is_rh_peak[pk_lo:pk_hi] = 1.
                if reb_hi > p_hi:
                    rh_forbid_mask[p_hi:reb_hi] = 1. - rm
                    cur_rh_fin_mask[p_hi:reb_hi] = rfm
                prev_p_hi = p_hi

                seg_end = min(total_steps, next_onset)
                if seg_end > onset:
                    chord_phase[onset:seg_end] = arange(seg_end - onset, dtype = torch.float32) / max(1, seg_end - onset)
                    rem = next_onset - arange(onset, seg_end, dtype = torch.float32)
                    time_to_next[onset:seg_end] = (rem / time_norm).clamp(0., 1.)

                prev_lm = lm
                prev_lfm = lfm

            if prev_p_hi < total_steps:
                hover_rh_pluck[prev_p_hi:] = rm
                hover_rh_finger[prev_p_hi:] = rfin

            pre_end = min(total_steps, chords[0][0])
            if pre_end > 0:
                time_to_next[:pre_end] = ((chords[0][0] - arange(pre_end, dtype = torch.float32)) / time_norm).clamp(0., 1.)

        return dict(
            cur_lh_mask = cur_lh_mask,
            lh_forbid_mask = lh_forbid_mask,
            cur_lh_fret = cur_lh_fret,
            cur_lh_finger = cur_lh_finger,
            cur_lh_fin_mask = cur_lh_fin_mask,
            cur_rh_pluck = cur_rh_pluck,
            rh_forbid_mask = rh_forbid_mask,
            cur_rh_finger = cur_rh_finger,
            cur_rh_fin_mask = cur_rh_fin_mask,
            next_lh_mask = next_lh_mask,
            next_rh_pluck = next_rh_pluck,
            hover_rh_pluck = hover_rh_pluck,
            hover_rh_finger = hover_rh_finger,
            event_id = event_id,
            is_lh_active = is_lh_active,
            is_rh_pluck = is_rh_pluck,
            is_rh_peak = is_rh_peak,
            chord_phase = chord_phase,
            time_to_next = time_to_next
        )

    def decode_action(self, step_idx, action_norm):
        if not self.use_human_prior:
            return (self.act_mid + self.act_half * action_norm).clamp(self.act_low, self.act_high)
        base = self.a_retarget[step_idx.clamp(0, self.total_steps - 1)]
        return (base + self.res_scale * action_norm).clamp(self.act_low, self.act_high)

    @property
    def supermimic_spec(self):
        return dict(
            dim_state = GUITAR_DIM_STATE,
            dim_action = N_GUITAR_ACT,
            dim_sim_context = DIM_SIM_CONTEXT,
            num_contacts = N_GUITAR_DOFS,
            contact_thresh = tensor([FRET_STOP_THRESH] * N_GUITAR_STRINGS + [PLUCK_THRESH] * N_GUITAR_STRINGS)
        )

    def build_obs(self, step_idx, state, prev_act):
        step_c = step_idx.clamp(0, self.total_steps - 1)
        q_hand, dq_hand, str_q = state.split((N_HAND_DOFS, N_HAND_DOFS, N_GUITAR_DOFS), dim = -1)
        phase_feat = stack((
            self.is_lh_active[step_c],
            self.is_rh_pluck[step_c],
            self.chord_phase[step_c],
            self.time_to_next[step_c]
        ), dim = -1)

        return cat((
            (q_hand * self.obs_q_scale).clamp(*self.obs_q_clip),
            (dq_hand / self.obs_dq_scale).clamp(*self.obs_q_clip),
            ((prev_act - self.act_mid) / self.act_half).clamp(-1., 1.),
            (str_q * self.obs_str_scale).clamp(*self.obs_str_clip),
            self.cur_lh_mask[step_c],
            self.cur_lh_fret[step_c].float() / float(N_GUITAR_FRETS),
            self.cur_rh_pluck[step_c],
            self.next_lh_mask[step_c],
            self.next_rh_pluck[step_c],
            phase_feat,
            self.a_ret_now[step_c],
            self.a_ret_d1[step_c],
            self.a_ret_d2[step_c]
        ), dim = -1)

    def compute_reward(
        self,
        step_idx,
        next_state,
        world_fret_stops,
        world_plucks,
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
        q_hand, _, str_q = next_state.split((N_HAND_DOFS, N_HAND_DOFS, N_GUITAR_DOFS), dim = -1)
        q_fret = str_q[:, :N_GUITAR_STRINGS]
        q_pluck = str_q[:, N_GUITAR_STRINGS:]

        b = step_c.shape[0]
        b_idx = rearrange(arange(b, device = step_c.device), 'b -> b 1')
        s_idx = rearrange(arange(N_GUITAR_STRINGS, device = step_c.device), 's -> 1 s')

        ev_ids = self.event_id[step_c]
        lh_act = self.is_lh_active[step_c]
        rh_act = self.is_rh_pluck[step_c]
        rh_pk = self.is_rh_peak[step_c]
        lh_mask = self.cur_lh_mask[step_c]              # (B, 6)
        lh_forbid = self.lh_forbid_mask[step_c]         # (B, 6) excludes 2-step shift lift grace
        lh_fret = self.cur_lh_fret[step_c]              # (B, 6)
        lh_fin = self.cur_lh_finger[step_c]             # (B, 6) in 1..4
        rh_mask = self.cur_rh_pluck[step_c]             # (B, 6)
        rh_forbid = self.rh_forbid_mask[step_c]         # (B, 6) excludes 2-step spring-rebound grace
        rh_fin = self.cur_rh_finger[step_c]             # (B, 6) in 0..4

        hit_boost = edit_tensors['hit_boost'][ev_ids]
        extra_boost = edit_tensors['extra_boost'][ev_ids].clamp(max = 1.8)
        z_nudge = rearrange(edit_tensors['z_nudge'][ev_ids], 'b -> b 1')
        tgt_depth = (rearrange(edit_tensors['target_ang'][ev_ids], 'b -> b 1') + z_nudge).clamp(0.0042, 0.0064)
        xy_nudge = edit_tensors['xy_nudge'][ev_ids]     # (B, 2)

        # 1. left-hand 2-D polyphonic fretting (smoothly differentiable with zero phantom tail below threshold)
        n_lh = lh_mask.sum(dim = -1).clamp(min = 1.)
        fret_prog_per = (q_fret / tgt_depth).clamp(0., 1.)
        fret_prog = (fret_prog_per * lh_mask).sum(dim = -1) / n_lh
        fret_min_prog = where(lh_mask > 0.5, fret_prog_per, torch.ones_like(fret_prog_per)).min(dim = -1).values
        fret_sealed = soft_step(q_fret - FRET_STOP_THRESH, 1800., differentiable)
        fret_seal_frac = (fret_sealed * lh_mask).sum(dim = -1) / n_lh

        # Differentiable FK fingertip positions for BOTH hands
        tips = kin(q_hand)                              # (B, 2, 5, 3)
        lh_eff_tips = tips[b_idx, 0, lh_fin]            # (B, 6, 3)
        lh_tgt_xyz = world_fret_stops[b_idx, s_idx, lh_fret].clone()  # (B, 6, 3)
        lh_tgt_xyz[..., :2] = lh_tgt_xyz[..., :2] + rearrange(xy_nudge, 'b c -> b 1 c')
        lh_tgt_xyz[..., 2] = lh_tgt_xyz[..., 2] - tgt_depth
        lh_dist = safe_norm(lh_eff_tips - lh_tgt_xyz)
        lh_dx = torch.sqrt((lh_eff_tips[..., 0] - lh_tgt_xyz[..., 0]).square() + 1e-8)
        lh_reach = (torch.exp(-lh_dist / 0.016) * lh_mask).sum(dim = -1) / n_lh

        # Exact-zero-below-threshold graze penalties (zero phantom gradient on untouched strings)
        lh_graze_ind = (
            ((q_fret - 0.0009) / (FRET_MUTE_LO - 0.0009 + 0.0006)).clamp(0., 1.)
            if differentiable else (q_fret >= FRET_MUTE_LO).float()
        )
        lh_open_pen = extra_boost * w.lh_open_clear * (
            140. * ((q_fret - 0.0008).clamp(min = 0.) * lh_forbid).sum(dim = -1)
            + 0.60 * (lh_graze_ind * lh_forbid).sum(dim = -1)
        )
        # Smooth Z-clearance keeping non-fretting LH fingers safely lifted above the string plane
        lh_idle_mask = 1. - self.cur_lh_fin_mask[step_c]
        z_clear_lh = world_fret_stops[:, :, 0, 2].mean(dim = -1, keepdim = True) + 0.008
        lh_idle_pen = w.lh_idle_clear * ((z_clear_lh - tips[:, 0, 1:5, 2]).clamp(min = 0.) * lh_idle_mask).sum(dim = -1)

        # 2. right-hand p-i-m-a plucking (unconditional pluck reward + idle-finger clearance)
        n_rh = rh_mask.sum(dim = -1).clamp(min = 1.)
        pluck_prog_per = (q_pluck / tgt_depth).clamp(0., 1.)
        pluck_prog = (pluck_prog_per * rh_mask).sum(dim = -1) / n_rh
        pluck_min_prog = where(rh_mask > 0.5, pluck_prog_per, torch.ones_like(pluck_prog_per)).min(dim = -1).values
        pluck_hit = soft_step(q_pluck - PLUCK_THRESH, 1800., differentiable)
        pluck_hit_frac = (pluck_hit * rh_mask).sum(dim = -1) / n_rh

        rh_graze_ind = (
            ((q_pluck - 0.0010) / (PLUCK_MUTE_THRESH - 0.0010 + 0.0006)).clamp(0., 1.)
            if differentiable else (q_pluck >= PLUCK_MUTE_THRESH).float()
        )
        if differentiable:
            str_lh_x_soft = torch.exp(-(lh_dx / 0.0075).square())
            str_lh_ready = (1. - lh_mask) + lh_mask * (fret_sealed * str_lh_x_soft)
            all_fret_ok = (1. - lh_mask + lh_mask * fret_sealed).prod(dim = -1)
            all_lh_open_ok = (1. - lh_forbid + lh_forbid * (1. - lh_graze_ind)).prod(dim = -1)
            lh_x_ok = (1. - lh_mask + lh_mask * torch.exp(-(lh_dx / 0.0065).square())).prod(dim = -1)
            all_pluck_ok = (1. - rh_mask + rh_mask * pluck_hit).prod(dim = -1)
            all_rh_open_ok = (1. - rh_forbid + rh_forbid * (1. - rh_graze_ind)).prod(dim = -1)
        else:
            str_lh_x_ok = (lh_dx < 0.0070) | (lh_mask < 0.5)
            str_lh_ready_x = (lh_dx < 0.0085) | (lh_mask < 0.5)
            lh_x_ok = str_lh_x_ok.all(dim = -1).float()
            str_lh_ready = (((fret_sealed >= 0.5) & str_lh_ready_x) | (lh_mask < 0.5)).float()
            all_fret_ok = ((fret_sealed >= 0.5) | (lh_mask < 0.5)).all(dim = -1).float()
            all_lh_open_ok = ((q_fret < FRET_MUTE_LO) | (lh_forbid < 0.5)).all(dim = -1).float()
            all_pluck_ok = ((pluck_hit >= 0.5) | (rh_mask < 0.5)).all(dim = -1).float()
            all_rh_open_ok = ((q_pluck < PLUCK_MUTE_THRESH) | (rh_forbid < 0.5)).all(dim = -1).float()

        premature_pluck_pen = rh_act * w.premature_pluck * (pluck_hit * (1. - str_lh_ready) * lh_mask * rh_mask).sum(dim = -1)

        # Pull RH plucking fingers directly INTO target pluck depth (z_top - tgt_depth) on pluck steps
        rh_eff_tips = tips[b_idx, 1, rh_fin]            # (B, 6, 3)
        rh_tgt_xyz = world_plucks.clone()               # (B, 6, 3)
        rh_tgt_xyz[..., 2] = rh_tgt_xyz[..., 2] - tgt_depth
        rh_dist_yz = safe_norm(rh_eff_tips[..., 1:] - rh_tgt_xyz[..., 1:])
        rh_reach = (torch.exp(-rh_dist_yz / 0.015) * rh_mask).sum(dim = -1) / n_rh

        # On hover steps (rh_act == 0), track guitar dy/dz cleanly 12 mm above the IMMEDIATELY UPCOMING plucked strings
        hov_rh_mask = self.hover_rh_pluck[step_c]
        hov_rh_fin = self.hover_rh_finger[step_c]
        n_hov_rh = hov_rh_mask.sum(dim = -1).clamp(min = 1.)
        hov_rh_tips = tips[b_idx, 1, hov_rh_fin]
        rh_hov_xyz = world_plucks.clone()
        rh_hov_xyz[..., 2] = rh_hov_xyz[..., 2] + 0.012
        rh_hov_dist = safe_norm(hov_rh_tips[..., 1:] - rh_hov_xyz[..., 1:])
        rh_hover_align = (1. - rh_act) * ((torch.exp(-rh_hov_dist / 0.018) * hov_rh_mask).sum(dim = -1) / n_hov_rh)

        rh_open_pen = extra_boost * w.rh_open_clear * (
            130. * ((q_pluck - 0.0008).clamp(min = 0.) * rh_forbid).sum(dim = -1)
            + 0.55 * (rh_graze_ind * rh_forbid).sum(dim = -1)
        )
        # Smooth Z-clearance keeping non-plucking RH fingers (especially idle thumb p over E2) cleanly above strings
        rh_idle_mask = 1. - self.cur_rh_fin_mask[step_c]
        z_clear_rh = world_plucks[:, :, 2].mean(dim = -1, keepdim = True) + 0.009
        rh_idle_pen = w.rh_idle_clear * ((z_clear_rh - tips[:, 1, :, 2]).clamp(min = 0.) * rh_idle_mask).sum(dim = -1)

        # 3. coupled bimanual polyphonic chord harmony bonus + LH pre-seat urgency before RH plucks
        lh_pre_mult = 1.0 + 0.75 * (1. - rh_act)
        lh_exact = all_fret_ok * all_lh_open_ok * lh_x_ok
        rh_exact = all_pluck_ok * all_rh_open_ok
        harmony = (0.20 + 0.80 * rh_act) * hit_boost * w.bimanual_harmony * (lh_exact * rh_exact)

        # 4. Overpress, prior & action smoothness
        over_pen = w.overpress * ((str_q - self.overpress_depth).clamp(min = 0.) * 240.).sum(dim = -1)
        use_prior_pen = self.use_human_prior and prior_weight > 0.
        reward_prior = (-prior_weight * action_norm.square().mean(dim = 1)) if use_prior_pen else 0.
        reward_smooth = -w.smooth * ((action_cmd - prev_act) / self.act_half).square().mean(dim = 1)

        reward = (
            lh_act * hit_boost * (w.fret_progress * fret_prog + w.fret_min_progress * fret_min_prog + lh_pre_mult * w.fret_seal * fret_seal_frac + w.lh_reach * lh_reach)
            + rh_act * hit_boost * (w.pluck_progress * pluck_prog + w.pluck_min_progress * pluck_min_prog + w.pluck_hit * pluck_hit_frac + w.rh_reach * rh_reach)
            + w.rh_hover_align * rh_hover_align
            + harmony
            + reward_prior
            + reward_smooth
            - lh_open_pen
            - lh_idle_pen
            - rh_open_pen
            - rh_idle_pen
            - premature_pluck_pen
            - over_pen
        )
        # Track bimanual exact chord rate on peak pluck contact steps [onset+1, p_hi)
        if differentiable:
            return reward, 0., 0., 0.
        hit_cnt = (rh_pk * lh_exact * rh_exact).sum().item()
        act_cnt = rh_pk.sum().item()
        err_cnt = (rh_pk * (1. - lh_exact * rh_exact)).sum().item()
        return reward, hit_cnt, act_cnt, err_cnt

    def build_critic_obs(self, step_idx, state, prev_act, world_params, world_fret_stops, world_plucks, kin, obs = None, sim_ctx = None):
        """Asymmetric privileged critic obs: base obs + 20-D sim_ctx + 12-D string deflection margin error."""
        base_obs = obs if exists(obs) else self.build_obs(step_idx, state, prev_act)
        step_c = step_idx.clamp(0, self.total_steps - 1)
        ctx = sim_ctx if exists(sim_ctx) else pack_guitar_sim_context(world_params)
        str_q = state[:, 2 * N_HAND_DOFS:]
        tgt_q = cat((self.cur_lh_mask[step_c], self.cur_rh_pluck[step_c]), dim = -1) * self.target_str_depth
        str_err = ((str_q - tgt_q) * 250.).clamp(-4., 4.)
        return cat((base_obs, ctx, str_err), dim = -1)

    def build_env_tokens(self, step_idx, state):
        """Deployable local guitar string tokens (B, 12, 8) [6 fret rails, 6 pluck rails] for BipartiteContactHead."""
        step_c = step_idx.clamp(0, self.total_steps - 1)
        str_q = state[:, 2 * N_HAND_DOFS:]
        b = step_c.shape[0]
        dev = state.device
        str_ids = tensor([*(i / 5. for i in range(6)), *(i / 5. for i in range(6))], device = dev)
        is_pluck_rail = tensor([0.] * 6 + [1.] * 6, device = dev)
        cur_mask = cat((self.cur_lh_mask[step_c], self.cur_rh_pluck[step_c]), dim = -1)
        nxt_mask = cat((self.next_lh_mask[step_c], self.next_rh_pluck[step_c]), dim = -1)
        fret_norm = cat((self.cur_lh_fret[step_c].float() / float(N_GUITAR_FRETS), zeros((b, 6), device = dev)), dim = -1)
        active_col = cat((
            repeat(self.is_lh_active[step_c], 'b -> b s', s = N_GUITAR_STRINGS),
            repeat(self.is_rh_pluck[step_c], 'b -> b s', s = N_GUITAR_STRINGS)
        ), dim = -1)

        return stack((
            repeat(str_ids, 'd -> b d', b = b),
            repeat(is_pluck_rail, 'd -> b d', b = b),
            (str_q * self.obs_str_scale).clamp(*self.obs_str_clip),
            cur_mask,
            nxt_mask,
            fret_norm,
            active_col,
            repeat(self.time_to_next[step_c], 'b -> b d', d = N_GUITAR_DOFS)
        ), dim = -1)

    def extract_bipartite_contacts(self, step_idx, state):
        """Privileged physical contacts: emb (W, 9) [lh_f1..4, rh_th, rh_f1..4], env (W, 12), pairs (W, 9, 12)."""
        step_c = step_idx.clamp(0, self.total_steps - 1)
        str_q = state[:, 2 * N_HAND_DOFS:]
        w = str_q.shape[0]
        dev = str_q.device
        fret_on = (str_q[:, :N_GUITAR_STRINGS] >= FRET_STOP_THRESH).float()
        pluck_on = (str_q[:, N_GUITAR_STRINGS:] >= PLUCK_THRESH).float()
        env_c = cat((fret_on, pluck_on), dim = -1)      # (W, 12)

        pair_c = zeros((w, 9, N_GUITAR_DOFS), device = dev)
        lh_fin = (self.cur_lh_finger[step_c] - 1).clamp(0, 3)       # 0..3 -> emb 0..3
        rh_fin = (self.cur_rh_finger[step_c] + 4).clamp(4, 8)       # 0..4 -> emb 4..8
        w_idx = arange(w, device = dev)
        for s_i in range(N_GUITAR_STRINGS):
            pair_c[w_idx, lh_fin[:, s_i], s_i] = fret_on[:, s_i]
            pair_c[w_idx, rh_fin[:, s_i], N_GUITAR_STRINGS + s_i] = pluck_on[:, s_i]

        emb_c = (pair_c.sum(dim = -1) > 0.5).float()
        return emb_c, env_c, pair_c

def train_guitar_bc(
    policy,
    sched,
    epochs = 60,
    planner_epochs = 8,
    lr = 3e-3,
    num_worlds = 16,
    batch_size = 512,
    init_q_noise = 0.004,
    act_noise = 0.003,
    seed = 0
):
    model = build_guitar_model()
    extract_fn = (lambda s_idx, st: sched.extract_bipartite_contacts(s_idx, st)) if policy.use_contact_plan else None
    return train_bimanual_bc(
        policy, sched, model,
        hand_dof_start = GUITAR_HAND_DOF_START, n_env_dofs = N_GUITAR_DOFS,
        act_low = GUITAR_ACT_LOW, act_high = GUITAR_ACT_HIGH,
        synergy_fn = guitar_synergy_2h_to_ctrl_40, act_to_norm_fn = guitar_act_to_norm,
        vision_fovy = GUITAR_VISION_FOVY,
        extract_bipartite_fn = extract_fn,
        epochs = epochs, planner_epochs = planner_epochs, lr = lr,
        num_worlds = num_worlds, batch_size = batch_size,
        init_q_noise = init_q_noise, act_noise = act_noise, seed = seed
    )

def evaluate_guitar_in_sim(
    policy,
    sched,
    params,
    gt_events = None,
    render_cameras = (),
    render_width = 480,
    render_height = 368,
    render_stride = 2,
    render_max_steps = 1420
):
    model = build_guitar_model(params = params)
    trace = rollout_guitar(model, params, policy.make_deploy_fn(sched), sched.event_init_a[0], sched.total_steps)
    renders = {
        cam: render_shadow_frames(
            model, trace.qpos, camera = cam,
            width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
        )
        for cam in render_cameras
    }
    score, phys_state = evaluate_guitar_performance(
        trace.qpos, default(gt_events, sched.events), guitar_params = params
    )
    return GuitarSimEvalResult(trace.qpos, trace.string_q, phys_state, score, renders)

class GuitarPPOTrainer(BasePPOTrainer):
    """Parallel Metal GPU PPO trainer for Bimanual Shadow Hands Classical Guitar."""
    lr = 5.0e-4
    critic_lr_mult = 1.6
    min_lr_frac = 0.25
    ppo_epochs = 4
    prior_weight = 0.015
    ent_coef = 0.00008
    log_prefix = 'GuitarRL'
    hit_metric_key = 'exact_rate'
    err_metric_key = 'err_rate'
    hit_log_label = 'chord'
    err_log_label = 'err'
    err_log_fmt = '5.1f'

    def __init__(
        self,
        policy,
        sched,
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
        model = build_guitar_model()
        self._setup_rl(
            policy = policy, sched = sched, sim_center = sim_center, dr = dr,
            model = model, kin = GuitarKinematics(model),
            scratch_pose_2h = cat((GUITAR_NEUTRAL_LH, GUITAR_NEUTRAL_RH)),
            contact_spec = GUITAR_CONTACT_SPEC, critic_obs_dim = GUITAR_CRITIC_OBS_DIM,
            vision_fovy = GUITAR_VISION_FOVY, edits = edits,
            default_target_ang = sched.target_str_depth, init_log_std = init_log_std,
            supermimic_cotrainer = supermimic_cotrainer, contact_head = contact_head, seed = seed
        )

    def _sample_world_params(self):
        world_params = sample_guitar_world_params(self.sim_center, self.dr, self.nworld, gen = self.gen)
        apply_guitar_world_params_to_engine(self.engine, self.model, world_params)
        return world_params

    def _eval_in_sim(self):
        return evaluate_guitar_in_sim(self.policy, self.sched, self.sim_center)

    def collect_rollout(self, world_params):
        w = self.nworld
        horizon = self.horizon
        total_steps = self.sched.total_steps
        dev = self.policy.device
        world_fret_stops = _transform_guitar_targets(self.sched.fret_stop_world, world_params)
        world_plucks = _transform_guitar_targets(self.sched.pluck_world, world_params)
        finger_bias = world_params['finger_bias']
        latency = world_params['latency']
        record_wm = exists(self.cotrainer)
        sim_ctx = pack_guitar_sim_context(world_params) if (self.asymmetric_critic or record_wm) else None

        chosen = torch.multinomial(self.event_probs, w, replacement = True, generator = self.gen)
        step_cur = self.sched.event_start_steps[chosen].clamp(max = max(0, total_steps - horizon - 1))

        if self.sched.use_human_prior:
            base_init = self.sched.event_init_a[chosen]
            init_noise = self.prior_init_noise
        else:
            base_init = repeat(self.scratch_pose_2h, 'a -> w a', w = w)
            init_noise = self.scratch_init_noise

        a0 = (base_init + torch.randn((w, N_GUITAR_ACT), generator = self.gen) * init_noise).clamp(GUITAR_ACT_LOW, GUITAR_ACT_HIGH)
        q0 = zeros((w, self.model.nq))
        q0[:, GUITAR_HAND_DOF_START:] = guitar_synergy_2h_to_ctrl_40(a0)
        self.engine.set_state(to_numpy(q0), to_numpy(zeros((w, self.model.nv))))

        delay_buf = ActionDelayBuffer(a0, latency)
        prev_act = a0.clone()
        steps_buf = []
        wm_buf = []
        critic_obs_buf, vis_buf, env_buf, plan_buf = [], [], [], []
        emb_c_buf, env_c_buf, pair_c_buf = [], [], []
        hit_steps = active_steps = err_steps = 0.
        record_bipartite = exists(self.contact_head) or self.policy.use_contact_plan
        record_vis = exists(self.vis_rig)
        init_emb = init_env = None

        with temp_eval(self.policy), torch.no_grad():
            state = _pack_guitar_state(*(to_tensor(arr) for arr in self.engine.get_state()))
            if record_bipartite:
                init_emb, init_env, _ = self.sched.extract_bipartite_contacts(step_cur, state)

            for step_i in range(horizon):
                obs_state = state
                if self.dr.obs_noise_std > 0.:
                    obs_state = state.clone()
                    noise_shape = (w, N_HAND_DOFS)
                    q_std = self.dr.obs_noise_std
                    obs_state[:, :N_HAND_DOFS] += torch.randn(noise_shape, generator = self.gen) * q_std
                    obs_state[:, N_HAND_DOFS : 2 * N_HAND_DOFS] += torch.randn(noise_shape, generator = self.gen) * (q_std * self.vel_noise_mult)

                obs = self.sched.build_obs(step_cur, obs_state, prev_act)
                c_obs = (
                    self.sched.build_critic_obs(
                        step_cur, state, prev_act, world_params, world_fret_stops, world_plucks, self.kin,
                        obs = obs, sim_ctx = sim_ctx
                    )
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
                ctrl = guitar_synergy_2h_to_ctrl_40(delayed_act, finger_bias_10 = finger_bias)
                self.engine.step(ctrl = to_engine_ctrl(ctrl), substeps = SUBSTEPS)
                next_state = _pack_guitar_state(*(to_tensor(arr) for arr in self.engine.get_state()))

                if record_wm:
                    wm_buf.append((state, next_state, delayed_act, prev_act, step_cur))

                if record_bipartite:
                    ec, vc, pc = self.sched.extract_bipartite_contacts(step_cur, next_state)
                    emb_c_buf.append(ec); env_c_buf.append(vc); pair_c_buf.append(pc)
                    env_buf.append(env_tok)
                if self.policy.use_contact_plan:
                    plan_buf.append(pv.cpu())
                if self.asymmetric_critic:
                    critic_obs_buf.append(c_obs)
                if record_vis:
                    vis_buf.append(vis_obs)

                rew, hits, actives, errs = self.sched.compute_reward(
                    step_cur, next_state, world_fret_stops, world_plucks, self.kin, act_cmd, prev_act,
                    act_norm, self.edit_tensors, prior_weight = self.prior_weight
                )
                steps_buf.append((obs, act_norm, logp, val, rew, full((w,), float(step_i == horizon - 1))))

                hit_steps += hits
                active_steps += actives
                err_steps += errs
                state = next_state
                prev_act = act_cmd
                step_cur = (step_cur + 1).clamp(max = total_steps - 1)

            final_obs = self.sched.build_obs(step_cur, state, prev_act)
            final_cobs = (
                self.sched.build_critic_obs(
                    step_cur, state, prev_act, world_params, world_fret_stops, world_plucks, self.kin,
                    obs = final_obs, sim_ctx = sim_ctx
                )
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
                sim_ctx = sim_ctx,
                world_targets = (world_fret_stops, world_plucks),
                latency = latency
            )
        return batch, wm_rollout, hit_steps / max(1., active_steps), err_steps / max(1., active_steps)

def train_guitar_ppo(policy, sched, sim_center, dr, iters = 65, **kwargs):
    return GuitarPPOTrainer(policy, sched, sim_center, dr, **kwargs).train(iters = iters)
