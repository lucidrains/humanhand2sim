from __future__ import annotations

import math
import time
import copy
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, NamedTuple
from dataclasses import asdict, dataclass, field, replace

# pytorch

import torch
from torch import Tensor, arange, cat, full, is_tensor, linspace, ones, stack, tensor, where, zeros
from torch.nn import Module
import torch.nn.functional as F

# einops, einx & tensor utilities

import einx
from einops import einsum, rearrange, reduce, repeat
from torch_einops_utils import (
    batched_index_select,
    pad_left_at_dim,
    pad_or_truncate_at_dim,
    shift_right,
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
import mlx.core as mx
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mujoco_warp.mps.robot import BatchedEngine

# humanhand2sim core & audio

from humanhand2sim.contact import BipartiteContactHead, BipartiteContactSpec
from humanhand2sim.humanhand2sim import (
    ActionDelayBuffer,
    BimanualHandTracker,
    CTRL_DT,
    DIM_SIM_CONTEXT,
    ExtraContact,
    FailureDigest,
    MissedEvent,
    N_ACT,
    N_ACT_1H,
    N_DOFS_1H,
    N_FINGERS,
    N_FINGERS_TOTAL,
    N_HANDS,
    PITCH_NAMES,
    RolloutBatch,
    SIM_DT,
    SUBSTEPS,
    ScoreEval,
    ShadowHandSceneBuilder,
    ShadowKinematics,
    ShadowVisionRig,
    SignalExtractor,
    SimEditConfig,
    TEMPLATE_ENV,
    _coerce_signal_reports,
    apply_body_world_params_to_engine,
    apply_overrides,
    apply_proposal_to_edits,
    cosine_anneal,
    default,
    divisible_by,
    exists,
    find_local_peaks_1d,
    gaussian_smooth_1d,
    interp_1d,
    load_video_frames,
    make_generator,
    match_onsets,
    ppo_step_update,
    render_shadow_frames,
    rollout_bimanual,
    run_quiet,
    safe_norm,
    synergy_1h_to_ctrl_20,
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
    extract_microphone_f0,
    hz_to_midi,
    midi_to_hz,
    write_wav
)

# domain constants: 4 strings (G3, D4, A4, E5) + arched bridge + bow

N_STRINGS = 4
N_VIOLIN_DOFS = 2 * N_STRINGS               # [0:4] fingerboard stops, [4:8] sounding-point bow contacts
VIOLIN_HAND_DOF_START = N_VIOLIN_DOFS
N_RH_VIOLIN_DOFS = N_DOFS_1H + 1            # 21 RH DOFs: tx, ty, tz, rh_roll (forearm string-crossing), WRJ2/1, 15 finger DOFs
N_VIOLIN_HAND_CTRL = N_DOFS_1H + N_RH_VIOLIN_DOFS  # 41 actuated hand/arm DOFs (LH 20 + RH 21)
N_BOW_PASSIVE_DOFS = 1                      # 1 passive compliant Tourte bow-hold pitch joint (rh_bow_pitch)
N_VIOLIN_STATE_HAND = N_VIOLIN_HAND_CTRL + N_BOW_PASSIVE_DOFS  # 42 non-string DOFs: qpos[8:50] (nq=50, nv=50, nu=41)

STRING_NAMES = ('G3', 'D4', 'A4', 'E5')
STRING_OPEN_MIDI = (55, 62, 69, 76)
STRING_OPEN_HZ = tuple(midi_to_hz(m) for m in STRING_OPEN_MIDI)
STRING_VIS_RAD = (0.00125, 0.00105, 0.00088, 0.00072)

VIOLIN_MIDI_START = 55                      # G3
VIOLIN_MIDI_END = 88                        # E6 (34 semitones across all 4 strings)
N_VIOLIN_NOTES = VIOLIN_MIDI_END - VIOLIN_MIDI_START + 1
VIOLIN_NOTE_NAMES = tuple(
    f'{PITCH_NAMES[m % 12]}{(m // 12) - 1}'
    for m in range(VIOLIN_MIDI_START, VIOLIN_MIDI_END + 1)
)
VIOLIN_NOTE_TO_IDX = {name: idx for idx, name in enumerate(VIOLIN_NOTE_NAMES)}

# 4/4 full-size violin geometry in violin_frame local coordinates (meters)

VIOLIN_FRAME_POS = (0.0, 0.02, 0.12)
BRIDGE_X = -0.095
SOUNDING_X = -0.068                         # 27 mm from bridge toward fingerboard
NUT_X = 0.233
VIOLIN_SCALE_LEN = NUT_X - BRIDGE_X         # 0.328 m (exact 4/4 violin vibrating length)
FB_START_X = -0.032
FB_END_X = NUT_X
FB_CENTER_X = 0.5 * (FB_START_X + FB_END_X)
FB_HALF_LEN = 0.5 * (FB_END_X - FB_START_X)
FB_SURFACE_Z = 0.024
FB_STRING_Z = 0.029

# Fingerboard string Y offsets (G3 at +Y back -> E5 at -Y front, 16 mm pitch)
FB_STRING_Y = (0.024, 0.008, -0.008, -0.024)
TAIL_STRING_Y = (0.012, 0.004, -0.004, -0.012)

# Arched bridge sounding-point profile at SOUNDING_X:
# 4 strings on a circular arc of radius R_arch at angles (-27, -9, +9, +27) deg
# Arch drop to neighbor = 0.105 * (1 - cos 18 deg) = 5.14 mm -> crisp single-string selectivity
BRIDGE_ARCH_R = 0.105
BRIDGE_ARCH_PEAK_Z = 0.044
BRIDGE_ARCH_Z0 = BRIDGE_ARCH_PEAK_Z - BRIDGE_ARCH_R
STRING_BOW_ANGLES_DEG = (-27., -9., 9., 27.)
STRING_BOW_ANGLES_RAD = tuple(math.radians(a) for a in STRING_BOW_ANGLES_DEG)

# Contact & physical sensor thresholds (meters of slide deflection)
STOP_COL_RAD = 0.0072
BOW_COL_RAD = 0.0072
BOW_HAIR_RAD = 0.0048
STRING_STOP_THRESH = 0.0030                 # 3.0 mm fingerboard string press
STRING_STOP_RELEASE = 0.0014
BOW_CONTACT_THRESH = 0.0022                 # 2.2 mm bow-string normal deflection
BOW_CONTACT_RELEASE = 0.0010
BOW_OVERPRESS_THRESH = 0.0068               # 6.8 mm Schelleng maximum-force threshold (above -> aperiodic rosin crunch/screech!)
BOW_SPEED_THRESH = 0.075                    # m/s minimum Helmholtz slip-stick bow speed (Schelleng turnaround floor)

# Real 60g François Tourte violin bow held by the right Shadow Hand in perpendicular violinist orientation:
# In rh_palm local frame (-90 deg forearm Z rotation): +X = world +Y (frog->tip), +Y = world +Z (up), +Z = world +X (toward violin).
# The 4 fingertips (Index=+33mm .. Pinky=-33mm) drape directly over the stick while Thumb opposes the frog underneath/behind!
BOW_PIVOT_LOCAL_POS = (0.000, -0.088, 0.125)
BOW_HAIR_LOCAL_Y = -0.016                   # horsehair ribbon 16 mm below pernambuco stick
BOW_HAIR_X0 = -0.018                        # hair start at ebony frog ferrule
BOW_HAIR_X1 = 0.502                         # hair end at ivory tip head (52 cm active horsehair)

# Bimanual Shadow Hand mount base positions in world frame
VIOLIN_HAND_BASE_POS = (
    (0.140, -0.408, 0.276),                 # lh_mount (fingerboard hand)
    (-0.440, -0.245, 0.264)                 # rh_mount (perpendicular violinist bow arm approaching from bridge/body side -X)
)

# 28-D violin action bounds:
# Left hand [0:14]:  [0:3] slide | [3] WRJ2 | [4] THJ5 | [5:9] abduct | [9] THJ4 | [10:14] finger press
# Right hand [14:28]: [0:3] slide (tx=sounding, ty=bow stroke, tz=elevation) | [3] WRJ2 (bow yaw) |
#                     [4] rh_roll (symmetric forearm pronation bow-plane crossing!) | [5:9] grip spread |
#                     [9] THJ4 (thumb frog clamp) | [10:14] FF/MF/RF/LF bow-stick balance & pronation

VIOLIN_ACT_LOW_LH = tensor([-0.20, -0.10, -0.055, -0.35, -0.65, -0.32, -0.32, -0.32, -0.32, 0., -0.25, -0.25, -0.25, -0.25])
VIOLIN_ACT_HIGH_LH = tensor([0.16, 0.10, 0.065, 0.17, 0.85, 0.32, 0.32, 0.32, 0.32, 1.18, 1.05, 1.05, 1.05, 1.05])
VIOLIN_NEUTRAL_LH = tensor([0., 0., 0.012, 0., 0.10, 0., 0., 0., 0., 0.06, 0.34, 0.34, 0.34, 0.34])

VIOLIN_ACT_LOW_RH = tensor([-0.06, -0.22, -0.260, -0.35, -0.64, -0.25, -0.25, -0.25, -0.25, 0.05, 0.05, 0.05, 0.05, 0.05])
VIOLIN_ACT_HIGH_RH = tensor([0.06, 0.22, 0.260, 0.16, 0.64, 0.25, 0.25, 0.25, 0.25, 1.20, 1.25, 1.25, 1.25, 1.25])
VIOLIN_NEUTRAL_RH = tensor([0., 0., 0.025, 0., 0., 0., 0., 0., 0., 1.16, 0.80, 0.78, 0.82, 0.90])

VIOLIN_ACT_LOW = cat((VIOLIN_ACT_LOW_LH, VIOLIN_ACT_LOW_RH))
VIOLIN_ACT_HIGH = cat((VIOLIN_ACT_HIGH_LH, VIOLIN_ACT_HIGH_RH))
VIOLIN_ACT_MID = 0.5 * (VIOLIN_ACT_LOW + VIOLIN_ACT_HIGH)
VIOLIN_ACT_HALF = 0.5 * (VIOLIN_ACT_HIGH - VIOLIN_ACT_LOW)

# Actuator index groups in 41-D violin hand ctrl (LH [0:20], RH [20:41] with rh_roll at idx 23)
VIOLIN_WRIST_ACT_IDXS = tensor([0, 1, 2, 3, 4, 20, 21, 22, 23, 24, 25], dtype = torch.long)
VIOLIN_FINGER_ACT_IDXS = tensor([*range(5, 20), *range(26, 41)], dtype = torch.long)

# 10 bias DOFs in 41-D hand ctrl:
# LH [0:5]: thumb & 4 finger press joints (THJ4, FFJ3, MFJ3, RFJ3, LFJ3)
# RH [5:10]: forearm bow-plane (rh_roll=23) & 4 bow-hold finger balance joints (FFJ3, MFJ3, RFJ3, LFJ3)
VIOLIN_BIAS_DOFS_10 = tensor([18, 6, 9, 12, 15, 23, 27, 30, 33, 36], dtype = torch.long)

VIOLIN_DIM_STATE = N_VIOLIN_STATE_HAND * 2 + N_VIOLIN_DOFS
# obs: q_hand+bow(42) + dq_hand+bow(42) + prev_act(28) + violin_q(8) + lh_task(10) + rh_task(10) + ret_now/d1/d2(84) = 224
VIOLIN_OBS_DIM = VIOLIN_DIM_STATE + N_ACT + N_HANDS * 10 + N_ACT * 3
VIOLIN_PRIV_DIM = DIM_SIM_CONTEXT + 12
VIOLIN_CRITIC_OBS_DIM = VIOLIN_OBS_DIM + VIOLIN_PRIV_DIM
VIOLIN_VISION_FOVY = (32., 34.)
VIOLIN_STR_OFFSETS = (-1, 0, 1)
VIOLIN_CONTACT_SPEC = BipartiteContactSpec(
    num_emb = 6,
    num_env = 6,
    env_dim = 8,
    competitive_groups = ((0, 1, 2), (3, 4, 5))
)

VIOLIN_PARAM_BOUNDS = (
    ('violin_dx', -0.025, 0.025),
    ('violin_dy', -0.025, 0.025),
    ('violin_dz', -0.015, 0.015),
    ('violin_yaw', -0.08, 0.08),
    ('string_stiffness_scale', 0.35, 3.0),
    ('string_damping_scale', 0.35, 3.0),
    ('wrist_kp_scale', 0.35, 2.0),
    ('finger_kp_scale', 0.35, 2.0),
    ('hand_damping_scale', 0.35, 2.5)
)
VIOLIN_GLOBAL_KEYS = tuple(key for key, _, _ in VIOLIN_PARAM_BOUNDS)

# violin physics params, domain randomization & Metal GPU world tables

@dataclass
class ViolinPhysicsParams:
    violin_dx: float = 0.
    violin_dy: float = 0.
    violin_dz: float = 0.
    violin_yaw: float = 0.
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
class ViolinDomainRandRange:
    violin_dx: float = 0.0025
    violin_dy: float = 0.0025
    violin_dz: float = 0.0018
    violin_yaw: float = 0.008
    string_stiffness_scale: float = 0.25
    string_damping_scale: float = 0.20
    wrist_kp_scale: float = 0.20
    finger_kp_scale: float = 0.20
    hand_damping_scale: float = 0.20
    finger_bias_std: float = 0.015
    latency_choices: tuple[int, ...] = (0, 1)
    obs_noise_std: float = 0.0012

    @classmethod
    def zero(cls):
        return cls(**{key: 0. for key in VIOLIN_GLOBAL_KEYS}, finger_bias_std = 0., latency_choices = (0,), obs_noise_std = 0.)

    def scaled(self, factor, latency_choices = None):
        updates = {key: getattr(self, key) * factor for key in VIOLIN_GLOBAL_KEYS}
        return replace(
            self,
            **updates,
            finger_bias_std = self.finger_bias_std * factor,
            latency_choices = default(latency_choices, self.latency_choices)
        )

DEFAULT_REAL_VIOLIN_PARAMS = ViolinPhysicsParams(
    violin_dx = 0.0046,
    violin_dy = 0.0038,
    violin_dz = -0.0030,
    violin_yaw = 0.011,
    string_stiffness_scale = 1.72,
    string_damping_scale = 1.42,
    wrist_kp_scale = 0.76,
    finger_kp_scale = 0.66,
    hand_damping_scale = 1.35,
    action_latency = 1,
    # LH [0:5]: 5 finger press biases; RH [5]: forearm bow-plane bias (-0.016 rad = ~4.2mm shift at strings!), [6:10]: 4-finger bow-hold biases
    finger_bias = (0.036, -0.048, 0.038, -0.045, 0.042, -0.016, -0.038, 0.032, -0.040, 0.035),
    obs_noise_std = 0.0009
)

def sample_violin_world_params(center, dr, nworld, gen = None):
    batch = dict()
    for key, lo, hi in VIOLIN_PARAM_BOUNDS:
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

def apply_violin_world_params_to_engine(engine, model, params_batch, act_prm_width = 6):
    apply_body_world_params_to_engine(
        engine, model, params_batch,
        body_name = 'violin_frame', n_env_dofs = N_VIOLIN_DOFS, n_hand_dofs = N_VIOLIN_HAND_CTRL,
        pose_keys = ('violin_dx', 'violin_dy', 'violin_dz', 'violin_yaw'),
        stiff_key = 'string_stiffness_scale', damp_key = 'string_damping_scale',
        wrist_act_idxs = VIOLIN_WRIST_ACT_IDXS, finger_act_idxs = VIOLIN_FINGER_ACT_IDXS,
        act_prm_width = act_prm_width
    )

# violin acoustic geometry & 28-D -> 40-D bimanual synergy mapping

def stop_distance_from_nut(semitones):
    """Exact acoustic stop distance from nut along 4/4 vibrating string length L_0."""
    return VIOLIN_SCALE_LEN * (1. - 2. ** (-semitones / 12.))

def stop_x_local(semitones):
    """Local X coordinate in violin_frame for a note stopped `semitones` above open string."""
    return NUT_X - stop_distance_from_nut(semitones)

def midi_to_string_stop(midi, prev_string = None):
    """Map MIDI pitch (55..88) to ergonomic violin (string_idx 0..3, semitones 0..12, finger_hint 0..4)."""
    best = None
    for s_idx, open_m in enumerate(STRING_OPEN_MIDI):
        semi = midi - open_m
        if 0 <= semi <= (12 if s_idx == 3 else 7):
            # Prefer first position (0..7) on natural string, minor hysteresis for previous string
            pos_cost = 0. if semi <= 7 else (semi - 7) * 1.2
            open_bonus = -0.3 if semi == 0 else 0.
            switch_cost = 0. if (prev_string is None or s_idx == prev_string) else 0.15
            cost = pos_cost + open_bonus + switch_cost
            cand = (cost, s_idx, semi)
            if best is None or cand < best:
                best = cand

    if best is None:
        s_idx = 0 if midi < STRING_OPEN_MIDI[0] else 3
        semi = max(0, min(12, midi - STRING_OPEN_MIDI[s_idx]))
    else:
        _, s_idx, semi = best

    # Ergonomic violin fingering: 0=open string (hover), 1=index (1-2 semi), 2=middle (3-4), 3=ring (5-6), 4=pinky (7+)
    if semi == 0:
        finger = 0
    elif semi <= 2:
        finger = 1
    elif semi <= 4:
        finger = 2
    elif semi <= 6:
        finger = 3
    elif semi == 7:
        finger = 4
    elif semi <= 9:
        finger = 4                          # authentic extended 4th finger (e.g. C#6 in Vivaldi Spring without big shift!)
    else:
        finger = 4
    return s_idx, semi, finger

def violin_layout():
    """Return nominal world-frame fingerboard string geometry and arched sounding-point geometry."""
    base = tensor(VIOLIN_FRAME_POS, dtype = torch.float32)
    fb_y = tensor(FB_STRING_Y, dtype = torch.float32)
    fb_z = full((N_STRINGS,), FB_STRING_Z, dtype = torch.float32)

    bow_angles = tensor(STRING_BOW_ANGLES_RAD, dtype = torch.float32)
    bow_y = -BRIDGE_ARCH_R * bow_angles.sin()
    bow_z = BRIDGE_ARCH_Z0 + BRIDGE_ARCH_R * bow_angles.cos()
    bow_pos_local = stack((full((N_STRINGS,), SOUNDING_X), bow_y, bow_z), dim = -1)
    bow_axis = stack((zeros(N_STRINGS), bow_angles.sin(), -bow_angles.cos()), dim = -1)
    bow_tangent = stack((zeros(N_STRINGS), bow_angles.cos(), bow_angles.sin()), dim = -1)

    # Precompute nominal world 3D stop positions for all 34 violin notes (G3..E6)
    note_string = zeros(N_VIOLIN_NOTES, dtype = torch.long)
    note_semi = zeros(N_VIOLIN_NOTES, dtype = torch.long)
    note_finger = zeros(N_VIOLIN_NOTES, dtype = torch.long)
    note_stop_pos = zeros((N_VIOLIN_NOTES, 3), dtype = torch.float32)

    for idx in range(N_VIOLIN_NOTES):
        s_idx, semi, finger = midi_to_string_stop(VIOLIN_MIDI_START + idx)
        note_string[idx] = s_idx
        note_semi[idx] = semi
        note_finger[idx] = finger
        x_loc = stop_x_local(semi) if semi > 0 else NUT_X
        # Top contact surface of string-stop capsule so fingertips press downward onto the top of the string
        note_stop_pos[idx] = base + tensor([x_loc, FB_STRING_Y[s_idx], FB_STRING_Z + STOP_COL_RAD + 0.0046])

    return dict(
        frame_pos = base,
        fb_y_world = base[1] + fb_y,
        fb_z_world = base[2] + fb_z,
        fb_x_bounds = (base[0].item() + FB_START_X, base[0].item() + FB_END_X),
        nut_x_world = base[0].item() + NUT_X,
        bridge_x_world = base[0].item() + BRIDGE_X,
        sounding_x_world = base[0].item() + SOUNDING_X,
        bow_pos_local = bow_pos_local,
        bow_pos_world = base + bow_pos_local,
        bow_angles_rad = bow_angles,
        bow_axis = bow_axis,
        bow_tangent = bow_tangent,
        note_string = note_string,
        note_semi = note_semi,
        note_finger = note_finger,
        note_stop_pos = note_stop_pos
    )

def violin_act_to_norm(action):
    act = to_tensor(action)
    return ((act - VIOLIN_ACT_MID.to(act.device)) / VIOLIN_ACT_HALF.to(act.device)).clamp(-1., 1.)

def violin_synergy_rh_to_ctrl_21(
    action_14,
    finger_flex_bases = (0.45, 0.49, 0.37, 0.05),
    finger_flex_slopes = (0.34, 0.34, 0.34, 0.28),
    finger_flex_bounds = (0.05, 1.25),
    thumb_ref_j4 = 1.16,
    thumb_base_j5 = 0.80,
    thumb_flex_j2 = -0.16,
    wrj1_tilt = 0.
):
    """Map 14-D bow-hand synergy ([0:3] slide, [3] WRJ2, [4] rh_roll bow-plane, [5:9] spread, [9] THJ4, [10:14] 4-finger bow hold) -> 21-D RH ctrl."""
    act = action_14 if is_tensor(action_14) else to_tensor(action_14)
    # 21-D RH order: tx, ty, tz, rh_roll, WRJ2, WRJ1, FF(3), MF(3), RF(3), LF(3), TH(3)
    arm_wrist = cat((
        act[..., :3],
        act[..., 4:5],
        act[..., 3:4],
        torch.full_like(act[..., :1], wrj1_tilt)
    ), dim = -1)

    grip = act[..., 10:14]
    bases = tensor(finger_flex_bases, dtype = act.dtype, device = act.device)
    slopes = tensor(finger_flex_slopes, dtype = act.dtype, device = act.device)
    # Finger-length-compensated violinist arch: all 4 fingertips align cleanly over the octagonal bow stick!
    flex = (bases + slopes * grip.clamp(min = 0.)).clamp(*finger_flex_bounds)
    # When opening hand (grip < 0.20), smoothly extend distal phalanges clear of stick
    open_scale = ((grip - 0.05) / 0.25).clamp(0., 1.)
    flex = flex * open_scale + 0.10 * (1. - open_scale)
    fingers = rearrange(stack((act[..., 5:9], grip, flex), dim = -1), '... f j -> ... (f j)')

    th_press = act[..., 9:10]
    th_frac = (th_press / thumb_ref_j4).clamp(0., 1.10)
    thumb = cat((th_frac * thumb_base_j5, th_press, th_frac * thumb_flex_j2), dim = -1)
    return cat((arm_wrist, fingers, thumb), dim = -1)

def violin_synergy_2h_to_ctrl_41(action_28, finger_bias_10 = None):
    act = action_28 if is_tensor(action_28) else to_tensor(action_28)
    ctrl_lh = synergy_1h_to_ctrl_20(act[..., :N_ACT_1H])
    ctrl_rh = violin_synergy_rh_to_ctrl_21(act[..., N_ACT_1H:])
    ctrl = cat((ctrl_lh, ctrl_rh), dim = -1)

    if exists(finger_bias_10):
        bias = finger_bias_10 if is_tensor(finger_bias_10) else to_tensor(finger_bias_10)
        ctrl = ctrl.clone()
        ctrl[..., VIOLIN_BIAS_DOFS_10.to(ctrl.device)] += bias.to(dtype = ctrl.dtype, device = ctrl.device)

    return ctrl

violin_synergy_2h_to_ctrl = violin_synergy_2h_to_ctrl_41

# Menagerie bimanual Shadow Hands + 4/4 violin + bow MJCF builder

class ViolinSceneBuilder(ShadowHandSceneBuilder):
    lh_forearm_tilt_deg = -6.
    rh_roll_kp = 110.0                      # crisp critically-damped forearm pronation string-crossing servo
    rh_roll_damp = 2.40
    rh_roll_range = '-0.65 0.65'
    rh_wrist_kp = 60.0
    rh_wrist_damp = 1.60
    arm_base_kp = 960.
    rh_arm_base_kp = 1800.                  # crisp bow-arm elevation servo for clean bariolage string crossings
    lh_arm_damp = 58.                       # critically damped left hand (zeta~1.04) eliminates shift overshoot & pitch wobble
    rh_arm_damp = 56.                       # critically damped bow arm tracks rapid string crossings cleanly
    bow_pitch_stiffness = 0.38              # soft thumb-crease fulcrum (0 fake offset: 60g gravity alone drops tip -13 deg!)
    bow_pitch_damping = 0.075
    stop_stiffness = 120.
    stop_springref = -0.0014
    stop_damping = 2.6
    bow_stiffness = 130.
    bow_springref = -0.0014
    bow_damping = 2.6
    lh_slide_specs = (('tx', '1 0 0', '-0.20 0.16'), ('ty', '0 1 0', '-0.10 0.10'), ('tz', '0 0 1', '-0.055 0.065'))
    rh_slide_specs = (('tx', '1 0 0', '-0.06 0.06'), ('ty', '0 1 0', '-0.22 0.22'), ('tz', '0 0 1', '-0.260 0.260'))
    cam_top = ((0.02, -0.10, 0.78), (0.02, -0.02, 0.14))
    cam_hero = ((0.06, -0.44, 0.74), (0.01, -0.02, 0.15))

    def _forearm_quat_for_tilt(self, tilt_deg):
        rot_palm = tensor([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]], dtype = torch.float64)
        rot_wz = tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype = torch.float64)
        rad = math.radians(tilt_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_tilt = tensor([[1., 0., 0.], [0., c, -s], [0., s, c]], dtype = torch.float64)
        quat = np.zeros(4, dtype = np.float64)
        mujoco.mju_mat2Quat(quat, to_numpy(rot_tilt @ rot_palm @ rot_wz.T).reshape(-1))
        return ' '.join(f'{v:.6f}' for v in quat)

    def _attach_bow_to_rh_palm(self, mount):
        palm = mount.find(".//body[@name='rh_palm']")
        assert exists(palm), 'rh_palm not found in right_hand.xml'

        # 60g Tourte violin bow on a passive compliant fulcrum (rh_bow_pitch, springref=0.0);
        # real gravity drops the tip -13 deg when fingers open, requiring active 5-finger contacts (32 <-> 16).
        bx, by, bz = BOW_PIVOT_LOCAL_POS
        bow = ET.SubElement(palm, 'body', dict(name = 'rh_bow', pos = f'{bx:.4f} {by:.4f} {bz:.4f}'))
        ET.SubElement(bow, 'joint', dict(
            name = 'rh_bow_pitch', type = 'hinge', axis = '0 0 1', range = '-0.34 0.34',
            limited = 'true', stiffness = f'{self.bow_pitch_stiffness:.4f}', springref = '0.0',
            damping = f'{self.bow_pitch_damping:.4f}', armature = '0.004'
        ))

        hy, hx0, hx1 = BOW_HAIR_LOCAL_Y, BOW_HAIR_X0, BOW_HAIR_X1
        hair_ft = f'{hx0:.4f} {hy:.4f} 0 {hx1:.4f} {hy:.4f} 0'
        no_col = dict(contype = '0', conaffinity = '0')
        grip_col = dict(rgba = '0 0 0 0', group = '3', contype = '16', conaffinity = '32', friction = '0.8 0.02 0.02')

        # 60.0 g Tourte mass distribution: frog/screw ~20g, pernambuco stick ~26g, tip ~4g, colliders/hair ~10g
        geoms = (
            dict(name = 'bow_frog', type = 'box', pos = f'-0.014 {hy * 0.5:.4f} 0', size = '0.022 0.0085 0.0062', material = 'violin_ebony', mass = '0.010', **no_col),
            dict(name = 'bow_ferrule', type = 'box', pos = f'0.010 {hy * 0.72:.4f} 0', size = '0.004 0.0045 0.0062', material = 'bow_silver', mass = '0.003', **no_col),
            dict(name = 'bow_leather', type = 'capsule', fromto = '0.010 0 0 0.044 0 0', size = '0.0054', material = 'violin_ebony', mass = '0.002', **no_col),
            dict(name = 'bow_screw', type = 'cylinder', pos = '-0.052 0 0', quat = '0.707107 0 0.707107 0', size = '0.0042 0.010', material = 'bow_silver', mass = '0.005', **no_col),
            dict(name = 'bow_stick', type = 'capsule', fromto = f'-0.044 0 0 {hx1 + 0.014:.4f} 0 0', size = '0.0038', material = 'bow_pernambuco', mass = '0.026', **no_col),
            dict(name = 'bow_tip_head', type = 'box', pos = f'{hx1 + 0.010:.4f} {hy * 0.5:.4f} 0', size = '0.006 0.010 0.0038', material = 'bow_pernambuco', mass = '0.004', **no_col),
            dict(name = 'bow_stick_col', type = 'box', pos = '0.002 0 0', size = '0.058 0.0055 0.018', mass = '0.003', **grip_col),
            dict(name = 'bow_frog_col', type = 'capsule', fromto = '0.000 0.008 -0.018 0.032 0.008 -0.018', size = '0.0072', mass = '0.002', **grip_col),
            dict(name = 'bow_hair_vis', type = 'capsule', fromto = hair_ft, size = '0.0024', material = 'bow_hair', group = '0', mass = '0.001', **no_col),
            dict(name = 'rh_bow_hair_col', type = 'capsule', fromto = hair_ft, size = f'{BOW_HAIR_RAD:.4f}', rgba = '0 0 0 0', group = '3', contype = '8', conaffinity = '4', mass = '0.004', friction = '0.35 0.01 0.01')
        )
        for attrs in geoms:
            ET.SubElement(bow, 'geom', attrs)

        for sname, sx in (('rh_bow_frog_site', hx0), ('rh_bow_tip_site', hx1)):
            ET.SubElement(bow, 'site', dict(name = sname, pos = f'{sx:.4f} {hy:.4f} 0', size = '0.003', rgba = '0.9 0.3 0.2 0', group = '4'))

    def _build_violin_hand_subtree(self, xml_path, side, base_pos, params):
        root = ET.parse(xml_path).getroot()
        prefix = 'rh' if side == 'right' else 'lh'
        is_right = (side == 'right')
        joint_defaults = self._extract_default_joints(root)
        meshes, mesh_rename = self._collect_meshes(root, prefix)

        forearm = root.find('worldbody').find(f"body[@name='{prefix}_forearm']")
        # Right hand approaches perpendicularly (-90 deg world Z) from bridge/body side (-X), palm down over bow stick!
        forearm_quat = '0.707107 0.000000 0.707107 0.000000' if is_right else self._forearm_quat_for_tilt(self.lh_forearm_tilt_deg)
        forearm.attrib.update(pos = '0 0 0', quat = forearm_quat)
        forearm.attrib.pop('childclass', None)
        inertial = forearm.find('inertial')
        if exists(inertial):
            inertial.attrib.update(mass = '0.28', diaginertia = '0.0014 0.0014 0.0008')

        slide_specs = self.rh_slide_specs if is_right else self.lh_slide_specs
        arm_kp = (self.rh_arm_base_kp if is_right else self.arm_base_kp) * params.wrist_kp_scale
        arm_damp = (self.rh_arm_damp if is_right else self.lh_arm_damp) * params.hand_damping_scale
        mount_pos = ' '.join(f'{v:.5f}' for v in base_pos)
        mount = ET.Element('body', dict(name = f'{prefix}_mount', pos = mount_pos))
        for axis_name, vec, rng in slide_specs:
            ET.SubElement(mount, 'joint', dict(
                name = f'{prefix}_{axis_name}', type = 'slide', axis = vec, range = rng,
                limited = 'true', damping = f'{arm_damp:.4f}', armature = '0.04'
            ))
        if is_right:
            ET.SubElement(mount, 'joint', dict(
                name = 'rh_roll', type = 'hinge', axis = '1 0 0', range = self.rh_roll_range,
                limited = 'true', damping = f'{self.rh_roll_damp * params.hand_damping_scale:.4f}', armature = '0.006'
            ))
        mount.append(forearm)

        self._patch_hand_bodies(mount, prefix, mesh_rename)

        # LH fingertips contact fingerboard strings (1 <-> 2); RH fingertips physically grip the Tourte bow (32 <-> 16)!
        for geom in mount.iter('geom'):
            gname = geom.attrib.get('name', '')
            if gname.startswith('lh_tip_col_'):
                geom.attrib['size'] = '0.0046'      # crisp 4.6 mm tip radius for clean single-string stopping
            elif gname.startswith('rh_tip_col_'):
                tip_idx = int(gname.split('_')[-1])
                geom.attrib.update(
                    size = '0.0090' if tip_idx == 0 else '0.0072',
                    contype = '32', conaffinity = '16', friction = '0.8 0.02 0.02'
                )

        if is_right:
            self._attach_bow_to_rh_palm(mount)

        # Configure joint damping, armature & position actuators (inserting rh_A_roll right after rh_A_tz)
        orig_slide_specs = self.slide_specs
        orig_gains = dict(self.joint_gains)
        try:
            self.slide_specs = slide_specs
            if is_right:
                self.joint_gains = orig_gains | dict(
                    wrist_y = (self.rh_wrist_kp, self.rh_wrist_damp),
                    wrist_x = (self.rh_wrist_kp, self.rh_wrist_damp)
                )
            actuators = self._configure_joints_and_actuators(mount, prefix, joint_defaults, params, arm_kp)
            if is_right:
                actuators.insert(len(slide_specs), dict(
                    name = 'rh_A_roll', joint = 'rh_roll',
                    kp = self.rh_roll_kp * params.wrist_kp_scale, ctrlrange = self.rh_roll_range
                ))
        finally:
            self.slide_specs = orig_slide_specs
            self.joint_gains = orig_gains

        return meshes, ET.tostring(mount, encoding = 'unicode'), actuators

    def _violin_string_specs(self, params):
        layout = violin_layout()
        specs = []
        for idx in range(N_STRINGS):
            bow_p = layout['bow_pos_local'][idx]
            bow_ax = layout['bow_axis'][idx]
            specs.append(dict(
                idx = idx,
                name = STRING_NAMES[idx],
                tail_y = TAIL_STRING_Y[idx],
                fb_y = FB_STRING_Y[idx],
                fb_z = FB_STRING_Z,
                bow_y = bow_p[1].item(),
                bow_z = bow_p[2].item(),
                bow_axis = tuple(bow_ax.tolist()),
                vis_rad = STRING_VIS_RAD[idx],
                stop_col_rad = STOP_COL_RAD,
                bow_col_rad = BOW_COL_RAD,
                stop_stiffness = self.stop_stiffness * params.string_stiffness_scale,
                stop_springref = self.stop_springref,
                stop_damping = self.stop_damping * params.string_damping_scale,
                bow_stiffness = self.bow_stiffness * params.string_stiffness_scale,
                bow_springref = self.bow_springref,
                bow_damping = self.bow_damping * params.string_damping_scale
            ))
        return specs

    def build_xml(
        self,
        params = None,
        template_name = 'bimanual_shadow_violin.xml.j2',
        model_name = 'bimanual_shadow_violin',
        extra_context = None
    ):
        params = default(params, ViolinPhysicsParams())
        assets_root = self.ensure_assets()

        lh_meshes, lh_body, lh_acts = self._build_violin_hand_subtree(
            assets_root / 'left_hand.xml', 'left', VIOLIN_HAND_BASE_POS[0], params
        )
        rh_meshes, rh_body, rh_acts = self._build_violin_hand_subtree(
            assets_root / 'right_hand.xml', 'right', VIOLIN_HAND_BASE_POS[1], params
        )
        vpos = (
            VIOLIN_FRAME_POS[0] + params.violin_dx,
            VIOLIN_FRAME_POS[1] + params.violin_dy,
            VIOLIN_FRAME_POS[2] + params.violin_dz
        )
        quat_v = yaw_to_quat(tensor([params.violin_yaw]))[0]

        bridge_arch_segs = []
        for bi in range(5):
            a0 = math.radians(-28. + 14. * bi)
            a1 = math.radians(-28. + 14. * (bi + 1))
            bridge_arch_segs.append((
                -BRIDGE_ARCH_R * math.sin(a0), BRIDGE_ARCH_Z0 + BRIDGE_ARCH_R * math.cos(a0) - 0.0025,
                -BRIDGE_ARCH_R * math.sin(a1), BRIDGE_ARCH_Z0 + BRIDGE_ARCH_R * math.cos(a1) - 0.0025
            ))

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
            violin_pos = f'{vpos[0]:.5f} {vpos[1]:.5f} {vpos[2]:.5f}',
            violin_quat = ' '.join(f'{v.item():.6f}' for v in quat_v),
            bridge_x = BRIDGE_X,
            sounding_x = SOUNDING_X,
            nut_x = NUT_X,
            fb_center_x = FB_CENTER_X,
            fb_half_len = FB_HALF_LEN,
            fb_surface_z = FB_SURFACE_Z,
            bridge_vis_z = 0.022,
            bridge_arch_segs = bridge_arch_segs,
            strings = self._violin_string_specs(params)
        ) | default(extra_context, dict())
        return TEMPLATE_ENV.get_template(template_name).render(**context)

def build_violin_xml(params = None, extra_context = None):
    return ViolinSceneBuilder().build_xml(params = params, extra_context = extra_context)

def build_violin_model(params = None, extra_context = None):
    return mujoco.MjModel.from_xml_string(build_violin_xml(params = params, extra_context = extra_context))

# differentiable batched FK for fingertips + physical bow frog/tip

class ViolinKinematics(Module):
    """Differentiable batched PyTorch FK for 10 Shadow fingertips + physical bow (frog, tip)."""

    def __init__(self, model, hand_dof_start = None):
        super().__init__()
        self.tips_fk = ShadowKinematics(
            model, hand_dof_start = hand_dof_start, site_names = ('rh_bow_frog_site', 'rh_bow_tip_site')
        )
        self.bow_site_ids = self.tips_fk.site_ids

    def bow_endpoints(self, q_hand):            # (* 40) -> (* 2 3) [frog, tip]
        return self.tips_fk.eval_sites(q_hand)

    def forward(self, q_hand):                  # (* 40) -> tips (* 2 5 3), bow (* 2 3)
        return self.tips_fk(q_hand), self.tips_fk.eval_sites(q_hand)

# left-hand fingerboard IK & right-hand bow-plane IK

class ViolinHandIK:
    n_iters = 24
    finger_dx_offsets = (-0.094, -0.033, -0.011, 0.011, 0.033)
    wrist_y_offset = 0.088
    wrist_y_bounds = (-0.095, 0.095)
    ref_z = 0.008
    init_z = -0.006
    finger_ref_press = 0.72
    finger_init_press = 0.66
    thumb_idle_press = 0.05
    finger_idle_press = 0.48                # authentic violinist hover ~13mm air gap above fingerboard (1-frame drop, zero string touch!)
    reg_weights = (0.05, 0.15, 4., 4., 1., 0.15)
    reg_scale = 1e-3
    damping_eps = 1e-5
    fd_eps = 1e-4
    tol_m = 4e-4
    step_clip = 0.18

    def __init__(self, n_iters = 24, **overrides):
        self.n_iters = n_iters
        apply_overrides(self, overrides)

    def solve_left_stop(self, model, data, active_finger, target_xyz, a_init = None, n_iters = None):
        """Damped least-squares IK for Left Shadow Hand fingertip stopping a violin string."""
        dof_off = VIOLIN_HAND_DOF_START
        base_x = VIOLIN_HAND_BASE_POS[0][0]
        target = to_tensor(target_xyz, dtype = torch.float64)

        press_idx = 9 + active_finger
        abduct_idx = 4 if active_finger == 0 else 4 + active_finger
        free_dofs = tensor([0, 1, 2, 3, abduct_idx, press_idx], dtype = torch.long)
        low_64 = VIOLIN_ACT_LOW_LH.double()
        high_64 = VIOLIN_ACT_HIGH_LH.double()
        reg = tensor(self.reg_weights, dtype = torch.float64) * self.reg_scale

        act_ref = VIOLIN_NEUTRAL_LH.double().clone()
        # On left hand, tip_1 (index) is +0.033 relative to base_x, tip_4 (pinky) is -0.033
        act_ref[0] = (target[0] - base_x + self.finger_dx_offsets[active_finger]).clamp(low_64[0], high_64[0])
        act_ref[1] = (target[1] - (VIOLIN_HAND_BASE_POS[0][1] + 0.430)).clamp(*self.wrist_y_bounds)
        act_ref[2] = self.ref_z
        act_ref[press_idx] = self.finger_ref_press

        if exists(a_init):
            act = to_tensor(a_init, dtype = torch.float64).clone()
        else:
            act = act_ref.clone()
            act[2] = self.init_z
            act[press_idx] = self.finger_init_press

        for finger in range(N_FINGERS):
            if finger != active_finger:
                act[9 + finger] = self.thumb_idle_press if finger == 0 else self.finger_idle_press

        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'lh_tip_site_{active_finger}')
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

    def solve_right_bow(self, model, data, string_idx, stroke_y, press_depth = 0.0044, hover_lift = 0., sag_comp_z = 0.0042):
        """Analytic + exact FK-verified IK for Right Shadow Hand bowing string `string_idx` at stroke `stroke_y`."""
        layout = violin_layout()
        phi = STRING_BOW_ANGLES_RAD[string_idx]
        str_pos = layout['bow_pos_world'][string_idx]          # (3,)
        normal = layout['bow_axis'][string_idx]                # inward normal (0, sin phi, -cos phi)

        # Target point on bow hair at sounding point: radially offset from string center
        radial_out = (BOW_COL_RAD + BOW_HAIR_RAD) - press_depth + hover_lift
        contact_xyz = str_pos - normal * radial_out + tensor([0., 0., sag_comp_z])

        # Exact symmetric forearm pronation angle: rh_roll = +phi aligns bow hair with arched string tangent!
        act = VIOLIN_NEUTRAL_RH.clone()
        act[3] = 0.                                            # WRJ2 = 0 (bow strictly perpendicular to strings)
        act[4] = max(VIOLIN_ACT_LOW_RH[4].item(), min(VIOLIN_ACT_HIGH_RH[4].item(), phi))
        act[1] = max(VIOLIN_ACT_LOW_RH[1].item(), min(VIOLIN_ACT_HIGH_RH[1].item(), stroke_y))

        # Authentic Tourte 5-finger bow-hold balance: index pronates toward bow tip (-Y), pinky counterbalances at frog (+Y)
        u_tip = max(0., min(1., (0.10 - stroke_y) / 0.20))
        act[9] = 1.16                                          # THJ4 firm thumb opposition against frog throat
        act[10] = 0.77 + 0.06 * u_tip                          # FFJ3 index pronation toward tip
        act[11] = 0.78                                         # MFJ3 middle fulcrum
        act[12] = 0.82                                         # RFJ3 ring stabilization
        act[13] = 0.93 - 0.06 * u_tip                          # LFJ3 pinky counterbalance at frog

        # Exact FK alignment of (tx, tz) with passive rh_bow_pitch = 0 so hair passes cleanly through contact_xyz
        dof_off = VIOLIN_HAND_DOF_START + N_DOFS_1H
        frog_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'rh_bow_frog_site')
        tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'rh_bow_tip_site')

        for _ in range(8):
            data.qpos[dof_off : dof_off + N_RH_VIOLIN_DOFS] = to_numpy(violin_synergy_rh_to_ctrl_21(act))
            data.qpos[dof_off + N_RH_VIOLIN_DOFS :] = 0.
            mujoco.mj_fwdPosition(model, data)
            frog = to_tensor(data.site_xpos[frog_id])
            tip = to_tensor(data.site_xpos[tip_id])
            bdir = tip - frog
            bdir = bdir / bdir.norm().clamp(min = 1e-8)

            t_y = (contact_xyz[1] - frog[1]) / bdir[1].clamp(min = 1e-4)
            pt_at_y = frog + t_y * bdir
            err_x = (contact_xyz[0] - pt_at_y[0]).item()
            err_z = (contact_xyz[2] - pt_at_y[2]).item()
            act[0] = (act[0] + err_x).clamp(VIOLIN_ACT_LOW_RH[0].item(), VIOLIN_ACT_HIGH_RH[0].item())
            act[2] = (act[2] + err_z).clamp(VIOLIN_ACT_LOW_RH[2].item(), VIOLIN_ACT_HIGH_RH[2].item())

        return act

# real violinist video Human2Sim: URMP Vivaldi Spring clip, ViolinDetector,
# adaptive bimanual MediaPipe tracking, ViolinAudioExtractor & Retargeter

URMP_SPRING_VIDEO_URL = (
    'https://huggingface.co/datasets/Eredis02/URMP/resolve/main/'
    '12_Spring_vn_vn_vc/Vid_12_Spring_vn_vn_vc.mp4'
)
URMP_SPRING_AUDIO_URL = (
    'https://huggingface.co/datasets/Eredis02/URMP/resolve/main/'
    '12_Spring_vn_vn_vc/AuSep_1_vn_12_Spring.wav'
)
# Tight studio crop around Violin 1 (left player in 1920x1080 URMP 12_Spring_vn_vn_vc)
URMP_SPRING_CROP = (480, 450, 160, 400)     # w, h, x, y

@dataclass(frozen = True)
class ViolinNoteEvent:
    note_idx: int                           # 0..33 (MIDI 55..88, G3..E6)
    note_name: str
    string_idx: int                         # 0..3 (G3, D4, A4, E5)
    stop_semitone: int                      # 0 = open string, 1..12 = stopped semitones
    finger_hint: int                        # 0 = open hover, 1..4 = index/middle/ring/pinky
    bow_dir: int                            # -1 = down-bow (-Y), +1 = up-bow (+Y)
    bow_amp: float                          # half-stroke amplitude in meters (0.04..0.11)
    start_step: int
    hold_steps: int
    end_step: int
    hand: int = 0                           # compatibility with NoteEvent-like utilities

@dataclass
class ViolinCalib:
    nut_uv: tuple[float, float]
    bridge_uv: tuple[float, float]
    sounding_uv: tuple[float, float]
    fb_len_px: float
    fb_angle_rad: float
    bow_origin_uv: tuple[float, float]
    bow_dir_uv: tuple[float, float]
    stop_u_px: Tensor                       # (13,) chromatic stop x-coords along fingerboard
    stop_v_px: Tensor                       # (13,) chromatic stop y-coords along fingerboard
    calib_score: float
    crop_box: tuple[int, int, int, int]

@dataclass
class ViolinCapture:
    frames_rgb: np.ndarray
    lh_lm21_px: Tensor                      # violinist's LEFT hand (fingerboard, right side of image)
    rh_lm21_px: Tensor                      # violinist's RIGHT hand (bow, left side of image)
    lh_det_rate: float
    rh_det_rate: float
    calib: ViolinCalib
    extracted_events: list[ViolinNoteEvent]
    bow_stroke_human: Tensor                # (T,) normalized human bow position [-1, +1]
    a_retarget: Tensor                      # (T, 28) retargeted Shadow Hand actions
    note_stop_pos: Tensor                   # (N_VIOLIN_NOTES, 3) nominal world stop positions
    bow_pos_world: Tensor                   # (N_STRINGS, 3) nominal world sounding-point positions
    signals: dict[str, Any] = field(default_factory = dict)

    @property
    def total_steps(self):
        return len(self.frames_rgb)

    @property
    def string_counts(self):
        return {STRING_NAMES[s]: sum(ev.string_idx == s for ev in self.extracted_events) for s in range(N_STRINGS)}

def ensure_violin_clip(
    data_dir = 'data',
    start_sec = 15.5,
    duration_sec = 28.4,
    sample_rate = DEFAULT_SAMPLE_RATE,
    fps = 50,
    width = 640,
    height = 600,
    min_bytes = 100_000
):
    root = Path(data_dir)
    root.mkdir(parents = True, exist_ok = True)
    tag = f'{int(round(start_sec * 10))}_{int(duration_sec)}s'
    mp4_path = root / f'real_vivaldi_spring_{tag}.mp4'
    wav_path = root / f'real_vivaldi_spring_{tag}.wav'

    if not wav_path.exists() or wav_path.stat().st_size < min_bytes:
        tmp_wav = root / '_tmp_vln_raw.wav'
        # Strip studio HVAC rumble below violin G3 (196 Hz) with a clean 150 Hz high-pass filter
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', URMP_SPRING_AUDIO_URL,
            '-af', 'highpass=f=150', '-ar', str(sample_rate), '-ac', '1', str(tmp_wav)
        ])
        y, sr = librosa.load(str(tmp_wav), sr = sample_rate, mono = True)
        peak = float(np.max(np.abs(y)))
        if peak > 1e-6:
            y = np.clip(y / peak * 0.85, -1., 1.)
        write_wav(y, wav_path, sample_rate = sample_rate)
        tmp_wav.unlink(missing_ok = True)

    if not mp4_path.exists() or mp4_path.stat().st_size < min_bytes:
        tmp_vid = root / '_tmp_vln_vid.mp4'
        cw, ch, cx, cy = URMP_SPRING_CROP
        vf = f'crop={cw}:{ch}:{cx}:{cy},scale={width}:{height},fps={fps}'
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', URMP_SPRING_VIDEO_URL, '-vf', vf,
            '-c:v', 'libx264', '-crf', '18', '-an', str(tmp_vid)
        ])
        run_quiet([
            'ffmpeg', '-y', '-i', str(tmp_vid), '-i', str(wav_path),
            '-c:v', 'copy', '-c:a', 'aac', '-shortest', str(mp4_path)
        ])
        tmp_vid.unlink(missing_ok = True)

    return mp4_path, wav_path

class ViolinBimanualHandTracker(BimanualHandTracker):
    """MediaPipe 42-pt bimanual tracker with adaptive per-hand ROI fallback for violinists."""
    min_confidence = 0.16
    split_frac = 0.54                       # bow hand (RH) on image left < split_frac; fingerboard (LH) >= split_frac
    roi_half_w = 155
    roi_half_h = 155
    roi_size = (448, 448)
    hand_ema = 0.78
    smooth_sigma = 0.85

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
        # Pick landmark set closest to ROI center
        rw, rh = x1 - x0, y1 - y0
        best = min(
            res.hand_landmarks,
            key = lambda lms: (lms[0].x - 0.5) ** 2 + (lms[0].y - 0.5) ** 2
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
        # side 0 = LH (fingerboard, right side of image); side 1 = RH (bow, left side of image)
        lh_buf = full(lm_shape, float('nan'))
        rh_buf = full(lm_shape, float('nan'))
        lh_det = zeros(num_frames, dtype = torch.bool)
        rh_det = zeros(num_frames, dtype = torch.bool)
        sampled = zeros(num_frames, dtype = torch.bool)

        split_x = self.split_frac * width
        # Dynamically bootstrap (anchor_rh, anchor_lh, split_x) from the first full-frame 2-hand detection
        anchor_rh = [0.35 * width, 0.65 * height]
        anchor_lh = [0.75 * width, 0.50 * height]
        for probe_idx in range(0, min(num_frames, 120), max(1, self.frame_stride * 2)):
            probe_res = detector.detect(mp.Image(image_format = mp.ImageFormat.SRGB, data = np.ascontiguousarray(frames_rgb[probe_idx])))
            if probe_res.hand_landmarks and len(probe_res.hand_landmarks) >= 2:
                pts_p = sorted(
                    [tensor([(pt.x * width, pt.y * height, pt.z) for pt in lms]) for lms in probe_res.hand_landmarks],
                    key = lambda t: t[0, 0].item()
                )
                anchor_rh = [pts_p[0][9, 0].item(), pts_p[0][9, 1].item()]
                anchor_lh = [pts_p[-1][9, 0].item(), pts_p[-1][9, 1].item()]
                split_x = 0.5 * (anchor_rh[0] + anchor_lh[0])
                break

        for frame_idx in range(0, num_frames, max(1, self.frame_stride)):
            sampled[frame_idx] = True
            frame = frames_rgb[frame_idx]
            res = detector.detect(mp.Image(image_format = mp.ImageFormat.SRGB, data = np.ascontiguousarray(frame)))

            found_lh = None
            found_rh = None
            if res.hand_landmarks:
                pts_list = [tensor([(pt.x * width, pt.y * height, pt.z) for pt in lms]) for lms in res.hand_landmarks]
                pts_list.sort(key = lambda t: t[0, 0].item())
                if len(pts_list) >= 2:
                    found_rh, found_lh = pts_list[0], pts_list[-1]
                else:
                    cand = pts_list[0]
                    if cand[0, 0].item() >= split_x:
                        found_lh = cand
                    else:
                        found_rh = cand

            # Adaptive zoomed ROI fallback for any missed hand
            if not exists(found_lh):
                roi_pt = self._detect_roi(detector, frame, anchor_lh)
                if exists(roi_pt) and roi_pt[0, 0].item() >= split_x - 30.:
                    found_lh = roi_pt
            if not exists(found_rh):
                roi_pt = self._detect_roi(detector, frame, anchor_rh)
                if exists(roi_pt) and roi_pt[0, 0].item() < split_x + 30.:
                    found_rh = roi_pt

            if exists(found_lh):
                lh_buf[frame_idx] = found_lh
                lh_det[frame_idx] = True
                anchor_lh[0] = self.hand_ema * anchor_lh[0] + (1. - self.hand_ema) * found_lh[9, 0].item()
                anchor_lh[1] = self.hand_ema * anchor_lh[1] + (1. - self.hand_ema) * found_lh[9, 1].item()
            if exists(found_rh):
                rh_buf[frame_idx] = found_rh
                rh_det[frame_idx] = True
                anchor_rh[0] = self.hand_ema * anchor_rh[0] + (1. - self.hand_ema) * found_rh[9, 0].item()
                anchor_rh[1] = self.hand_ema * anchor_rh[1] + (1. - self.hand_ema) * found_rh[9, 1].item()

        detector.close()
        steps = arange(num_frames, dtype = torch.float32)

        def smooth(buf, det):
            valid = det.nonzero(as_tuple = True)[0]
            assert len(valid) >= self.min_valid_frames, 'MediaPipe violin hand tracking failed'
            return gaussian_smooth_1d(interp_1d(steps, valid.float(), buf[valid]), sigma = self.smooth_sigma, dim = 0)

        lh_smooth = smooth(lh_buf, lh_det)
        rh_smooth = smooth(rh_buf, rh_det)
        return dict(
            lh_lm21_px = lh_smooth,
            rh_lm21_px = rh_smooth,
            lh_det_rate = tensor([lh_det[sampled].float().mean().item()]),
            rh_det_rate = tensor([rh_det[sampled].float().mean().item()])
        )

class ViolinDetector:
    """Calibrate violin ebony fingerboard line, nut/bridge sounding point & bow axis directly from video."""
    median_samples = 45
    dark_thresh = 68.

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    def detect(self, frames_rgb, lh_lm21_px, rh_lm21_px):
        stride = max(1, len(frames_rgb) // self.median_samples)
        sample_frames = to_tensor(frames_rgb[::stride])
        median_rgb = to_numpy(sample_frames.median(dim = 0).values.to(torch.uint8))
        gray = to_tensor(cv2.cvtColor(median_rgb, cv2.COLOR_RGB2GRAY))
        height, width = gray.shape

        # Bow direction from PCA of right-hand wrist + knuckle motion (authentic down-bow / up-bow vector)
        rh_xy = rh_lm21_px[:, 9, :2]
        rh_centered = rh_xy - rh_xy.mean(dim = 0, keepdim = True)
        cov = (rh_centered.T @ rh_centered) / max(1, len(rh_xy))
        eigvals, eigvecs = torch.linalg.eigh(cov)
        bow_linearity = (eigvals[-1] / eigvals.sum().clamp(min = 1e-6)).item()
        bow_dir = eigvecs[:, -1]
        if bow_dir[1].item() > 0.:
            bow_dir = -bow_dir
        bow_dir = bow_dir / bow_dir.norm().clamp(min = 1e-6)
        bow_origin = (float(rh_xy[:, 0].median().item()), float(rh_xy[:, 1].median().item()))

        # Locate the violinist's left-hand fingertips along the fingerboard near the nut
        lh_idx_tip = lh_lm21_px[:, 8, :2].median(dim = 0).values
        lh_mid_tip = lh_lm21_px[:, 12, :2].median(dim = 0).values
        anchor_u = float(lh_idx_tip[0].item())
        anchor_v = float(min(lh_idx_tip[1].item(), lh_mid_tip[1].item())) - 12.

        # Fit dark ebony fingerboard ridge running from left hand toward bow crossing
        x_lo = max(10, int(anchor_u - 0.30 * width))
        x_hi = min(width - 10, int(anchor_u - 6))
        col_xs, col_ys, col_scores = [], [], []
        for cx in range(x_lo, x_hi, 3):
            dx = anchor_u - cx
            y_exp = anchor_v - 0.20 * dx
            y0 = max(5, int(y_exp - 18))
            y1 = min(height - 5, int(y_exp + 14))
            if y1 - y0 < 6:
                continue
            col = gray[y0:y1, cx]
            min_v, min_y = col.min(dim = 0)
            if min_v.item() < self.dark_thresh + 35.:
                contrast = max(0., (col.quantile(0.90).item() - min_v.item()) / 255.)
                col_xs.append(float(cx))
                col_ys.append(float(y0 + min_y.item()))
                col_scores.append(contrast + 0.05)

        if len(col_xs) >= 10:
            xs = np.asarray(col_xs)
            ys = np.asarray(col_ys)
            ws = np.asarray(col_scores)
            slope, intercept = np.polyfit(xs, ys, 1, w = ws)
            for _ in range(3):
                resid = np.abs(ys - (slope * xs + intercept))
                inliers = resid < max(3.5, float(np.percentile(resid, 65)))
                if inliers.sum() >= 6:
                    slope, intercept = np.polyfit(xs[inliers], ys[inliers], 1, w = ws[inliers])
            slope = float(np.clip(slope, -0.45, 0.45))
            intercept = float(np.median(ys - slope * xs))
            inlier_frac = float(np.mean(np.abs(ys - (slope * xs + intercept)) < 7.))
        else:
            slope = 0.20
            intercept = anchor_v - slope * anchor_u
            inlier_frac = 0.60

        nut_u = float(min(width - 20., anchor_u + 14.))
        nut_v = float(slope * nut_u + intercept)

        # Geometric sounding point: intersect fitted fingerboard line (v = slope*u + intercept) with bow PCA axis
        # Bow ray: (u, v) = bow_origin + s * bow_dir -> bow_origin_v + s*bd_v = slope*(bow_origin_u + s*bd_u) + intercept
        bd_u, bd_v = bow_dir[0].item(), bow_dir[1].item()
        denom = bd_v - slope * bd_u
        sound_frac = (SOUNDING_X - BRIDGE_X) / VIOLIN_SCALE_LEN
        if abs(denom) > 0.15:
            s_hit = (slope * bow_origin[0] + intercept - bow_origin[1]) / denom
            est_sound_u = bow_origin[0] + s_hit * bd_u
        else:
            est_sound_u = float(rh_lm21_px[:, 5, 0].median().item())

        sounding_u = float(max(0.22 * width, min(nut_u - 0.18 * width, est_sound_u)))
        bridge_u = float(max(20., (sounding_u - sound_frac * nut_u) / max(1e-4, 1. - sound_frac)))
        bridge_v = float(slope * bridge_u + intercept)

        fb_dx = nut_u - bridge_u
        fb_dy = nut_v - bridge_v
        fb_len = math.hypot(fb_dx, fb_dy)
        fb_angle = math.atan2(fb_dy, fb_dx)
        sounding_u = bridge_u + sound_frac * fb_dx
        sounding_v = bridge_v + sound_frac * fb_dy

        # Chromatic 0..12 semitone stop coordinates along detected fingerboard line
        stop_u = []
        stop_v = []
        for semi in range(13):
            frac_from_nut = 1. - 2. ** (-semi / 12.)
            stop_u.append(nut_u - frac_from_nut * fb_dx)
            stop_v.append(nut_v - frac_from_nut * fb_dy)

        calib_score = min(0.99, 0.50 * inlier_frac + 0.50 * bow_linearity)

        return ViolinCalib(
            nut_uv = (nut_u, nut_v),
            bridge_uv = (bridge_u, bridge_v),
            sounding_uv = (sounding_u, sounding_v),
            fb_len_px = fb_len,
            fb_angle_rad = fb_angle,
            bow_origin_uv = bow_origin,
            bow_dir_uv = (bow_dir[0].item(), bow_dir[1].item()),
            stop_u_px = tensor(stop_u, dtype = torch.float32),
            stop_v_px = tensor(stop_v, dtype = torch.float32),
            calib_score = calib_score,
            crop_box = (0, 0, width, height)
        )

class ViolinAudioExtractor(SignalExtractor):
    """Extract ViolinNoteEvents (pitch, string, stop, finger, bow direction) purely from real audio + MediaPipe hands."""
    modality = 'audio'
    cqt_gain = 18.
    fine_subbins = 3
    min_note_steps = 4                      # 80 ms minimum note duration
    voiced_rms_frac = 0.08
    same_pitch_dip_ratio = 0.62
    min_repeat_gap = 6
    max_hold_frac = 0.88

    def __init__(self, calib = None, **overrides):
        self.calib = calib
        apply_overrides(self, overrides)

    @staticmethod
    def _extract_human_bow_stroke(rh_lm21_px, calib):
        rh_xy = rh_lm21_px[:, 9, :2]
        bdir = tensor(calib.bow_dir_uv, dtype = torch.float32)
        proj = einsum(rh_xy - rh_xy.mean(dim = 0), bdir, 't c, c -> t')
        smooth = gaussian_smooth_1d(proj, sigma = 1.4, dim = 0)
        scale = max(8., torch.quantile(smooth.abs(), 0.95).item())
        norm_pos = (smooth / scale).clamp(-1., 1.)
        vel = pad_left_at_dim(norm_pos.diff(), 1, dim = 0) / CTRL_DT
        return norm_pos, vel

    def extract_violin_notes(self, audio_wav, sr, lh_lm21_px, rh_lm21_px, calib, total_steps):
        audio_np = to_numpy(to_tensor(audio_wav))
        hop = int(round(sr * CTRL_DT))

        # 34-bin semitone CQT (G3..E6) & pure-audio monophonic pYIN pitch track
        cqt_34 = extract_cqt(audio_wav, sr, total_steps, VIOLIN_MIDI_START, N_VIOLIN_NOTES)
        f0, voiced = extract_microphone_f0(audio_wav, sr, total_steps, VIOLIN_MIDI_START - 1, VIOLIN_MIDI_END + 1)

        rms_np = librosa.feature.rms(y = audio_np, frame_length = 1024, hop_length = hop)[0]
        rms = pad_or_truncate_at_dim(to_tensor(rms_np), total_steps, dim = 0)
        rms_smooth = gaussian_smooth_1d(rms, sigma = 0.8, dim = 0)
        rms_thresh = max(1e-4, torch.quantile(rms_smooth, 0.90).item() * self.voiced_rms_frac)

        # Fine CQT fallback where pYIN misses brief rapid transitions
        midi_seq = full((total_steps,), -1, dtype = torch.long)
        for t in range(total_steps):
            if rms_smooth[t].item() < rms_thresh:
                continue
            if voiced[t].item():
                m = int(round(hz_to_midi(f0[t].item())))
                if VIOLIN_MIDI_START <= m <= VIOLIN_MIDI_END:
                    midi_seq[t] = m - VIOLIN_MIDI_START
            else:
                col = cqt_34[:, t]
                if col.max().item() > 0.05:
                    midi_seq[t] = int(col.argmax().item())

        # Median-filter brief 1-2 frame pitch glitches while preserving crisp 16th notes
        midi_np = midi_seq.numpy()
        cleaned = midi_np.copy()
        for t in range(1, total_steps - 1):
            if cleaned[t] != cleaned[t - 1] and cleaned[t] != cleaned[t + 1] and cleaned[t - 1] == cleaned[t + 1]:
                cleaned[t] = cleaned[t - 1]

        # Spectral onset strength + human bow velocity reversals for detecting repeated same-pitch notes (e.g. G#5-G#5-G#5)
        onset_env_np = librosa.onset.onset_strength(y = audio_np, sr = sr, hop_length = hop)
        onset_env = pad_or_truncate_at_dim(to_tensor(onset_env_np), total_steps, dim = 0)
        onset_smooth = gaussian_smooth_1d(onset_env, sigma = 0.7, dim = 0)
        onset_thr = max(0.35, torch.quantile(onset_smooth, 0.72).item())

        bow_pos_human, bow_vel_human = self._extract_human_bow_stroke(rh_lm21_px, calib)
        # Local bow-velocity zero crossings or sharp onset peaks signal repeated-note bow changes
        bow_rev = zeros(total_steps, dtype = torch.bool)
        for t in range(2, total_steps - 2):
            if bow_vel_human[t - 1].item() * bow_vel_human[t + 1].item() < 0.:
                bow_rev[max(0, t - 2) : min(total_steps, t + 3)] = True

        # Segment contiguous pitch runs, splitting long runs on clean bow-change/RMS-dip articulation peaks
        raw_runs = []
        t = 0
        while t < total_steps:
            if cleaned[t] < 0:
                t += 1
                continue
            p = int(cleaned[t])
            t0 = t
            while t < total_steps and cleaned[t] == p:
                t += 1
            if (t - t0) >= self.min_note_steps:
                raw_runs.append((t0, t, p))

        # Split same-pitch runs where audio onset strength & RMS dip (or bow reversal) clearly articulate repeated notes
        segments = []
        for t0, t1, p in raw_runs:
            cuts = [t0]
            if (t1 - t0) >= 2 * self.min_repeat_gap:
                local_rms = rms_smooth[t0:t1]
                local_env = onset_smooth[t0:t1]
                peaks = find_local_peaks_1d(
                    local_env, onset_thr, lo = self.min_repeat_gap,
                    hi = (t1 - t0) - self.min_note_steps, min_gap = self.min_repeat_gap, keep_strongest = True
                )
                for pk in peaks:
                    abs_t = t0 + pk
                    pre_lo = max(0, pk - 3)
                    dip = local_rms[pre_lo : pk + 1].min().item()
                    sur = max(local_rms[max(0, pk - 5) : max(1, pk - 1)].max().item(),
                              local_rms[pk : min(len(local_rms), pk + 5)].max().item())
                    has_dip = dip < sur * self.same_pitch_dip_ratio
                    has_strong_atk = local_env[pk].item() > onset_thr * 1.45
                    if (has_dip or has_strong_atk) and (has_dip or bow_rev[abs_t].item() or has_strong_atk):
                        cuts.append(abs_t)
            cuts.append(t1)
            for a, b in zip(cuts[:-1], cuts[1:]):
                if (b - a) >= self.min_note_steps:
                    segments.append((a, b, p))

        # Build ViolinNoteEvents with violin string assignment, fingering & alternating bow direction from human video
        events = []
        prev_string = None
        prev_bow_dir = 1
        rms_ref = max(1e-4, torch.quantile(rms_smooth, 0.95).item())

        for idx, (s0, s1, note_idx) in enumerate(segments):
            midi = VIOLIN_MIDI_START + note_idx
            s_idx, semi, ergo_finger = midi_to_string_stop(midi, prev_string = prev_string)
            prev_string = s_idx

            # Fuse tracked human MediaPipe left-hand fingertips with violin stop calibration when clearly localized
            finger = ergo_finger
            if semi > 0 and semi < len(calib.stop_u_px):
                stop_uv = tensor([calib.stop_u_px[semi].item(), calib.stop_v_px[semi].item()])
                tip_uvs = lh_lm21_px[s0:s1, [8, 12, 16, 20], :2].median(dim = 0).values
                dists = (tip_uvs - stop_uv).norm(dim = -1)
                # Regularize toward ergonomic violin finger so MediaPipe depth occlusion never picks impossible stretch
                reg_cost = dists + 14. * (arange(1, 5, dtype = torch.float32) - float(ergo_finger)).abs()
                best_f = int(reg_cost.argmin().item()) + 1
                if abs(best_f - ergo_finger) <= 1 and dists[best_f - 1].item() < 32.:
                    finger = best_f

            # Authentic alternating detaché bowing aligned to human video phase on phrase starts
            if idx == 0 or (s0 - segments[idx - 1][1]) >= 5:
                mean_bvel = bow_vel_human[s0:s1].mean().item()
                bow_dir = (1 if mean_bvel > 0. else -1) if abs(mean_bvel) > 0.25 else -prev_bow_dir
            else:
                bow_dir = -prev_bow_dir
            prev_bow_dir = bow_dir

            dur = s1 - s0
            next_start = segments[idx + 1][0] if (idx + 1) < len(segments) else min(total_steps, s1 + 4)
            # Crisp articulation gap (1-2 steps) between notes so bow reversal & re-onset are crystal clear
            hold = max(self.min_note_steps, min(dur - 1 if dur > 5 else dur, int(round(dur * self.max_hold_frac))))
            end_step = min(total_steps, max(s0 + hold + 1, next_start))

            loudness = min(1., rms_smooth[s0:s1].mean().item() / rms_ref)
            bow_amp = min(0.11, max(0.045, 0.042 + 0.0022 * hold + 0.025 * loudness))

            events.append(ViolinNoteEvent(
                note_idx = note_idx,
                note_name = VIOLIN_NOTE_NAMES[note_idx],
                string_idx = s_idx,
                stop_semitone = semi,
                finger_hint = finger,
                bow_dir = bow_dir,
                bow_amp = round(bow_amp, 4),
                start_step = s0,
                hold_steps = hold,
                end_step = end_step,
                hand = 0
            ))

        return events, cqt_34, bow_pos_human

    def extract(self, frames_rgb, lh_lm21_px, rh_lm21_px, **raw_signals):
        calib = self.calib if exists(self.calib) else ViolinDetector().detect(frames_rgb, lh_lm21_px, rh_lm21_px)
        audio_wav = to_tensor(raw_signals['audio_wav'])
        sr = raw_signals.get('sr', DEFAULT_SAMPLE_RATE)
        events, cqt_34, bow_pos_human = self.extract_violin_notes(
            audio_wav, sr, lh_lm21_px, rh_lm21_px, calib, len(frames_rgb)
        )
        return dict(
            events = events,
            cqt_real_34 = cqt_34,
            bow_stroke_human = bow_pos_human,
            calib = calib,
            audio_wav = audio_wav,
            sr = sr,
            wav_path = raw_signals.get('wav_path')
        )

class ViolinHandRetargeter:
    """Retarget human violinist capture onto bimanual Shadow Hands (LH fingerboard stop + RH S-curve detaché)."""
    lh_sag_comp_z = 0.0064                  # targets ~5.5 mm solid non-tunneling string stop contact
    lh_hover_lift = 0.015
    lh_hover_z_bounds = (-0.020, 0.055)
    rh_press_depth = 0.0044                 # targets ~3.8-4.3 mm rock-steady single-string Tourte bow contact
    rh_hover_lift = 0.015
    rest_gap_steps = 5                      # lift bow off string for true rests (>= 100 ms) or string crossings
    pre_steps = 4
    lh_smooth_sigma = 0.15
    rh_smooth_sigma = 0.20

    def __init__(self, ik = None, **overrides):
        self.ik = default(ik, ViolinHandIK())
        apply_overrides(self, overrides)

    def _lh_hover_pose(self, stop_act, finger):
        hover = stop_act.clone()
        hover[2] = (stop_act[2] + self.lh_hover_lift).clamp(*self.lh_hover_z_bounds)
        hover[9] = 0.05
        hover[10:14] = 0.26
        if finger > 0:
            hover[9 + finger] = max(0.22, stop_act[9 + finger].item() - 0.38)
        return hover

    def retarget(self, events, total_steps, bow_stroke_human = None):
        model = build_violin_model()
        data = mujoco.MjData(model)
        layout = violin_layout()
        stop_pos_all = layout['note_stop_pos']

        # Precompute Left Hand IK poses for every unique (note_idx, finger_hint)
        lh_cache = dict()
        for ev in events:
            key = (ev.note_idx, ev.finger_hint)
            if key in lh_cache:
                continue
            if ev.stop_semitone == 0 or ev.finger_hint == 0:
                target = stop_pos_all[ev.note_idx].clone()
                target[0] = VIOLIN_FRAME_POS[0] + stop_x_local(2)
                target[2] += self.lh_sag_comp_z
                base = self.ik.solve_left_stop(model, data, 1, target)
                lh_cache[key] = self._lh_hover_pose(base, 1)
            else:
                target = stop_pos_all[ev.note_idx].clone()
                target[2] += self.lh_sag_comp_z
                lh_cache[key] = self.ik.solve_left_stop(model, data, ev.finger_hint, target)

        # Precompute Right Hand bow endpoints along each string (linear in stroke_y keeps hair parallel to tangent!)
        rh_bow_end = dict()
        rh_bow_hover = dict()
        for s_idx in range(N_STRINGS):
            rh_bow_end[(s_idx, -1)] = self.ik.solve_right_bow(model, data, s_idx, stroke_y = -0.10, press_depth = self.rh_press_depth)
            rh_bow_end[(s_idx, +1)] = self.ik.solve_right_bow(model, data, s_idx, stroke_y = +0.10, press_depth = self.rh_press_depth)
            rh_bow_hover[(s_idx, -1)] = self.ik.solve_right_bow(model, data, s_idx, stroke_y = -0.10, press_depth = 0., hover_lift = self.rh_hover_lift)
            rh_bow_hover[(s_idx, +1)] = self.ik.solve_right_bow(model, data, s_idx, stroke_y = +0.10, press_depth = 0., hover_lift = self.rh_hover_lift)

        def bow_pose(s_idx, stroke_y, hover = False):
            u = (stroke_y + 0.10) / 0.20
            tbl = rh_bow_hover if hover else rh_bow_end
            return (1. - u) * tbl[(s_idx, -1)] + u * tbl[(s_idx, +1)]

        first_s = events[0].string_idx if events else 3
        traj_lh = repeat(
            self._lh_hover_pose(lh_cache[(events[0].note_idx, events[0].finger_hint)], max(1, events[0].finger_hint))
            if events else VIOLIN_NEUTRAL_LH,
            'a -> t a', t = total_steps
        ).clone()
        cur_bow_y = 0.055 if (events and events[0].bow_dir < 0) else -0.055
        traj_rh = repeat(bow_pose(first_s, cur_bow_y, hover = True), 'a -> t a', t = total_steps).clone()

        for idx, ev in enumerate(events):
            stop_act = lh_cache[(ev.note_idx, ev.finger_hint)]
            hover_lh = self._lh_hover_pose(stop_act, max(1, ev.finger_hint))
            onset = ev.start_step
            release = min(total_steps, ev.start_step + ev.hold_steps)
            prev_ev = events[idx - 1] if idx > 0 else None
            prev_rel = (prev_ev.start_step + prev_ev.hold_steps) if exists(prev_ev) else 0
            gap = onset - prev_rel
            string_change = exists(prev_ev) and (prev_ev.string_idx != ev.string_idx)
            next_ev = events[idx + 1] if (idx + 1) < len(events) else None
            next_gap = (next_ev.start_step - release) if exists(next_ev) else 20
            next_change = exists(next_ev) and (next_ev.string_idx != ev.string_idx)
            same_phrase = exists(next_ev) and (next_gap < self.rest_gap_steps) and (not next_change)
            phrase_end = min(total_steps, next_ev.start_step) if same_phrase else release

            # Left hand: hold cleanly through exact bow turnaround (phrase_end), switching right at onset!
            if idx == 0 or gap >= self.rest_gap_steps:
                app_start = max(prev_rel, onset - self.pre_steps)
                if app_start < onset:
                    anchor = traj_lh[max(0, app_start - 1)].clone()
                    span = onset - app_start + 1
                    alpha = rearrange(arange(1, span, dtype = torch.float32) / span, 't -> t 1')
                    seg = torch.lerp(anchor, hover_lh, alpha)
                    seg[:, :2] = torch.lerp(anchor[:2], stop_act[:2], (alpha * 1.4).clamp(max = 1.))
                    traj_lh[app_start:onset] = seg
            elif string_change and prev_rel < onset:
                # Move smoothly to new string during bow crossing lift
                anchor = traj_lh[max(0, prev_rel - 1)].clone()
                span = onset - prev_rel + 1
                alpha = rearrange(arange(1, span, dtype = torch.float32) / span, 't -> t 1')
                traj_lh[prev_rel:onset] = torch.lerp(anchor, stop_act, alpha)

            # Seat/shift left hand 1 step into the bow turnaround so finger lands cleanly before bow accelerates!
            if onset > 0 and (idx == 0 or gap >= self.rest_gap_steps or string_change or ev.note_idx != prev_ev.note_idx):
                if ev.stop_semitone > 0:
                    traj_lh[onset - 1] = stop_act

            traj_lh[onset:phrase_end] = stop_act
            if not same_phrase:
                traj_lh[release : min(total_steps, release + 3)] = hover_lh

            # Right hand: smooth continuous cosine S-curve detaché modulated by human violinist bow amplitude
            n_bow = max(1, phrase_end - onset)
            human_span = (
                float((bow_stroke_human[onset:phrase_end].max() - bow_stroke_human[onset:phrase_end].min()).item())
                if exists(bow_stroke_human) and phrase_end > onset else 0.5
            )
            stroke_span = min(0.095, max(0.040, 0.0064 * n_bow + 0.014 * min(1., human_span)))
            if idx == 0 or gap >= self.rest_gap_steps:
                # Fresh phrase start from rest: position cleanly at starting bow end during hover approach
                y0 = 0.055 if ev.bow_dir < 0 else -0.055
            else:
                # Continuous bow position from exact end of previous note — NEVER teleport!
                y0 = cur_bow_y
            y1 = max(-0.088, min(0.088, y0 + ev.bow_dir * stroke_span))
            # If near edge and stroke would be cramped, smoothly re-center within bounds
            if abs(y1 - y0) < 0.032:
                y1 = max(-0.088, min(0.088, y0 - ev.bow_dir * stroke_span))
            cur_bow_y = y1

            if idx == 0 or gap >= self.rest_gap_steps or string_change:
                cross_len = 3 if string_change else self.pre_steps
                cross_start = max(0, onset - cross_len) if string_change else max(prev_rel, onset - cross_len)
                if cross_start < onset:
                    anchor_r = traj_rh[max(0, cross_start - 1)].clone()
                    entry_r = bow_pose(ev.string_idx, y0, hover = False)
                    span = onset - cross_start + 1
                    alpha = rearrange(arange(1, span, dtype = torch.float32) / span, 't -> t 1')
                    smooth_a = 0.5 * (1. - torch.cos(math.pi * alpha))
                    seg_r = torch.lerp(anchor_r, entry_r, smooth_a)
                    if string_change:
                        # Arched bridge clearance (+16mm) for clean single-string crossing in both directions
                        seg_r[:, 2] += 0.016 * torch.sin(math.pi * alpha[:, 0])
                    traj_rh[cross_start:onset] = seg_r

            # Cosine S-curve stroke: 1-step anticipatory bow lead aligns physical hair zero-crossing with exact note onset!
            for k in range(n_bow):
                frac = (k + 0.5) / n_bow
                s_curve = 0.5 * (1. - math.cos(math.pi * frac))
                t_cmd = max(0, onset + k - (1 if (idx > 0 and gap < self.rest_gap_steps and not string_change) else 0))
                traj_rh[t_cmd] = bow_pose(ev.string_idx, y0 + (y1 - y0) * s_curve, hover = False)
            if idx > 0 and gap < self.rest_gap_steps and not string_change and (onset + n_bow - 1) < total_steps:
                traj_rh[onset + n_bow - 1] = bow_pose(ev.string_idx, y1, hover = False)

            if not same_phrase:
                lift_end = min(total_steps, release + 3)
                if lift_end > release:
                    span = lift_end - release + 1
                    alpha = rearrange(arange(1, span, dtype = torch.float32) / span, 't -> t 1')
                    traj_rh[release:lift_end] = torch.lerp(
                        bow_pose(ev.string_idx, y1, hover = False),
                        bow_pose(ev.string_idx, y1, hover = True),
                        alpha
                    )

        traj_lh[:, :9] = gaussian_smooth_1d(traj_lh[:, :9], sigma = self.lh_smooth_sigma, dim = 0)
        traj_rh = gaussian_smooth_1d(traj_rh, sigma = self.rh_smooth_sigma, dim = 0)
        return cat((traj_lh, traj_rh), dim = -1).clamp(VIOLIN_ACT_LOW, VIOLIN_ACT_HIGH)

def run_violin_human2sim(
    data_dir = 'data',
    start_sec = 15.5,
    duration_sec = 28.4,
    use_cache = True,
    video_path = None,
    audio_path = None
):
    if exists(video_path) and exists(audio_path):
        mp4_path, wav_path = Path(video_path), Path(audio_path)
    else:
        mp4_path, wav_path = ensure_violin_clip(data_dir, start_sec = start_sec, duration_sec = duration_sec)
    frames_rgb = load_video_frames(mp4_path)
    audio_np, sr = librosa.load(str(wav_path), sr = DEFAULT_SAMPLE_RATE, mono = True)

    tag = f'{mp4_path.stem}_{int(round(start_sec * 10))}_{int(duration_sec)}s' if exists(video_path) else f'{int(round(start_sec * 10))}_{int(duration_sec)}s'
    cache_path = Path(data_dir) / f'real_violin_mp_cache_{tag}.npz'
    mp_out = None
    if use_cache and cache_path.exists():
        cached = np.load(cache_path)
        if cached['lh_lm21_px'].shape[0] == len(frames_rgb):
            mp_out = {k: to_tensor(cached[k]) for k in cached.files}

    if not exists(mp_out):
        mp_out = ViolinBimanualHandTracker(data_dir = data_dir).track(frames_rgb)
        if use_cache:
            np.savez_compressed(cache_path, **{k: to_numpy(v) for k, v in mp_out.items()})

    calib = ViolinDetector().detect(frames_rgb, mp_out['lh_lm21_px'], mp_out['rh_lm21_px'])
    extracted = ViolinAudioExtractor(calib = calib).extract(
        frames_rgb, mp_out['lh_lm21_px'], mp_out['rh_lm21_px'],
        audio_wav = to_tensor(audio_np), sr = sr, wav_path = wav_path
    )
    events = extracted.pop('events')
    bow_stroke_human = extracted.pop('bow_stroke_human')
    layout = violin_layout()
    a_retarget = ViolinHandRetargeter().retarget(events, len(frames_rgb), bow_stroke_human = bow_stroke_human)

    return ViolinCapture(
        frames_rgb = frames_rgb,
        lh_lm21_px = mp_out['lh_lm21_px'],
        rh_lm21_px = mp_out['rh_lm21_px'],
        lh_det_rate = mp_out['lh_det_rate'][0].item(),
        rh_det_rate = mp_out['rh_det_rate'][0].item(),
        calib = calib,
        extracted_events = events,
        bow_stroke_human = bow_stroke_human,
        a_retarget = a_retarget,
        note_stop_pos = layout['note_stop_pos'],
        bow_pos_world = layout['bow_pos_world'],
        signals = dict(audio = extracted)
    )

# physics-driven bowed-string Helmholtz synthesizer & pure-audio judge

def _causal_helmholtz_energy(
    has_finger,
    hz_inst,
    drive,
    speaking,
    f_open,
    tau_up = 0.035,
    tau_dn = 0.014,
    node_damp_keep = 0.10,
    boundary_drive_scale = 0.15
):
    """Causal 1st-order Guettler Helmholtz standing-wave energy ODE (zero future lookahead)."""
    alpha_up = 1. - math.exp(-CTRL_DT / tau_up)
    alpha_dn = 1. - math.exp(-CTRL_DT / tau_dn)
    energy = 0.
    prev_stopped = False
    prev_hz = f_open
    out = []

    for cur_f, cur_hz, d_raw, spk in zip(has_finger.tolist(), hz_inst.tolist(), drive.tolist(), speaking.tolist()):
        boundary_changed = (
            cur_f != prev_stopped
            or abs(12. * math.log2(max(50., cur_hz) / max(50., prev_hz))) > 0.35
        )
        if boundary_changed:
            energy *= node_damp_keep
        d_t = d_raw * (boundary_drive_scale if boundary_changed else 1.)
        energy = (energy + alpha_up * (d_t - energy)) if spk else (energy * (1. - alpha_dn))
        out.append(energy if (spk or energy > 0.08) else 0.)
        prev_stopped = cur_f
        prev_hz = cur_hz

    return tensor(out, dtype = torch.float32)

def extract_violin_physical_state(qpos_seq, kin = None, violin_params = None):
    """Extract causal per-string Helmholtz energy, Schelleng rosin screech, and continuous fretless Hz from MuJoCo qpos."""
    qpos = to_tensor(qpos_seq)
    total_steps = size(qpos, '[t] d')
    q_stop = qpos[:, :N_STRINGS]
    q_bow = qpos[:, N_STRINGS:N_VIOLIN_DOFS]
    q_hand = qpos[:, VIOLIN_HAND_DOF_START:]

    if not exists(kin):
        kin = ViolinKinematics(build_violin_model())

    with torch.no_grad():
        tips, bow_pts = kin(q_hand)                             # tips: (T, 2, 5, 3), bow_pts: (T, 2, 3)

    bow_frog, bow_tip = bow_pts[:, 0], bow_pts[:, 1]
    bow_dir = bow_tip - bow_frog
    bow_dir = bow_dir / bow_dir.norm(dim = -1, keepdim = True).clamp(min = 1e-6)

    bow_mid = 0.5 * (bow_frog + bow_tip)
    mid_vel = pad_left_at_dim(bow_mid.diff(dim = 0), 1, dim = 0) / CTRL_DT
    bow_vel = (mid_vel * bow_dir).sum(dim = -1)
    bow_speed = bow_vel.abs()

    # Map LH fingertips into violin_frame local coordinates under (violin_dx, dy, dz, yaw)
    p = default(violin_params, ViolinPhysicsParams())
    loc = world_to_frame_points(tips[:, 0], p.violin_dx, p.violin_dy, p.violin_dz, p.violin_yaw, origin = VIOLIN_FRAME_POS)
    f_x, f_y, f_z = loc[:, 1:5, 0], loc[:, 1:5, 1], loc[:, 1:5, 2]

    freq_hz = zeros((total_steps, N_STRINGS))
    stopped = zeros((total_steps, N_STRINGS), dtype = torch.bool)
    bow_active = zeros((total_steps, N_STRINGS))
    screech = zeros((total_steps, N_STRINGS))

    for s_idx in range(N_STRINGS):
        f_open = STRING_OPEN_HZ[s_idx]
        str_z = rearrange(FB_STRING_Z - q_stop[:, s_idx], 't -> t 1')
        rad_dist = torch.hypot(f_y - FB_STRING_Y[s_idx], f_z - str_z)
        on_string = (
            (rad_dist <= STOP_COL_RAD + 0.0046 + 0.0020)
            & (f_x >= FB_START_X - 0.005)
            & (f_x <= NUT_X + 0.008)
        )
        # Highest stop (closest to bridge = minimum x) sets vibrating length L_eff = x_stop - BRIDGE_X
        min_x = where(on_string, f_x, full(f_x.shape, 1e3)).min(dim = -1).values
        has_finger = on_string.any(dim = -1) & (q_stop[:, s_idx] >= STRING_STOP_THRESH)
        stopped[:, s_idx] = has_finger

        l_eff = (min_x - BRIDGE_X).clamp(min = VIOLIN_SCALE_LEN * 0.45, max = VIOLIN_SCALE_LEN)
        hz_inst = where(has_finger, f_open * (VIOLIN_SCALE_LEN / l_eff), full((total_steps,), f_open))
        freq_hz[:, s_idx] = hz_inst

        # Helmholtz slip-stick drive requires both bow normal contact and bow hair speed
        qb = q_bow[:, s_idx]
        press_s = ((qb - BOW_CONTACT_RELEASE) / max(1e-4, BOW_CONTACT_THRESH - BOW_CONTACT_RELEASE)).clamp(0., 1.25)
        speed_s = ((bow_speed - 0.65 * BOW_SPEED_THRESH) / max(1e-4, 1.5 * BOW_SPEED_THRESH)).clamp(0., 1.2)
        speaking = (qb >= BOW_CONTACT_THRESH) & (bow_speed >= BOW_SPEED_THRESH)
        drive = where(speaking, (press_s * speed_s).clamp(0., 1.2), zeros(total_steps))

        # Schelleng maximum bow force: overpressing or excessive force/speed collapses tone into rosin crunch
        excess_press = ((qb - BOW_OVERPRESS_THRESH) / 0.0020).clamp(0., 1.5)
        excess_ratio = ((qb / bow_speed.clamp(min = 0.04) - 0.048) / 0.025).clamp(0., 1.5)
        heavy_mask = (qb >= BOW_OVERPRESS_THRESH - 0.0010).float()
        screech[:, s_idx] = (excess_press + 0.55 * excess_ratio * heavy_mask).clamp(0., 1.) * speaking.float()
        bow_active[:, s_idx] = _causal_helmholtz_energy(has_finger, hz_inst, drive, speaking, f_open)

    return dict(
        q_stop = q_stop,
        q_bow = q_bow,
        bow_vel = bow_vel,
        bow_active = bow_active,
        screech = screech,
        freq_hz = freq_hz,
        stopped = stopped
    )

def extract_violin_note_events_from_state(phys_state, min_note_steps = 4, rev_vel_thresh = 0.095, max_screech = 0.45):
    """Extract sounded discrete (onset_step, note_idx) events from physical violin state."""
    bow_active = phys_state['bow_active']
    bow_vel = phys_state['bow_vel']
    freq_hz = phys_state['freq_hz']
    screech = phys_state.get('screech', torch.zeros_like(bow_active))
    total_steps = size(bow_active, '[t] s')
    onsets = []

    for s_idx in range(N_STRINGS):
        clean_amp = bow_active[:, s_idx] * (1. - 0.85 * screech[:, s_idx])
        act = ((clean_amp > 0.18) & (screech[:, s_idx] <= max_screech)).tolist()
        hz = freq_hz[:, s_idx].tolist()
        vel = bow_vel.tolist()

        cur_note = None
        cur_dir = 0
        cur_start = -1
        for t in range(total_steps):
            if not act[t]:
                cur_note = None
                cur_dir = 0
                continue
            midi_f = hz_to_midi(max(50., hz[t]))
            note_idx = int(round(midi_f)) - VIOLIN_MIDI_START
            cents_err = abs(midi_f - round(midi_f)) * 100.
            if not (0 <= note_idx < N_VIOLIN_NOTES) or cents_err > 42.:
                note_idx = -1
            bdir = (1 if vel[t] > 0. else -1) if abs(vel[t]) >= rev_vel_thresh else 0
            if cur_dir == 0 and bdir != 0:
                cur_dir = bdir
            sustained_rev = (
                cur_dir != 0 and bdir != 0 and bdir != cur_dir
                and (t - cur_start) >= min_note_steps
                and (t + 1) < total_steps and vel[t + 1] * bdir >= rev_vel_thresh
            )
            is_new = (cur_note is None) or (note_idx != cur_note) or sustained_rev
            if is_new and note_idx >= 0:
                next_ok = False
                if (t + 1) < total_steps and act[t + 1]:
                    m_nxt = hz_to_midi(max(50., hz[t + 1]))
                    next_ok = (int(round(m_nxt)) - VIOLIN_MIDI_START == note_idx) and (abs(m_nxt - round(m_nxt)) * 100. <= 42.)
                if next_ok:
                    onsets.append((t, note_idx))
                    cur_note = note_idx
                    cur_dir = bdir
                    cur_start = t
            elif note_idx < 0:
                cur_note = None

    return sorted(onsets)

def evaluate_violin_performance(qpos_seq, events, kin = None, violin_params = None, onset_tol_steps = 6):
    """Score violin rollout physically from MuJoCo sensors (bow contact, bow speed, fretless intonation)."""
    phys = extract_violin_physical_state(qpos_seq, kin = kin, violin_params = violin_params)
    return match_onsets(extract_violin_note_events_from_state(phys), events, onset_tol_steps = onset_tol_steps), phys

class ViolinSynthesizer:
    """Physics-driven bowed-string Helmholtz synthesizer with Stradivarius body formants."""
    sample_rate = DEFAULT_SAMPLE_RATE
    ctrl_dt = CTRL_DT
    num_harmonics = 7
    # Stradivarius acoustic body resonance formants: (center_hz, bandwidth_hz, gain)
    body_formants = (
        (280., 55., 1.15),                  # A0 Helmholtz air resonance
        (485., 85., 1.35),                  # B1-/B1+ main wood modes
        (1050., 220., 0.95),                # mid-body ring
        (2550., 450., 1.25)                 # bridge hill brilliance
    )
    rosin_noise_gain = 0.022
    screech_noise_gain = 1.65               # broadband aperiodic Schelleng rosin crunch when overpressing bow
    norm_gain = 0.85
    eps = 1e-6

    def __init__(self, sample_rate = DEFAULT_SAMPLE_RATE, ctrl_dt = CTRL_DT, **overrides):
        self.sample_rate = sample_rate
        self.ctrl_dt = ctrl_dt
        apply_overrides(self, overrides)

    def _body_gain(self, freqs_hz):
        # Vectorized Stradivarius resonance transfer curve for harmonic frequencies
        gain = torch.full_like(freqs_hz, 0.35)
        for f0, bw, g in self.body_formants:
            gain = gain + g / (1. + ((freqs_hz - f0) / bw).square())
        return gain

    def synthesize_from_state(self, phys_state, out_path = None):
        bow_active = to_tensor(phys_state['bow_active'])        # (T, 4)
        freq_hz = to_tensor(phys_state['freq_hz'])              # (T, 4)
        bow_vel = to_tensor(phys_state['bow_vel'])              # (T,)
        screech = to_tensor(phys_state.get('screech', torch.zeros_like(bow_active)))
        num_steps = size(bow_active, '[t] s')
        hop = int(round(self.ctrl_dt * self.sample_rate))
        num_samples = num_steps * hop

        audio = zeros(num_samples, dtype = torch.float64)
        gen = make_generator(1337)
        t_sample = linspace(0., float(num_steps - 1), num_samples, dtype = torch.float64)
        idx0 = t_sample.long().clamp(0, num_steps - 2)
        frac = t_sample - idx0.double()

        # Authentic bow-reversal dip ONLY on true sustained direction reversals (never on zero-velocity micro-jitter!)
        art_env = ones(num_steps, dtype = torch.float32)
        prev_v = shift_right(bow_vel, 1, dim = 0, pad_value = 0.)
        hard_rev = (prev_v * bow_vel) < -(0.045 ** 2)
        art_env[hard_rev] = 0.14

        for s_idx in range(N_STRINGS):
            amp_ctrl = (bow_active[:, s_idx] * art_env).double()
            if amp_ctrl.max().item() < 1e-4:
                continue
            screech_ctrl = screech[:, s_idx].double().clamp(0., 1.)
            hz_raw = freq_hz[:, s_idx].double().clamp(min = 150., max = 2400.)
            # Hold last sounding pitch across brief release decays so fading tails never jump to open string!
            hz_ctrl = hz_raw.clone()
            last_hz = float(STRING_OPEN_HZ[s_idx])
            active_flag = (bow_active[:, s_idx] > 0.08).tolist()
            for t_i in range(num_steps):
                if active_flag[t_i]:
                    last_hz = hz_raw[t_i].item()
                else:
                    hz_ctrl[t_i] = last_hz

            # Smooth step-to-sample amplitude & screech interpolation with clean per-sample pitch hold
            amp_s = torch.lerp(amp_ctrl[idx0], amp_ctrl[idx0 + 1], frac)
            screech_s = torch.lerp(screech_ctrl[idx0], screech_ctrl[idx0 + 1], frac)
            step_idx_s = t_sample.round().long().clamp(0, num_steps - 1)
            hz_s = hz_ctrl[step_idx_s]
            # Short 3 ms fade at pitch jumps to eliminate phase-slope clicks
            pitch_jump = pad_left_at_dim((hz_s[1:] - hz_s[:-1]).abs() > 2., 1, dim = 0, value = False)
            if pitch_jump.any().item():
                fade_len = min(80, hop // 4)
                for j_idx in pitch_jump.nonzero(as_tuple = True)[0].tolist():
                    lo_j = max(0, j_idx - fade_len)
                    hi_j = min(num_samples, j_idx + fade_len)
                    ramp = torch.abs(linspace(-1., 1., hi_j - lo_j, dtype = torch.float64))
                    amp_s[lo_j:hi_j] *= ramp

            phase = torch.cumsum(2. * math.pi * hz_s / self.sample_rate, dim = 0)

            # Helmholtz bowed-string sawtooth harmonics weighted by Stradivarius body formants
            str_wave = zeros(num_samples, dtype = torch.float64)
            for h in range(1, self.num_harmonics + 1):
                h_freq = hz_s * h
                nyq_mask = (h_freq < 0.45 * self.sample_rate).double()
                b_gain = self._body_gain(h_freq)
                str_wave = str_wave + (b_gain * nyq_mask / (h ** 1.12)) * torch.sin(h * phase)

            # Schelleng overpress collapses clean periodic Helmholtz tone into gritty subharmonic + broadband rosin crunch!
            raw_noise = torch.randn(num_samples, generator = gen, dtype = torch.float64)
            rosin = raw_noise * self.rosin_noise_gain
            # Subharmonic chatter (~0.37*f0) + broadband rosin crunch when screech > 0
            crunch = (raw_noise * self.screech_noise_gain + 0.55 * torch.sin(0.37 * phase + 2.5 * raw_noise)) * screech_s
            tonal_keep = (1. - 0.88 * screech_s).clamp(min = 0.08)
            audio = audio + amp_s * (tonal_keep * str_wave + rosin + crunch)

        peak = audio.abs().max().item()
        if peak > self.eps:
            audio = (audio / max(peak, 0.85) * self.norm_gain).clamp(-1., 1.)
        out = audio.float()
        if exists(out_path):
            write_wav(out, out_path, sample_rate = self.sample_rate)
        return out

    def synthesize(self, qpos_seq, kin = None, violin_params = None, out_path = None):
        phys = extract_violin_physical_state(qpos_seq, kin = kin, violin_params = violin_params)
        return self.synthesize_from_state(phys, out_path = out_path)

    def synthesize_ideal_events(self, events, total_steps, out_path = None):
        """Synthesize an ideal ceiling reference directly from target ViolinNoteEvents."""
        bow_active = zeros((total_steps, N_STRINGS))
        freq_hz = repeat(tensor(STRING_OPEN_HZ, dtype = torch.float32), 's -> t s', t = total_steps).clone()
        bow_vel = zeros(total_steps)
        for ev in events:
            t0 = ev.start_step
            t1 = min(total_steps, ev.start_step + ev.hold_steps)
            if t1 <= t0:
                continue
            hz = midi_to_hz(VIOLIN_MIDI_START + ev.note_idx)
            bow_active[t0:t1, ev.string_idx] = 0.90
            freq_hz[t0:t1, ev.string_idx] = hz
            bow_vel[t0:t1] = float(ev.bow_dir) * 0.25
        phys = dict(bow_active = bow_active, freq_hz = freq_hz, bow_vel = bow_vel)
        return self.synthesize_from_state(phys, out_path = out_path)

class ViolinTranscriber(CQTTranscriber):
    """Pure-audio CQT violin transcriber detecting pitch onsets, bow-change re-articulations & double-stop grazes."""
    harmonic_weights = ((12, 1.05), (19, 0.85), (24, 0.65), (28, 0.45))
    attack_thresh = 0.36
    peak_thresh = 0.72
    min_gap = 4
    post_win = 4
    tail_margin = 2
    neighbor_ratio = 0.58
    check_intonation = True
    prune_overtone_shifts = (12, 19, 24, 28)
    return_cents = True

    def transcribe(self, audio_robot, sr, total_steps, n_bins = N_VIOLIN_NOTES, midi_base = VIOLIN_MIDI_START):
        return super().transcribe(audio_robot, sr, total_steps, n_bins = n_bins, midi_base = midi_base)

    def __call__(self, audio_robot, sr, total_steps, n_bins = N_VIOLIN_NOTES, midi_base = VIOLIN_MIDI_START):
        return self.transcribe(audio_robot, sr, total_steps, n_bins = n_bins, midi_base = midi_base)

class ViolinAudioJudge(AudioReconstructionJudge):
    """Pure-audio SignalJudge for Shadow Hands Violin (never peeks at joint angles or ground truth)."""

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
        synth = default(synthesizer, ViolinSynthesizer(sample_rate = sr))
        super().__init__(
            audio_human_ref = audio_human_ref,
            sr = sr,
            cqt_real_ref = cqt_real_ref,
            target_events = target_events,
            midi_base = VIOLIN_MIDI_START,
            chroma_octaves = 3,
            onset_tol_steps = onset_tol_steps,
            transcriber = default(transcriber, ViolinTranscriber(silence_thresh = self.silence_thresh)),
            synthesizer = synth,
            audio_from_report = lambda rep, wav_out = None: synth.synthesize_from_state(rep.signals['phys_state'], out_path = wav_out),
            **overrides
        )

# rollout, hidden RealRobotEnv, gap measurement & GPU CEM ViolinSysIDSolver

class ViolinRolloutTrace(NamedTuple):
    actions_sent: Tensor
    qpos: Tensor
    qvel: Tensor
    violin_q: Tensor

@dataclass
class ViolinRealTestReport:
    test_name: str
    actions_sent: Tensor
    qpos_obs: Tensor
    qvel_obs: Tensor
    violin_q: Tensor                        # (T, 8): [0:4] fingerboard stop, [4:8] bow contact
    score_eval: ScoreEval
    rgb_hero: np.ndarray | None = None
    signals: dict[str, Any] = field(default_factory = dict)

    @property
    def key_angles(self):                   # alias for generic SignalJudge compatibility
        return self.violin_q

def rollout_violin(model, params, step_fn, a_init, total_steps, gen = None, vel_noise_mult = 5.):
    trace = rollout_bimanual(
        model, params, step_fn, a_init, total_steps,
        hand_dof_start = VIOLIN_HAND_DOF_START, n_env_dofs = N_VIOLIN_DOFS,
        act_low = VIOLIN_ACT_LOW, act_high = VIOLIN_ACT_HIGH,
        synergy_fn = violin_synergy_2h_to_ctrl_41, gen = gen, vel_noise_mult = vel_noise_mult,
        vision_fovy = VIOLIN_VISION_FOVY
    )
    return ViolinRolloutTrace(trace.actions_sent, trace.qpos, trace.qvel, trace.key_angles)

class ViolinRealRobotEnv:
    """Isolated hidden vanilla MuJoCo C real-robot violin evaluator (zero peeking)."""

    def __init__(self, target_events, total_steps, hidden_params = None, seed = 2026, eval_seed_stride = 100):
        self.__true_params = default(hidden_params, DEFAULT_REAL_VIOLIN_PARAMS).copy()
        self._model = build_violin_model(params = self.__true_params)
        self._kin = ViolinKinematics(self._model)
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
        render_width = 480,
        render_height = 368,
        render_stride = 2,
        render_max_steps = 1420
    ):
        self._eval_count += 1
        gen = make_generator(self._seed + self._eval_seed_stride * self._eval_count)
        trace = rollout_violin(self._model, self.__true_params, policy_step_fn, a_init_28, self._total_steps, gen = gen)

        rgb_hero = None
        if render_hero:
            rgb_hero = render_shadow_frames(
                self._model, trace.qpos, camera = 'cam_hero',
                width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
            )

        score, phys_state = evaluate_violin_performance(
            trace.qpos, self._gt_events, kin = self._kin, violin_params = self.__true_params
        )
        # Synthesize the real violin's acoustic microphone recording (zero leakage of __true_params!)
        audio_wav = ViolinSynthesizer().synthesize_from_state(phys_state)
        return ViolinRealTestReport(
            test_name = test_name,
            actions_sent = trace.actions_sent,
            qpos_obs = trace.qpos,
            qvel_obs = trace.qvel,
            violin_q = trace.violin_q,
            score_eval = score,
            rgb_hero = rgb_hero,
            signals = dict(violin_q = trace.violin_q, phys_state = phys_state, audio_wav = audio_wav)
        )

def measure_violin_sim_vs_real_gap(sim_params, report):
    model = build_violin_model(params = sim_params)
    data = mujoco.MjData(model)
    data.qpos[:] = to_numpy(report.qpos_obs[0])
    data.qvel[:] = to_numpy(report.qvel_obs[0])
    mujoco.mj_forward(model, data)

    latency = max(0, sim_params.action_latency)
    finger_bias = tensor(sim_params.finger_bias, dtype = torch.float32)
    q_sim = [report.qpos_obs[0]]

    for step in range(1, size(report.actions_sent, '[t] a')):
        act = report.actions_sent[max(0, step - latency)]
        data.ctrl[:] = to_numpy(violin_synergy_2h_to_ctrl_41(act, finger_bias_10 = finger_bias))
        mujoco.mj_step(model, data, nstep = SUBSTEPS)
        q_sim.append(to_tensor(data.qpos))

    q_sim_all = stack(q_sim)
    hand_diff = q_sim_all[1:, VIOLIN_HAND_DOF_START:] - report.qpos_obs[1:, VIOLIN_HAND_DOF_START:]
    str_diff = q_sim_all[1:, :N_VIOLIN_DOFS] - report.qpos_obs[1:, :N_VIOLIN_DOFS]
    sim_stop = q_sim_all[1:, :N_STRINGS] >= STRING_STOP_THRESH
    real_stop = report.qpos_obs[1:, :N_STRINGS] >= STRING_STOP_THRESH
    sim_bow = q_sim_all[1:, N_STRINGS:N_VIOLIN_DOFS] >= BOW_CONTACT_THRESH
    real_bow = report.qpos_obs[1:, N_STRINGS:N_VIOLIN_DOFS] >= BOW_CONTACT_THRESH

    return dict(
        hand_rmse = hand_diff.square().mean().sqrt().item(),
        string_rmse = str_diff.square().mean().sqrt().item(),
        contact_binary_acc = 0.5 * (
            (sim_stop == real_stop).float().mean().item() + (sim_bow == real_bow).float().mean().item()
        )
    )

class ViolinSysIDLossWeights(NamedTuple):
    hand_pos: float
    hand_vel: float
    str_pos: float
    str_bin: float
    audio_pitch: float = 0.

class ViolinSysIDRun(NamedTuple):
    engine: Any
    model: Any
    hand_weights_sq: Tensor
    lo: Tensor
    hi: Tensor
    min_std: Tensor
    num_elites: int
    gen: torch.Generator
    audio_anchors: list[dict[str, Tensor]] = []

class ViolinSysIDSolver:
    """GPU-batched CEM System Identification for hidden violin pose, string stiffness & Shadow Hand dynamics."""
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
    finger_init_std = 0.048
    finger_refine_std = 0.012
    finger_refine_gens = 2
    hand_vel_scale = 0.06
    slide_xy_weight = 14.
    slide_z_sag_weight = 38.
    bias_dof_weight = 3.0
    contact_str_thresh = 0.0012
    contact_frame_weight = 0.65
    free_frame_weight = 1.35
    active_str_thresh = 0.0008
    active_str_weight = 45.
    mean_ema = 0.75
    std_ema = 0.65
    std_decay = 0.62
    finger_mean_ema = 0.78
    finger_std_decay = 0.55
    finger_min_std = 0.0020
    global_init_std = (0.0060, 0.0055, 0.0048, 0.016, 0.55, 0.40, 0.28, 0.30, 0.35)
    global_min_std = (0.00025, 0.00025, 0.00025, 0.0010, 0.025, 0.025, 0.012, 0.012, 0.018)

    search_bounds = dict(
        violin_dx = (-0.015, 0.015),
        violin_dy = (-0.015, 0.015),
        violin_dz = (-0.012, 0.012),
        violin_yaw = (-0.045, 0.045),
        string_stiffness_scale = (0.50, 2.60),
        string_damping_scale = (0.50, 2.40),
        wrist_kp_scale = (0.40, 1.50),
        finger_kp_scale = (0.40, 1.50),
        hand_damping_scale = (0.50, 2.20),
        finger_bias = (-0.10, 0.10)
    )
    loss_weights = dict(
        hand_global = ViolinSysIDLossWeights(24., 14., 80., 0.00, 0.0),
        violin = ViolinSysIDLossWeights(4., 0., 2800., 1.35, 0.28),
        joint = ViolinSysIDLossWeights(18., 10., 2200., 1.00, 0.22),
        fingers = ViolinSysIDLossWeights(18., 10., 2200., 1.00, 0.0)
    )

    def __init__(self, n_candidates = 96, n_generations = 5, elite_frac = 0.16, **overrides):
        self.n_candidates = n_candidates
        self.n_generations = n_generations
        self.elite_frac = elite_frac
        apply_overrides(self, overrides)

    def _hand_weights_sq(self, prioritize_gravity_sag):
        weights = ones(N_VIOLIN_STATE_HAND, dtype = torch.float64)
        weights[[0, 1, N_DOFS_1H, N_DOFS_1H + 1]] = self.slide_xy_weight
        weights[[2, N_DOFS_1H + 2]] = self.slide_z_sag_weight if prioritize_gravity_sag else self.slide_xy_weight
        weights[VIOLIN_BIAS_DOFS_10] = self.bias_dof_weight
        weights[N_VIOLIN_HAND_CTRL:] = 2.0                          # passive Tourte rh_bow_pitch proprioception
        return weights.square()

    def _build_audio_pitch_anchors(self, model, reports):
        """Extract stopped-note microphone pitch anchors purely from recorded real audio (breaks fretless +dx/-dx symmetry!)."""
        kin = ViolinKinematics(model)
        anchors = []
        for report in reports:
            audio_wav = report.signals.get('audio_wav')
            if not exists(audio_wav):
                anchors.append(None)
                continue
            num_steps = size(report.qpos_obs, '[t] d')
            f0, voiced = extract_microphone_f0(
                audio_wav, DEFAULT_SAMPLE_RATE, num_steps, VIOLIN_MIDI_START - 1, VIOLIN_MIDI_END + 1
            )
            q_stop = report.qpos_obs[:num_steps, :N_STRINGS]
            q_bow = report.qpos_obs[:num_steps, N_STRINGS:N_VIOLIN_DOFS]

            # Select clean single-string stopped-and-bowed frames where fretless pitch directly observes (violin_dx, yaw)
            sel_ts, sel_s, sel_f0 = [], [], []
            for t in range(2, num_steps - 2):
                if not voiced[t].item():
                    continue
                bow_on = (q_bow[t] >= BOW_CONTACT_THRESH).nonzero(as_tuple = True)[0]
                if len(bow_on) != 1:
                    continue
                s_idx = int(bow_on[0].item())
                if q_stop[t, s_idx].item() < STRING_STOP_THRESH + 0.0005:
                    continue
                if q_stop[t - 1, s_idx].item() < STRING_STOP_THRESH or q_stop[t + 1, s_idx].item() < STRING_STOP_THRESH:
                    continue
                f0_val = f0[t].item()
                if f0_val > STRING_OPEN_HZ[s_idx] * (2. ** (0.45 / 12.)):
                    sel_ts.append(t)
                    sel_s.append(s_idx)
                    sel_f0.append(f0_val)

            if len(sel_ts) < 6:
                anchors.append(None)
                continue

            ts_t = tensor(sel_ts, dtype = torch.long)
            with torch.no_grad():
                tips, _ = kin(report.qpos_obs[ts_t, VIOLIN_HAND_DOF_START:])
            anchors.append(dict(
                lh_tips = tips[:, 0, 1:5].double(),                 # (N, 4, 3) fingers 1..4 in world coords
                str_idx = tensor(sel_s, dtype = torch.long),        # (N,)
                str_y = tensor([FB_STRING_Y[s] for s in sel_s], dtype = torch.float64),
                q_stop_s = q_stop[ts_t, tensor(sel_s, dtype = torch.long)].double(),
                f_open = tensor([STRING_OPEN_HZ[s] for s in sel_s], dtype = torch.float64),
                f0_mic = tensor(sel_f0, dtype = torch.float64)
            ))
        return anchors

    @staticmethod
    def _audio_pitch_loss(candidates, audio_anchors):
        """Vectorized acoustic intonation residual (in semitones^2) over all W CEM candidates."""
        w = size(candidates, '[w] d')
        dx = candidates[:, 0]
        dy = candidates[:, 1]
        dz = candidates[:, 2]
        yaw = candidates[:, 3]
        base = tensor(VIOLIN_FRAME_POS, dtype = torch.float64)
        orig = stack((base[0] + dx, base[1] + dy, base[2] + dz), dim = -1)       # (W, 3)
        cy = torch.cos(-yaw)                                                     # (W,)
        sy = torch.sin(-yaw)

        loss_acc = zeros(w, dtype = torch.float64)
        n_valid = 0
        for anc in audio_anchors:
            if not exists(anc):
                continue
            lh_tips = anc['lh_tips']                                             # (N, 4, 3)
            rel = lh_tips[None] - orig[:, None, None, :]                         # (W, N, 4, 3)
            loc_x = cy[:, None, None] * rel[..., 0] - sy[:, None, None] * rel[..., 1]
            loc_y = sy[:, None, None] * rel[..., 0] + cy[:, None, None] * rel[..., 1]
            loc_z = rel[..., 2]

            str_y = anc['str_y'][None, :, None]
            str_z = (FB_STRING_Z - anc['q_stop_s'])[None, :, None]
            # Pick the finger closest radially to the stopped string (smoothly handles candidate dy/dz offsets!)
            rad = torch.hypot(loc_y - str_y, loc_z - str_z)
            # Soft-min over fingers contacting within 20mm (falls back cleanly to closest finger)
            on_str = (rad <= STOP_COL_RAD + 0.0046 + 0.0055) & (loc_x >= FB_START_X - 0.01) & (loc_x <= NUT_X + 0.015)
            x_masked = where(on_str, loc_x, full(loc_x.shape, 1e3, dtype = torch.float64))
            min_x, _ = x_masked.min(dim = -1)
            closest_f = rad.argmin(dim = -1, keepdim = True)
            fallback_x = loc_x.gather(-1, closest_f).squeeze(-1)
            stop_x = where(on_str.any(dim = -1), min_x, fallback_x)

            l_eff = (stop_x - BRIDGE_X).clamp(min = VIOLIN_SCALE_LEN * 0.45, max = VIOLIN_SCALE_LEN)
            f_pred = anc['f_open'][None, :] * (VIOLIN_SCALE_LEN / l_eff)
            err_semi = 12. * torch.log2(f_pred / anc['f0_mic'][None, :])
            # Robust Huber + median pitch residual (immune to occasional pYIN octave glitches; convex in violin_dx!)
            med_sq = err_semi.abs().median(dim = 1).values.clamp(max = 1.5).square()
            trim_sq = err_semi.clamp(-0.9, 0.9).square().mean(dim = 1)
            loss_acc = loss_acc + 0.6 * med_sq + 0.4 * trim_sq
            n_valid += 1

        return loss_acc / max(1, n_valid)

    def _evaluate(self, engine, model, reports, latency, window, hand_weights_sq, candidates, loss_mode, audio_anchors = ()):
        w = size(candidates, '[w] d')
        n_global = len(VIOLIN_GLOBAL_KEYS)
        world_tables = {key: candidates[:, idx].float() for idx, key in enumerate(VIOLIN_GLOBAL_KEYS)}
        apply_violin_world_params_to_engine(engine, model, world_tables)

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
            str_pos_loss = 0.
            str_bin_loss = 0.
            finger_loss = 0.
            num_checks = 0

            for offset in range(window_len):
                act = repeat(report.actions_sent[max(0, t_start + offset - latency)], 'a -> w a', w = w)
                ctrl = violin_synergy_2h_to_ctrl_41(act, finger_bias_10 = finger_bias)
                engine.step(ctrl = mx.array(to_numpy(ctrl)), substeps = SUBSTEPS)

                if not divisible_by(offset, self.eval_stride) and offset != window_len - 1:
                    continue

                num_checks += 1
                q_sim_np, v_sim_np = engine.get_state()
                q_sim = to_tensor(q_sim_np, dtype = torch.float64)
                v_sim = to_tensor(v_sim_np, dtype = torch.float64)
                q_real = report.qpos_obs[t_start + offset].double()
                v_real = report.qvel_obs[t_start + offset].double()

                hand_pos_err = q_sim[:, VIOLIN_HAND_DOF_START:] - q_real[VIOLIN_HAND_DOF_START:]
                hand_vel_err = v_sim[:, VIOLIN_HAND_DOF_START:] - v_real[VIOLIN_HAND_DOF_START:]
                real_str = q_real[:N_VIOLIN_DOFS]
                sim_str = q_sim[:, :N_VIOLIN_DOFS]

                if loss_mode in ('hand_global', 'fingers'):
                    in_contact = real_str.max().item() > self.contact_str_thresh
                    frame_w = self.contact_frame_weight if in_contact else self.free_frame_weight
                else:
                    frame_w = 1.

                hand_pos_loss = hand_pos_loss + frame_w * (hand_weights_sq * hand_pos_err.square()).mean(dim = 1)
                vel_sq = (hand_vel_err * self.hand_vel_scale).square()
                hand_vel_loss = hand_vel_loss + frame_w * (hand_weights_sq * vel_sq).mean(dim = 1)
                finger_loss = finger_loss + frame_w * hand_pos_err[:, VIOLIN_BIAS_DOFS_10].square()

                active_s = (real_str > self.active_str_thresh) | (sim_str > self.active_str_thresh)
                str_w = 1. + self.active_str_weight * active_s.double()
                str_pos_loss = str_pos_loss + (str_w * (sim_str - real_str).square()).mean(dim = 1)

                thresh = tensor([STRING_STOP_THRESH] * N_STRINGS + [BOW_CONTACT_THRESH] * N_STRINGS, dtype = torch.float64)
                sim_on = (sim_str >= thresh).double()
                real_on = (real_str >= thresh).double()
                str_bin_loss = str_bin_loss + (sim_on - real_on).abs().mean(dim = 1)

            norm = num_checks * len(reports)
            weighted = (
                weights.hand_pos * hand_pos_loss + weights.hand_vel * hand_vel_loss
                + weights.str_pos * str_pos_loss + weights.str_bin * str_bin_loss
            )
            total_losses = total_losses + weighted / norm
            finger_losses = finger_losses + finger_loss / norm

        if weights.audio_pitch > 0. and any(exists(a) for a in audio_anchors):
            total_losses = total_losses + weights.audio_pitch * self._audio_pitch_loss(candidates, audio_anchors)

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
        n_global = len(VIOLIN_GLOBAL_KEYS)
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
            top_loss = per_finger.gather(0, elite_idx[:1]).squeeze(0)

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
        """Automatically select the window with highest multi-string contact diversity (piece-agnostic)."""
        num_steps = size(report.actions_sent, '[t] a')
        win_len = min(self.window_steps, max(4, num_steps - 2))
        if num_steps <= win_len + 4:
            return 2, num_steps

        q_bow = report.violin_q[:, N_STRINGS:N_VIOLIN_DOFS] >= BOW_CONTACT_THRESH
        q_stop = report.violin_q[:, :N_STRINGS] >= STRING_STOP_THRESH
        best_score = -1.
        best_start = 2
        stride = max(10, win_len // 8)
        for s in range(2, num_steps - win_len + 1, stride):
            e = s + win_len
            bow_counts = q_bow[s:e].float().mean(dim = 0)
            stop_counts = q_stop[s:e].float().mean(dim = 0)
            # Reward hitting multiple strings with both bow and fingerboard stops
            n_bow_str = (bow_counts > 0.03).float().sum().item()
            n_stop_str = (stop_counts > 0.03).float().sum().item()
            score = n_bow_str + 0.8 * n_stop_str + bow_counts.sum().item() + 0.5 * stop_counts.sum().item()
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

        model = build_violin_model()
        sb = self.search_bounds
        audio_anchors = self._build_audio_pitch_anchors(model, use_reports)
        run = ViolinSysIDRun(
            engine = BatchedEngine(model, nworld = self.n_candidates),
            model = model,
            hand_weights_sq = self._hand_weights_sq(prioritize_gravity_sag),
            lo = tensor([sb[k][0] for k in VIOLIN_GLOBAL_KEYS] + [sb['finger_bias'][0]] * N_FINGERS_TOTAL, dtype = torch.float64),
            hi = tensor([sb[k][1] for k in VIOLIN_GLOBAL_KEYS] + [sb['finger_bias'][1]] * N_FINGERS_TOTAL, dtype = torch.float64),
            min_std = tensor([*self.global_min_std, *([self.finger_min_std] * N_FINGERS_TOTAL)], dtype = torch.float64),
            num_elites = max(self.min_elites, int(round(self.n_candidates * self.elite_frac))),
            gen = make_generator(seed),
            audio_anchors = audio_anchors
        )

        n_global = len(VIOLIN_GLOBAL_KEYS)
        cur_vec = tensor([getattr(prior_params, k) for k in VIOLIN_GLOBAL_KEYS] + list(prior_params.finger_bias), dtype = torch.float64)
        base_std = tensor(
            [*self.global_init_std, *([self.finger_init_std] * N_FINGERS_TOTAL)],
            dtype = torch.float64
        ) * init_scale

        dims = arange(n_global + N_FINGERS_TOTAL)
        mask_hand = (dims >= 6) & (dims < n_global)
        mask_violin = dims < 6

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
            run, cur_vec, base_std, mask_violin, 'violin', max(self.n_generations, len(loss_a1)),
            use_reports, best_latency, full_win
        )
        cur_vec, loss_c = self._cem_stage(
            run, cur_vec, base_std * self.joint_std_scale, mask_hand | mask_violin, 'joint', self.refit_gens,
            use_reports, best_latency, full_win
        )

        if identify_finger_bias:
            cur_vec, loss_fb = self._finger_cem(
                run, cur_vec, self.finger_refine_std * init_scale, self.finger_refine_gens, use_reports, best_latency, full_win
            )
            loss_a2.extend(loss_fb)

        identified = ViolinPhysicsParams(
            **{key: cur_vec[idx].item() for idx, key in enumerate(VIOLIN_GLOBAL_KEYS)},
            action_latency = best_latency,
            finger_bias = tuple(cur_vec[n_global:].tolist()),
            obs_noise_std = prior_params.obs_noise_std
        )
        elapsed = time.perf_counter() - t0

        if verbose:
            a2_tag = f' A2:{loss_a2[0]:.5f}->{loss_a2[-1]:.5f}' if loss_a2 else ''
            print(
                f'  [ViolinSysID] {elapsed:.1f}s | lat={best_latency} | '
                f'A1:{loss_a1[0]:.4f}->{loss_a1[-1]:.4f}{a2_tag} B:{loss_b[0]:.4f}->{loss_b[-1]:.4f} C:{loss_c[-1]:.4f}\n'
                f'      dx={identified.violin_dx * 1000.:+.2f}mm dy={identified.violin_dy * 1000.:+.2f}mm '
                f'dz={identified.violin_dz * 1000.:+.2f}mm yaw={identified.violin_yaw:+.3f} | '
                f's_stiff={identified.string_stiffness_scale:.2f} w_kp={identified.wrist_kp_scale:.2f} '
                f'f_kp={identified.finger_kp_scale:.2f} h_damp={identified.hand_damping_scale:.2f}',
                flush = True
            )

        return identified, dict(elapsed_s = elapsed, loss_a1 = loss_a1, loss_a2 = loss_a2, loss_b = loss_b, loss_c = loss_c)

def build_violin_failure_digest(
    round_idx,
    report,
    signal_evals,
    events,
    note_stop_pos,
    current_params,
    gap,
    tail_steps = 3
):
    """Build typed FailureDigest JSON for pydantic-ai RealToSimAgent (reusing core agent unchanged!)."""
    score = report.score_eval
    num_steps = size(report.violin_q, '[t] k')
    stops = to_tensor(note_stop_pos)

    missed_samples = []
    for idx in score.missed_event_indices:
        if 0 <= idx < len(events):
            ev = events[idx]
            end_win = min(num_steps, ev.start_step + ev.hold_steps + tail_steps)
            bow_win = report.violin_q[ev.start_step : end_win, N_STRINGS + ev.string_idx]
            stop_win = report.violin_q[ev.start_step : end_win, ev.string_idx]
            # Scale mm deflection into [0..0.08] equivalent response units for the modality-agnostic agent
            bow_peak = bow_win.max().item() if bow_win.numel() > 0 else 0.
            stop_peak = stop_win.max().item() if (ev.stop_semitone > 0 and stop_win.numel() > 0) else 0.005
            eff_resp = min(bow_peak, stop_peak) * 12.
            missed_samples.append(MissedEvent(
                event_idx = idx,
                hand = 'LH' if ev.stop_semitone > 0 else 'RH',
                target_name = f'{ev.note_name}({STRING_NAMES[ev.string_idx]})',
                finger_idx = max(0, min(N_FINGERS - 1, ev.finger_hint)),
                start_step = ev.start_step,
                peak_response = round(eff_resp, 4)
            ))

    extra_samples = []
    for extra_step, contact_idx in score.extra_onsets:
        nearest_idx = min(
            range(len(events)),
            key = lambda i: abs(extra_step - (events[i].start_step + 0.5 * events[i].hold_steps))
        )
        target = events[nearest_idx]
        c_idx = max(0, min(N_VIOLIN_NOTES - 1, contact_idx))
        delta_mm = (stops[target.note_idx, :2] - stops[c_idx, :2]) * 1000.
        extra_samples.append(ExtraContact(
            nearest_event_idx = nearest_idx,
            hand = 'LH',
            target_name = target.note_name,
            contact_name = VIOLIN_NOTE_NAMES[c_idx],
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
        sim_vs_real_key_rmse_mrad = round(gap['string_rmse'] * 1000., 3),
        current_params_summary = dict(
            violin_dx_mm = round(p.violin_dx * 1000., 2),
            violin_dy_mm = round(p.violin_dy * 1000., 2),
            violin_dz_mm = round(p.violin_dz * 1000., 2),
            violin_yaw_rad = round(p.violin_yaw, 4),
            string_stiffness_scale = round(p.string_stiffness_scale, 3),
            wrist_kp_scale = round(p.wrist_kp_scale, 3),
            finger_kp_scale = round(p.finger_kp_scale, 3),
            hand_damping_scale = round(p.hand_damping_scale, 3),
            action_latency = p.action_latency
        ),
        missed_samples = missed_samples,
        extra_samples = extra_samples
    )

def apply_violin_proposal_to_edits(
    edits,
    proposal,
    verbose = True,
    hit_clamp = (1., 2.5),
    extra_clamp = (1., 3.2),
    depth_clamp = (0.0036, 0.0062),
    y_clamp = (-0.0020, 0.0020),
    z_clamp = (0., 0.0035),
    weight_clamp = (1., 4.)
):
    # Preserve exact fretless longitudinal X intonation (0.0); only nudge lateral Y string-centering
    return apply_proposal_to_edits(
        edits, proposal, verbose = verbose,
        hit_clamp = hit_clamp, extra_clamp = extra_clamp,
        ang_clamp = depth_clamp, target_ang_scale = 0.08,
        x_clamp = (0., 0.), y_clamp = y_clamp, z_clamp = z_clamp, weight_clamp = weight_clamp
    )

# bimanual violin schedule, BC, Metal GPU PPO trainer & sim evaluation

class ViolinSimEvalResult(NamedTuple):
    qpos: Tensor
    violin_q: Tensor
    phys_state: dict[str, Tensor]
    score_eval: ScoreEval
    renders: dict[str, np.ndarray]

def _pack_violin_state(qpos, qvel):
    return cat((qpos[:, VIOLIN_HAND_DOF_START:], qvel[:, VIOLIN_HAND_DOF_START:], qpos[:, :N_VIOLIN_DOFS]), dim = -1)

def _transform_violin_targets(base_pts, world_params):
    return transform_frame_points(
        base_pts, world_params['violin_dx'], world_params['violin_dy'],
        world_params['violin_dz'], world_params['violin_yaw'], origin = VIOLIN_FRAME_POS
    )

def pack_violin_sim_context(world_params, pos_scale = 100., yaw_scale = 25., lat_scale = 0.5, bias_scale = 15.):
    global_ctx = stack((
        world_params['violin_dx'] * pos_scale,
        world_params['violin_dy'] * pos_scale,
        world_params['violin_dz'] * pos_scale,
        world_params['violin_yaw'] * yaw_scale,
        world_params['string_stiffness_scale'] - 1.,
        world_params['string_damping_scale'] - 1.,
        world_params['wrist_kp_scale'] - 1.,
        world_params['finger_kp_scale'] - 1.,
        world_params['hand_damping_scale'] - 1.,
        world_params['latency'].float() * lat_scale
    ), dim = -1)
    return cat((global_ctx, world_params['finger_bias'] * bias_scale), dim = -1)

class ViolinRewardWeights:
    # Left hand (fingerboard stop + fretless intonation)
    stop_progress = 9.0
    stop_hit = 7.0
    intonation_x = 9.0                      # strong fretless longitudinal intonation gradient (< 1.5 mm = < 12 cents!)
    intonation_y = 3.0
    intonation_z = 2.0
    open_clear = 8.0                        # keep string cleanly open when cur_semi == 0
    lh_idle_clear = 12.
    lh_wrong_str = 14.
    # Right hand (arched-bridge bowing + dense contact-surface reach + Helmholtz velocity)
    bow_progress = 11.5
    bow_hit = 9.5
    bow_vel = 5.5
    bow_angle = 4.5                         # dense tangent-plane alignment across all 4 arched strings
    bow_sounding = 9.0                      # dense contact-surface reach eliminates zero-gradient contact cliff!
    bow_graze = 20.                         # clean single-string selectivity
    bow_release = 8.5                       # crisp bow lift outside grace window
    # Coupled bimanual harmony bonus (BOTH hands in tune + bowing cleanly simultaneously!)
    harmony_bonus = 16.0
    overpress = 0.9
    smooth = 0.05

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

class ViolinSchedule(Module):
    pre_offset = 3
    grace_steps = 2
    time_norm = 14.
    # Observation normalization
    obs_q_scale = 1.2
    obs_dq_scale = 4.5
    obs_str_scale = 120.                    # maps 0..0.012 m string deflection into 0..1.44
    obs_pos_scale = 5.
    obs_center = (0.04, 0.02, 0.15)
    obs_q_clip = (-2., 2.)
    obs_str_clip = (-0.5, 2.)
    # Reward shaping constants
    target_stop_depth = 0.0055
    target_bow_depth = 0.0044
    overpress_stop = 0.0110
    overpress_bow = BOW_OVERPRESS_THRESH    # 6.8 mm Schelleng overpress ceiling — penalize rosin crunch!
    target_bow_speed = 0.22
    fb_clear_z_floor = VIOLIN_FRAME_POS[2] + FB_STRING_Z + 0.018
    x_intone_scale = 0.0042                 # 4.2 mm exponential intonation kernel -> pulls within 1-2 mm (< 15 cents)!
    y_intone_scale = 0.0070
    z_intone_scale = 0.0120
    # Residual action authority on top of retargeted human violin prior (covers >2.5x real pose + sag without exploding exploration!)
    residual_scale_lh = (0.018, 0.016, 0.016, 0.10, 0.15, 0.12, 0.12, 0.12, 0.12, 0.40, 0.48, 0.48, 0.48, 0.48)
    residual_scale_rh = (0.014, 0.025, 0.018, 0.08, 0.065, 0.08, 0.08, 0.08, 0.08, 0.12, 0.18, 0.15, 0.15, 0.18)

    def __init__(
        self,
        events,
        note_stop_pos,
        bow_pos_world,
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
        self.weights = default(weights, ViolinRewardWeights())

        self.note_stop_pos = to_tensor(note_stop_pos)
        self.bow_pos_world = to_tensor(bow_pos_world)
        self.a_retarget_t = to_tensor(a_retarget)

        sched_tensors = self._build_schedule_tensors(events, total_steps, self.grace_steps, self.time_norm)
        act_norm = violin_act_to_norm(self.a_retarget_t)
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
        # Ensure clean hover start for episode rollouts (arched ~18mm above fingerboard)
        self.event_init_a[:, 10:14].clamp_(max = 0.34)

        layout = violin_layout()
        buffers = dict(
            a_retarget = self.a_retarget_t,
            a_ret_now = ret_now,
            a_ret_d1 = ret_d1,
            a_ret_d2 = ret_d2,
            target_stop_pos = self.note_stop_pos[sched_tensors['cur_note']],
            next_stop_pos = self.note_stop_pos[sched_tensors['next_note']],
            target_bow_pos = self.bow_pos_world[sched_tensors['cur_string']],
            next_bow_pos = self.bow_pos_world[sched_tensors['next_string']],
            bow_tangents = layout['bow_tangent'],
            bow_axes = layout['bow_axis'],
            bow_angles_rad = layout['bow_angles_rad'],
            act_low = VIOLIN_ACT_LOW,
            act_high = VIOLIN_ACT_HIGH,
            act_mid = VIOLIN_ACT_MID,
            act_half = VIOLIN_ACT_HALF,
            res_scale = cat((tensor(self.residual_scale_lh), tensor(self.residual_scale_rh))),
            center = tensor(self.obs_center),
            **sched_tensors
        )
        for name, buf in buffers.items():
            self.register_buffer(name, buf)

    @staticmethod
    def _build_schedule_tensors(events, total_steps, grace_steps, time_norm):
        cur_note = zeros(total_steps, dtype = torch.long)
        next_note = zeros(total_steps, dtype = torch.long)
        cur_string = full((total_steps,), 3, dtype = torch.long)
        next_string = full((total_steps,), 3, dtype = torch.long)
        grace_string = full((total_steps,), -1, dtype = torch.long)
        cur_semi = zeros(total_steps, dtype = torch.long)
        cur_finger = zeros(total_steps, dtype = torch.long)
        cur_bow_dir = ones(total_steps)
        event_id = zeros(total_steps, dtype = torch.long)
        is_active = zeros(total_steps)
        is_lh_prep = zeros(total_steps)
        note_phase = zeros(total_steps)
        time_to_next = ones(total_steps)

        if events:
            first_ev = events[0]
            cur_note[:] = first_ev.note_idx
            next_note[:] = events[min(1, len(events) - 1)].note_idx
            cur_string[:] = first_ev.string_idx
            next_string[:] = events[min(1, len(events) - 1)].string_idx
            cur_semi[:] = first_ev.stop_semitone
            cur_finger[:] = first_ev.finger_hint
            cur_bow_dir[:] = float(first_ev.bow_dir)

            for idx, ev in enumerate(events):
                nxt = events[min(idx + 1, len(events) - 1)]
                start, end = ev.start_step, min(total_steps, ev.end_step)
                if start >= end:
                    continue
                next_gap = (nxt.start_step - (start + ev.hold_steps)) if (idx + 1) < len(events) else 20
                same_phrase = ((idx + 1) < len(events)) and (next_gap < 5) and (nxt.string_idx == ev.string_idx)
                press_end = min(total_steps, nxt.start_step) if same_phrase else min(end, start + ev.hold_steps)
                lh_prep_lo = start
                event_id[start:end] = idx
                cur_note[lh_prep_lo:end] = ev.note_idx
                next_note[start:end] = nxt.note_idx
                cur_string[start:end] = ev.string_idx
                next_string[start:end] = nxt.string_idx
                cur_semi[lh_prep_lo:end] = ev.stop_semitone
                cur_finger[lh_prep_lo:end] = ev.finger_hint
                cur_bow_dir[start:end] = float(ev.bow_dir)
                is_active[start:press_end] = 1.
                is_lh_prep[lh_prep_lo:press_end] = 1.
                note_phase[start:press_end] = arange(press_end - start, dtype = torch.float32) / max(1, press_end - start)
                if press_end < end:
                    note_phase[press_end:end] = arange(end - press_end, dtype = torch.float32) / max(1, end - press_end)
                    grace_string[press_end : min(end, press_end + grace_steps)] = ev.string_idx
                rem = nxt.start_step - arange(start, end, dtype = torch.float32)
                time_to_next[start:end] = (rem / time_norm).clamp(0., 1.)

            pre_end = min(total_steps, first_ev.start_step)
            if pre_end > 0:
                time_to_next[:pre_end] = ((first_ev.start_step - arange(pre_end, dtype = torch.float32)) / time_norm).clamp(0., 1.)

            last_ev = events[-1]
            tail = min(total_steps, last_ev.end_step)
            event_id[tail:] = len(events) - 1
            cur_note[tail:] = last_ev.note_idx
            next_note[tail:] = last_ev.note_idx
            cur_string[tail:] = last_ev.string_idx
            next_string[tail:] = last_ev.string_idx
            cur_semi[tail:] = last_ev.stop_semitone
            cur_finger[tail:] = last_ev.finger_hint
            cur_bow_dir[tail:] = float(last_ev.bow_dir)

        return dict(
            cur_note = cur_note, next_note = next_note, cur_string = cur_string, next_string = next_string,
            grace_string = grace_string, cur_semi = cur_semi, cur_finger = cur_finger, cur_bow_dir = cur_bow_dir,
            event_id = event_id, is_active = is_active, is_lh_prep = is_lh_prep,
            note_phase = note_phase, time_to_next = time_to_next
        )

    def decode_action(self, step_idx, action_norm):
        if not self.use_human_prior:
            return (self.act_mid + self.act_half * action_norm).clamp(self.act_low, self.act_high)
        base = self.a_retarget[step_idx.clamp(0, self.total_steps - 1)]
        return (base + self.res_scale * action_norm).clamp(self.act_low, self.act_high)

    def build_obs(self, step_idx, state, prev_act):
        step_c = step_idx.clamp(0, self.total_steps - 1)
        q_hand, dq_hand, vln_q = state.split((N_VIOLIN_STATE_HAND, N_VIOLIN_STATE_HAND, N_VIOLIN_DOFS), dim = -1)

        cur_s = self.cur_string[step_c]
        cur_stop_q = batched_index_select(vln_q[:, :N_STRINGS], cur_s, dim = 1)
        cur_bow_q = batched_index_select(vln_q[:, N_STRINGS:], cur_s, dim = 1)
        is_stopped = (self.cur_semi[step_c] > 0).float()

        # LH 10-D task feature: target_stop(3) + next_stop(3) + [is_lh_prep, is_stopped, note_phase, cur_stop_q]
        lh_feat = cat((
            (self.target_stop_pos[step_c] - self.center) * self.obs_pos_scale,
            (self.next_stop_pos[step_c] - self.center) * self.obs_pos_scale,
            stack((self.is_lh_prep[step_c], is_stopped, self.note_phase[step_c], cur_stop_q * self.obs_str_scale), dim = -1)
        ), dim = -1)
        # RH 10-D task feature: target_bow(3) + next_bow(3) + [is_active, cur_bow_dir, time_to_next, cur_bow_q]
        rh_feat = cat((
            (self.target_bow_pos[step_c] - self.center) * self.obs_pos_scale,
            (self.next_bow_pos[step_c] - self.center) * self.obs_pos_scale,
            stack((self.is_active[step_c], self.cur_bow_dir[step_c], self.time_to_next[step_c], cur_bow_q * self.obs_str_scale), dim = -1)
        ), dim = -1)

        return cat((
            (q_hand * self.obs_q_scale).clamp(*self.obs_q_clip),
            (dq_hand / self.obs_dq_scale).clamp(*self.obs_q_clip),
            ((prev_act - self.act_mid) / self.act_half).clamp(-1., 1.),
            (vln_q * self.obs_str_scale).clamp(*self.obs_str_clip),
            lh_feat,
            rh_feat,
            self.a_ret_now[step_c],
            self.a_ret_d1[step_c],
            self.a_ret_d2[step_c]
        ), dim = -1)

    def compute_reward(
        self,
        step_idx,
        next_state,
        world_stops,
        world_bows,
        kin,
        action_cmd,
        prev_act,
        action_norm,
        edit_tensors,
        prior_weight = 0.
    ):
        w = self.weights
        step_c = step_idx.clamp(0, self.total_steps - 1)
        q_hand, dq_hand, vln_q = next_state.split((N_VIOLIN_STATE_HAND, N_VIOLIN_STATE_HAND, N_VIOLIN_DOFS), dim = -1)
        q_stop = vln_q[:, :N_STRINGS]
        q_bow = vln_q[:, N_STRINGS:]

        tips, bow_pts = kin(q_hand)
        lh_tips = tips[:, 0]                                    # (B, 5, 3)
        bow_frog, bow_tip = bow_pts[:, 0], bow_pts[:, 1]
        bow_dir = bow_tip - bow_frog
        bow_dir = bow_dir / bow_dir.norm(dim = -1, keepdim = True).clamp(min = 1e-6)

        ev_ids = self.event_id[step_c]
        active = self.is_active[step_c]
        lh_prep = self.is_lh_prep[step_c]
        cur_n = self.cur_note[step_c]
        cur_s = self.cur_string[step_c]
        cur_f = self.cur_finger[step_c]
        is_stopped = (self.cur_semi[step_c] > 0).float()
        bow_sign = self.cur_bow_dir[step_c]

        hit_boost = edit_tensors['hit_boost'][ev_ids]
        extra_boost = edit_tensors['extra_boost'][ev_ids]
        tgt_bow_depth = edit_tensors['target_ang'][ev_ids].clamp(0.0034, 0.0062)

        # --- 1. Left Hand (Fingerboard Stop & Fretless Intonation) ---
        tgt_stop_xyz = batched_index_select(world_stops, cur_n, dim = 1).clone()
        tgt_stop_xyz[:, :2] = tgt_stop_xyz[:, :2] + edit_tensors['xy_nudge'][ev_ids]
        stop_q_s = batched_index_select(q_stop, cur_s, dim = 1)
        s_onehot = F.one_hot(cur_s, N_STRINGS).float()

        stop_prog = (stop_q_s / self.target_stop_depth).clamp(0., 1.)
        stop_hit = (stop_q_s >= STRING_STOP_THRESH).float()
        stop_over = (stop_q_s - self.overpress_stop).clamp(min = 0.) * 200.

        if self.use_human_prior:
            tip_f = batched_index_select(lh_tips, cur_f.clamp(1, 4), dim = 1)
            dx = (tip_f[:, 0] - tgt_stop_xyz[:, 0]).abs()
            dy = (tip_f[:, 1] - tgt_stop_xyz[:, 1]).abs()
            dz_goal = tgt_stop_xyz[:, 2] - (0.0015 + edit_tensors['z_nudge'][ev_ids]) * (lh_prep * is_stopped) + 0.022 * (1. - lh_prep * is_stopped)
            dz = (tip_f[:, 2] - dz_goal).abs()

            intone_rew = (
                w.intonation_x * torch.exp(-dx / self.x_intone_scale)
                + w.intonation_y * torch.exp(-dy / self.y_intone_scale)
                + w.intonation_z * torch.exp(-dz / self.z_intone_scale)
            )
            # Keep idle left fingers clear above fingerboard so they never touch in front of active stop
            idle_mask = 1. - F.one_hot(cur_f, N_FINGERS).float() * rearrange(is_stopped * lh_prep, 'b -> b 1')
            low_idle = (self.fb_clear_z_floor - lh_tips[:, 1:5, 2]).clamp(min = 0.) * idle_mask[:, 1:5]
            clear_pen = w.lh_idle_clear * reduce(low_idle, 'b f -> b', 'sum')
            in_tune = ((dx < 0.0030) & (dy < 0.0080) & (stop_q_s >= STRING_STOP_THRESH)).float()
        else:
            dists = safe_norm(einx.subtract('b f c, b c -> b f c', lh_tips[:, 1:5], tgt_stop_xyz))
            intone_rew = 3.0 * torch.exp(-dists.min(dim = 1).values / 0.032)
            clear_pen = 0.
            in_tune = (stop_q_s >= STRING_STOP_THRESH).float()

        # Stopped notes need firm stop + precision; open strings need target string strictly un-stopped!
        open_ok = (stop_q_s < 0.0016).float()
        lh_rew = (
            lh_prep * is_stopped * hit_boost * (w.stop_progress * stop_prog + w.stop_hit * stop_hit - w.overpress * stop_over)
            + lh_prep * (1. - is_stopped) * w.open_clear * (open_ok - 90. * (stop_q_s - 0.0014).clamp(min = 0.))
            + intone_rew * (0.35 + 0.65 * is_stopped)
            - clear_pen
        )
        # Never stop wrong strings
        wrong_stop = (q_stop * (1. - s_onehot) - 0.0014).clamp(min = 0.).sum(dim = 1)
        lh_wrong_pen = w.lh_wrong_str * 90. * wrong_stop

        # --- 2. Right Hand (Arched-Bridge Single-String Bowing & Velocity) ---
        grace_s = self.grace_string[step_c]
        has_grace = (grace_s >= 0).float()
        allowed_bow = (
            einx.multiply('b s, b -> b s', s_onehot, active)
            + einx.multiply('b s, b -> b s', F.one_hot(grace_s.clamp(min = 0), N_STRINGS).float(), has_grace)
        ).clamp(0., 1.)
        active_or_grace = torch.maximum(active, has_grace)

        bow_q_s = batched_index_select(q_bow, cur_s, dim = 1)
        bow_prog = (bow_q_s / tgt_bow_depth).clamp(0., 1.)
        bow_hit = ((bow_q_s >= BOW_CONTACT_THRESH) & (bow_q_s <= BOW_OVERPRESS_THRESH)).float()
        bow_over = (bow_q_s - self.overpress_bow).clamp(min = 0.) * 240.

        # Signed bow velocity along bow tangent directly from rh_ty & rh_tz joint velocities!
        # Match smooth S-curve turnaround: require Helmholtz speed in the stroke body, allow clean zero-crossing at endpoints
        tgt_tang = self.bow_tangents[cur_s]                     # (B, 3)
        bow_vel = dq_hand[:, N_DOFS_1H + 1] * tgt_tang[:, 1] + dq_hand[:, N_DOFS_1H + 2] * tgt_tang[:, 2]
        stroke_sin = torch.sin(math.pi * self.note_phase[step_c].clamp(0.05, 0.95))
        dir_vel = (bow_sign * bow_vel).clamp(min = -0.25, max = self.target_bow_speed * 1.35)
        vel_rew = stroke_sin * (dir_vel / self.target_bow_speed).clamp(min = -0.5, max = 1.0)
        bow_moving = ((bow_sign * bow_vel >= BOW_SPEED_THRESH) | (stroke_sin < 0.35)).float()

        # Dense bow-plane alignment & exact normal contact-surface reach (eliminates zero-gradient contact cliff!)
        ang_cos = (bow_dir * tgt_tang).sum(dim = -1).clamp(0., 1.)
        ang_rew = torch.exp(-(1. - ang_cos) / 0.015)
        tgt_bow_xyz = batched_index_select(world_bows, cur_s, dim = 1)
        tgt_norm = self.bow_axes[cur_s]                         # inward arch normal (0, sin phi, -cos phi)
        radial_goal = (BOW_COL_RAD + BOW_HAIR_RAD) - tgt_bow_depth * active + 0.015 * (1. - active)
        contact_goal_xyz = tgt_bow_xyz - tgt_norm * rearrange(radial_goal, 'b -> b 1')
        # Closest point on finite bow hair segment to contact_goal_xyz
        proj = ((contact_goal_xyz - bow_frog) * bow_dir).sum(dim = -1).clamp(0., BOW_HAIR_X1 - BOW_HAIR_X0)
        hair_closest = bow_frog + rearrange(proj, 'b -> b 1') * bow_dir
        bow_dist_x = (hair_closest[:, 0] - contact_goal_xyz[:, 0]).abs()
        bow_dist_n = ((hair_closest - contact_goal_xyz) * tgt_norm).sum(dim = -1).abs()
        sound_rew = 0.35 * torch.exp(-bow_dist_x / 0.014) + 0.65 * torch.exp(-bow_dist_n / 0.008)
        # Penalize losing 5-finger bow grip (extreme passive rh_bow_pitch droop)
        bow_flop_pen = 6.0 * (q_hand[:, N_VIOLIN_HAND_CTRL].abs() - 0.12).clamp(min = 0.)

        rh_rew = (
            active * hit_boost * (w.bow_progress * bow_prog + w.bow_hit * bow_hit + w.bow_vel * vel_rew - w.overpress * bow_over)
            + w.bow_angle * ang_rew
            + w.bow_sounding * sound_rew
            - bow_flop_pen
        )

        # Proportional double-stop / adjacent-string bow graze penalty (matches Piano scale: ~3-10 for real graze!)
        non_target_bow = q_bow * (1. - allowed_bow)
        bow_graze_pen = extra_boost * w.bow_graze * (
            120. * (non_target_bow - 0.0012).clamp(min = 0.).sum(dim = 1)
            + 0.45 * (non_target_bow >= BOW_CONTACT_THRESH).float().sum(dim = 1)
        )
        # Release bow cleanly ONLY outside active + grace window so lifts aren't punished
        bow_rel_pen = (1. - active_or_grace) * w.bow_release * (
            100. * (q_bow - 0.0014).clamp(min = 0.).sum(dim = 1)
            + 0.35 * (q_bow >= BOW_CONTACT_THRESH).float().sum(dim = 1)
        )

        # --- 3. Coupled Bimanual Harmony Bonus (in-tune LH + speaking single-string RH!) ---
        pitch_ready = where(is_stopped > 0.5, in_tune, open_ok)
        clean_single = (non_target_bow < BOW_CONTACT_THRESH).all(dim = 1).float()
        speaking_clean = active * pitch_ready * bow_hit * bow_moving * clean_single
        # Penalize bowing a stopped note before left finger has stopped it cleanly (eliminates open-string chirps!)
        chirp_pen = active * is_stopped * bow_hit * (1. - pitch_ready) * extra_boost * 5.0
        harmony = hit_boost * w.harmony_bonus * speaking_clean

        use_prior_pen = self.use_human_prior and prior_weight > 0.
        reward_prior = (-prior_weight * action_norm.square().mean(dim = 1)) if use_prior_pen else 0.
        reward_smooth = -w.smooth * ((action_cmd - prev_act) / self.act_half).square().mean(dim = 1)

        reward = lh_rew + rh_rew + harmony + reward_prior + reward_smooth - lh_wrong_pen - bow_graze_pen - bow_rel_pen - chirp_pen
        hit_cnt = speaking_clean.sum().item()
        act_cnt = active.sum().item()
        extra_cnt = (
            ((non_target_bow >= BOW_CONTACT_THRESH).any(dim = 1))
            | ((active > 0.5) & (bow_hit > 0.5) & (is_stopped > 0.5) & (pitch_ready < 0.5))
        ).float().sum().item()
        return reward, hit_cnt, act_cnt, extra_cnt

    def build_critic_obs(self, step_idx, state, prev_act, world_params, world_stops, world_bows, kin, obs = None, sim_ctx = None):
        """Build asymmetric privileged critic observation: base obs + sim_ctx + true stop/bow tracking errors."""
        base_obs = obs if exists(obs) else self.build_obs(step_idx, state, prev_act)
        step_c = step_idx.clamp(0, self.total_steps - 1)
        ctx = sim_ctx if exists(sim_ctx) else pack_violin_sim_context(world_params)

        q_hand, dq_hand, _ = state.split((N_VIOLIN_STATE_HAND, N_VIOLIN_STATE_HAND, N_VIOLIN_DOFS), dim = -1)
        tips, bow_pts = kin(q_hand)
        cur_n = self.cur_note[step_c]
        cur_s = self.cur_string[step_c]
        cur_f = self.cur_finger[step_c]

        true_stop = batched_index_select(world_stops, cur_n, dim = 1)
        tip_f = batched_index_select(tips[:, 0], cur_f.clamp(1, 4), dim = 1)
        stop_err = ((tip_f - true_stop) * 50.).clamp(-4., 4.)

        bow_frog, bow_tip = bow_pts[:, 0], bow_pts[:, 1]
        bow_dir = bow_tip - bow_frog
        bow_dir = bow_dir / bow_dir.norm(dim = -1, keepdim = True).clamp(min = 1e-6)
        true_bow = batched_index_select(world_bows, cur_s, dim = 1)
        proj = ((true_bow - bow_frog) * bow_dir).sum(dim = -1).clamp(0., BOW_HAIR_X1 - BOW_HAIR_X0)
        hair_closest = bow_frog + rearrange(proj, 'b -> b 1') * bow_dir
        bow_err = ((hair_closest - true_bow) * 50.).clamp(-4., 4.)

        tgt_tang = self.bow_tangents[cur_s]
        ang_cos = (bow_dir * tgt_tang).sum(dim = -1).clamp(0., 1.)
        bow_vel = (dq_hand[:, N_DOFS_1H + 1] * tgt_tang[:, 1] + dq_hand[:, N_DOFS_1H + 2] * tgt_tang[:, 2]) * 4.
        bow_pitch = q_hand[:, N_VIOLIN_HAND_CTRL] * 4.
        frame_delta = ((true_stop - self.target_stop_pos[step_c]) * 100.).clamp(-4., 4.)

        priv = cat((
            ctx, stop_err, bow_err,
            stack((ang_cos, bow_vel.clamp(-4., 4.), bow_pitch.clamp(-4., 4.)), dim = -1),
            frame_delta
        ), dim = -1)
        return cat((base_obs, priv), dim = -1)

    def build_env_tokens(self, step_idx, state):
        """Deployable local egocentric violin string tokens (B, 6, 8): stop[-1,0,+1], bow[-1,0,+1]."""
        step_c = step_idx.clamp(0, self.total_steps - 1)
        vln_q = state[:, 2 * N_VIOLIN_STATE_HAND:]
        q_stop = vln_q[:, :N_STRINGS]
        q_bow = vln_q[:, N_STRINGS:]
        b = step_c.shape[0]
        dev = state.device
        offs = tensor(VIOLIN_STR_OFFSETS, dtype = torch.long, device = dev)

        cs = self.cur_string[step_c]
        ns = self.next_string[step_c]
        act = self.is_active[step_c]
        lh_prep = self.is_lh_prep[step_c]
        is_stop = (self.cur_semi[step_c] > 0).float()
        bdir = self.cur_bow_dir[step_c]
        idx = cs[:, None] + offs[None, :]
        valid = (idx >= 0) & (idx < N_STRINGS)
        idx_c = idx.clamp(0, N_STRINGS - 1)
        is_zero = (offs == 0).float()[None, :].expand(b, -1)
        is_nxt = (idx == ns[:, None]).float() * valid.float()

        stop_tok = stack((
            zeros((b, 3), device = dev),
            offs.float()[None, :].expand(b, -1),
            valid.float(),
            (q_stop.gather(1, idx_c) * self.obs_str_scale * valid.float()).clamp(*self.obs_str_clip),
            is_zero * lh_prep[:, None] * is_stop[:, None],
            is_stop[:, None].expand(b, 3),
            bdir[:, None].expand(b, 3),
            is_nxt
        ), dim = -1)

        bow_tok = stack((
            ones((b, 3), device = dev),
            offs.float()[None, :].expand(b, -1),
            valid.float(),
            (q_bow.gather(1, idx_c) * self.obs_str_scale * valid.float()).clamp(*self.obs_str_clip),
            is_zero * act[:, None],
            is_stop[:, None].expand(b, 3),
            bdir[:, None].expand(b, 3),
            is_nxt
        ), dim = -1)

        return cat((stop_tok, bow_tok), dim = 1)

    def extract_bipartite_contacts(self, step_idx, state, world_params, kin):
        """Privileged physical contacts: emb (W, 6) [lh_f1..4, bow_clean, bow_over], env (W, 6), pairs (W, 6, 6)."""
        step_c = step_idx.clamp(0, self.total_steps - 1)
        q_hand = state[:, :N_VIOLIN_STATE_HAND]
        vln_q = state[:, 2 * N_VIOLIN_STATE_HAND:]
        q_stop = vln_q[:, :N_STRINGS]
        q_bow = vln_q[:, N_STRINGS:]
        w = step_c.shape[0]

        tips, _ = kin(q_hand)
        frame_shift = stack((world_params['violin_dx'], world_params['violin_dy'], world_params['violin_dz']), dim = -1)
        rel = tips[:, 0, 1:5] - tensor(VIOLIN_FRAME_POS) - frame_shift[:, None, :]
        cy, sy = (-world_params['violin_yaw']).cos()[:, None], (-world_params['violin_yaw']).sin()[:, None]
        fx = cy * rel[..., 0] - sy * rel[..., 1]
        fy = sy * rel[..., 0] + cy * rel[..., 1]
        fz = rel[..., 2]

        str_y = tensor(FB_STRING_Y, dtype = torch.float32)
        sz = FB_STRING_Z - q_stop[:, None, :]
        rdist = torch.hypot(fy[:, :, None] - str_y[None, None, :], fz[:, :, None] - sz)
        f_str = (
            (rdist <= STOP_COL_RAD + 0.008)
            & (fx[:, :, None] >= FB_START_X - 0.006)
            & (fx[:, :, None] <= NUT_X + 0.008)
            & (q_stop[:, None, :] >= STRING_STOP_THRESH)
        )

        bow_clean_s = (q_bow >= BOW_CONTACT_THRESH) & (q_bow <= BOW_OVERPRESS_THRESH)
        bow_over_s = q_bow >= BOW_OVERPRESS_THRESH

        emb_c = cat((
            f_str.any(dim = -1),
            bow_clean_s.any(dim = -1, keepdim = True),
            bow_over_s.any(dim = -1, keepdim = True)
        ), dim = -1).float()

        cs = self.cur_string[step_c]
        offs = tensor(VIOLIN_STR_OFFSETS, dtype = torch.long)
        idx = cs[:, None] + offs[None, :]
        valid = (idx >= 0) & (idx < N_STRINGS)
        idx_c = idx.clamp(0, N_STRINGS - 1)

        stop_rel = valid & (q_stop.gather(1, idx_c) >= STRING_STOP_THRESH)
        bow_rel = valid & (q_bow.gather(1, idx_c) >= BOW_CONTACT_THRESH)
        env_c = cat((stop_rel, bow_rel), dim = -1).float()

        pair_c = zeros((w, 6, 6))
        idx_f = repeat(idx_c, 'b s -> b f s', f = 4)
        pair_c[:, :4, :3] = (f_str.gather(2, idx_f) & valid[:, None, :]).float()
        pair_c[:, 4, 3:6] = (bow_clean_s.gather(1, idx_c) & valid).float()
        pair_c[:, 5, 3:6] = (bow_over_s.gather(1, idx_c) & valid).float()
        return emb_c, env_c, pair_c

def train_violin_bc(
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
    model = build_violin_model()
    extract_fn = None
    if policy.use_contact_plan:
        kin = ViolinKinematics(model)
        nom_wp = sample_violin_world_params(ViolinPhysicsParams(), ViolinDomainRandRange.zero(), num_worlds, gen = make_generator(seed))
        extract_fn = lambda s_idx, st: sched.extract_bipartite_contacts(s_idx, st, nom_wp, kin)
    return train_bimanual_bc(
        policy, sched, model,
        hand_dof_start = VIOLIN_HAND_DOF_START, n_env_dofs = N_VIOLIN_DOFS,
        act_low = VIOLIN_ACT_LOW, act_high = VIOLIN_ACT_HIGH,
        synergy_fn = violin_synergy_2h_to_ctrl_41, act_to_norm_fn = violin_act_to_norm,
        vision_fovy = VIOLIN_VISION_FOVY,
        extract_bipartite_fn = extract_fn,
        epochs = epochs, planner_epochs = planner_epochs, lr = lr,
        num_worlds = num_worlds, batch_size = batch_size,
        init_q_noise = init_q_noise, act_noise = act_noise, seed = seed
    )

def evaluate_violin_in_sim(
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
    model = build_violin_model(params = params)
    kin = ViolinKinematics(model)
    trace = rollout_violin(model, params, policy.make_deploy_fn(sched), sched.event_init_a[0], sched.total_steps)
    renders = {
        cam: render_shadow_frames(
            model, trace.qpos, camera = cam,
            width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
        )
        for cam in render_cameras
    }
    score, phys_state = evaluate_violin_performance(
        trace.qpos, default(gt_events, sched.events), kin = kin, violin_params = params
    )
    return ViolinSimEvalResult(trace.qpos, trace.violin_q, phys_state, score, renders)

class ViolinPPOTrainer:
    """Parallel Metal GPU PPO trainer (x-ppo + mujoco_warp MLX) for Bimanual Shadow Hands Violin."""
    nworld = 256
    horizon = 56
    lr = 4.5e-4
    min_lr_frac = 0.30
    adam_eps = 1e-5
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
    log_prefix = 'ViolinRL'
    # bipartite embodiment x environment contact anticipation (He et al., 2026 + survival-rl)
    use_contact_aux = False
    contact_aux_weight = 0.20
    contact_num_bins = 4
    contact_bin_width = 5
    contact_onset_only = True
    contact_env_competitive = True
    contact_aux_lr = 1e-3
    contact_warmup_iters = 2

    def __init__(
        self,
        policy,
        sched,
        sim_center,
        dr,
        edits = None,
        init_log_std = None,
        contact_head = None,
        seed = 0,
        **overrides
    ):
        apply_overrides(self, overrides)
        torch.manual_seed(seed)
        self.policy = policy
        self.sched = sched
        self.sim_center = sim_center
        self.dr = dr
        self.gen = make_generator(seed)
        self.scratch_pose_2h = cat((VIOLIN_NEUTRAL_LH, VIOLIN_NEUTRAL_RH))

        if exists(contact_head):
            self.contact_head = contact_head
        elif self.use_contact_aux:
            with torch.random.fork_rng(devices = []):
                torch.manual_seed(int(seed) + 7919)
                self.contact_head = BipartiteContactHead(
                    ctx_dim = policy.dim_hidden,
                    spec = VIOLIN_CONTACT_SPEC,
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

        self.model = build_violin_model()
        self.kin = ViolinKinematics(self.model)
        self.engine = BatchedEngine(self.model, nworld = self.nworld)
        self.asymmetric_critic = policy.critic_obs_dim == VIOLIN_CRITIC_OBS_DIM
        assert policy.critic_obs_dim in (policy.obs_dim, VIOLIN_CRITIC_OBS_DIM), (
            f'unsupported critic_obs_dim={policy.critic_obs_dim} (expected {policy.obs_dim} or {VIOLIN_CRITIC_OBS_DIM})'
        )
        self.vis_rig = None
        if policy.use_vision:
            vc = policy.vision_config
            self.vis_rig = ShadowVisionRig(
                self.model, self.engine,
                cameras = vc['cameras'], image_size = vc['image_size'],
                fovy = default(vc['fovy'], VIOLIN_VISION_FOVY)
            )

        edit_cfg = default(edits, SimEditConfig(sched.n_events, default_target_ang = sched.target_bow_depth))
        self.edit_tensors = edit_cfg.as_tensors('cpu')
        self.actor_opt = torch.optim.Adam(list(policy.rl_actor_parameters()), lr = self.lr, eps = self.adam_eps)
        self.critic_opt = torch.optim.Adam(list(policy.rl_critic_parameters()), lr = self.lr, eps = self.adam_eps)
        self.contact_head_opt = (
            torch.optim.AdamW(self.contact_head.parameters(), lr = self.contact_aux_lr, weight_decay = 1e-4)
            if exists(self.contact_head) else None
        )
        self.planner_opt = (
            torch.optim.AdamW(list(policy.planner_parameters()), lr = self.contact_aux_lr, weight_decay = 1e-4)
            if policy.use_contact_plan else None
        )
        self._contact_steps = 0
        weights = edit_cfg.event_sample_weight.double().clamp(min = self.min_event_weight)
        self.event_probs = weights / weights.sum()

    def collect_rollout(self, world_params):
        w = self.nworld
        horizon = self.horizon
        total_steps = self.sched.total_steps
        dev = self.policy.device
        world_stops = _transform_violin_targets(self.sched.note_stop_pos, world_params)
        world_bows = _transform_violin_targets(self.sched.bow_pos_world, world_params)
        finger_bias = world_params['finger_bias']
        latency = world_params['latency']
        sim_ctx = pack_violin_sim_context(world_params) if self.asymmetric_critic else None

        chosen = torch.multinomial(self.event_probs, w, replacement = True, generator = self.gen)
        step_cur = self.sched.event_start_steps[chosen].clamp(max = max(0, total_steps - horizon - 1))

        if self.sched.use_human_prior:
            base_init = self.sched.event_init_a[chosen]
            init_noise = self.prior_init_noise
        else:
            base_init = repeat(self.scratch_pose_2h, 'a -> w a', w = w)
            init_noise = self.scratch_init_noise

        a0 = (base_init + torch.randn((w, N_ACT), generator = self.gen) * init_noise).clamp(VIOLIN_ACT_LOW, VIOLIN_ACT_HIGH)
        q0 = zeros((w, self.model.nq))
        q0[:, VIOLIN_HAND_DOF_START : VIOLIN_HAND_DOF_START + N_VIOLIN_HAND_CTRL] = violin_synergy_2h_to_ctrl_41(a0)
        self.engine.set_state(to_numpy(q0), to_numpy(zeros((w, self.model.nv))))

        delay_buf = ActionDelayBuffer(a0, latency)
        prev_act = a0.clone()
        steps_buf = []
        critic_obs_buf, vis_buf, env_buf, plan_buf = [], [], [], []
        emb_c_buf, env_c_buf, pair_c_buf = [], [], []
        hit_steps = active_steps = extra_steps = 0.
        record_bipartite = exists(self.contact_head) or self.policy.use_contact_plan
        record_vis = exists(self.vis_rig)
        init_emb = init_env = None

        with temp_eval(self.policy), torch.no_grad():
            state = _pack_violin_state(*(to_tensor(arr) for arr in self.engine.get_state()))
            if record_bipartite:
                init_emb, init_env, _ = self.sched.extract_bipartite_contacts(step_cur, state, world_params, self.kin)

            for step_i in range(horizon):
                obs_state = state
                if self.dr.obs_noise_std > 0.:
                    obs_state = state.clone()
                    noise_shape = (w, N_VIOLIN_STATE_HAND)
                    q_std = self.dr.obs_noise_std
                    obs_state[:, :N_VIOLIN_STATE_HAND] += torch.randn(noise_shape, generator = self.gen) * q_std
                    dq_noise = torch.randn(noise_shape, generator = self.gen) * (q_std * self.vel_noise_mult)
                    obs_state[:, N_VIOLIN_STATE_HAND : 2 * N_VIOLIN_STATE_HAND] += dq_noise

                obs = self.sched.build_obs(step_cur, obs_state, prev_act)
                c_obs = (
                    self.sched.build_critic_obs(
                        step_cur, state, prev_act, world_params, world_stops, world_bows, self.kin,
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
                ctrl = violin_synergy_2h_to_ctrl_41(delayed_act, finger_bias_10 = finger_bias)
                self.engine.step(ctrl = mx.array(to_numpy(ctrl)), substeps = SUBSTEPS)
                next_state = _pack_violin_state(*(to_tensor(arr) for arr in self.engine.get_state()))

                if record_bipartite:
                    ec, vc, pc = self.sched.extract_bipartite_contacts(step_cur, next_state, world_params, self.kin)
                    emb_c_buf.append(ec); env_c_buf.append(vc); pair_c_buf.append(pc)
                    env_buf.append(env_tok)
                if self.policy.use_contact_plan:
                    plan_buf.append(pv.cpu())
                if self.asymmetric_critic:
                    critic_obs_buf.append(c_obs)
                if record_vis:
                    vis_buf.append(vis_obs)

                rew, hits, actives, extras = self.sched.compute_reward(
                    step_cur, next_state, world_stops, world_bows, self.kin, act_cmd, prev_act,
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
                self.sched.build_critic_obs(
                    step_cur, state, prev_act, world_params, world_stops, world_bows, self.kin,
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
        return batch, hit_steps / max(1., active_steps), extra_steps / (w * horizon)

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
        steps_per_iter = self.nworld * self.horizon
        history = []
        t_start = time.perf_counter()

        best_key = None
        best_state = None
        if self.select_best_in_sim:
            init_eval = evaluate_violin_in_sim(self.policy, self.sched, self.sim_center)
            best_key = (init_eval.score_eval.wrong_notes, float('inf'))
            best_state = copy.deepcopy(self.policy.state_dict())

        for it in range(iters):
            lr_now = cosine_anneal(self.lr, self.min_lr_frac * self.lr, it / max(1, iters - 1))
            for opt in (self.actor_opt, self.critic_opt):
                for group in opt.param_groups:
                    group['lr'] = lr_now

            world_params = sample_violin_world_params(self.sim_center, self.dr, self.nworld, gen = self.gen)
            apply_violin_world_params_to_engine(self.engine, self.model, world_params)

            batch, hit_rate, extra_rate = self.collect_rollout(world_params)
            c_stats = self.ppo_update(batch)

            elapsed = time.perf_counter() - t_start
            mean_rew = batch.rew.mean().item()
            row = dict(
                iter = it + 1,
                elapsed_s = elapsed,
                steps = (it + 1) * steps_per_iter,
                mean_rew = mean_rew,
                hit_rate = hit_rate,
                extra_rate = extra_rate,
                std = self.policy.log_std.exp().mean().item()
            )
            if exists(c_stats):
                row |= dict(
                    contact_loss = round(c_stats.loss, 5),
                    contact_emb_acc = round(c_stats.emb_acc, 4),
                    contact_env_acc = round(c_stats.env_acc, 4),
                    contact_where_acc = round(c_stats.where_acc, 4)
                )
            history.append(row)

            if self.verbose and (divisible_by(it + 1, self.log_every) or it == 0 or it == iters - 1):
                c_tag = (
                    f' | c_l={c_stats.loss:.3f} emb={c_stats.emb_acc * 100:.0f}% whr={c_stats.where_acc * 100:.0f}%'
                    if exists(c_stats) else ''
                )
                print(
                    f"  [{self.log_prefix}] iter {it + 1:3d}/{iters} ({elapsed:5.1f}s) | "
                    f"rew={mean_rew:+6.2f} | clean={hit_rate * 100:5.1f}% | "
                    f"err={extra_rate * 100:4.2f}% | std={row['std']:.3f}{c_tag}",
                    flush = True
                )

            if self.select_best_in_sim and (divisible_by(it + 1, self.eval_every) or it == iters - 1):
                sim_eval = evaluate_violin_in_sim(self.policy, self.sched, self.sim_center)
                cand_key = (sim_eval.score_eval.wrong_notes, -mean_rew)
                if not exists(best_key) or cand_key < best_key:
                    best_key = cand_key
                    best_state = copy.deepcopy(self.policy.state_dict())
            elif self.select_best_by_rew and it >= min(10, iters // 3):
                cand_key = (-mean_rew,)
                if not exists(best_key) or cand_key < best_key:
                    best_key = cand_key
                    best_state = copy.deepcopy(self.policy.state_dict())

        if (self.select_best_in_sim or self.select_best_by_rew) and exists(best_state):
            self.policy.load_state_dict(best_state)

        return dict(history = history, total_sim_steps = iters * steps_per_iter, elapsed_s = time.perf_counter() - t_start)

def train_violin_ppo(policy, sched, sim_center, dr, iters = 65, **kwargs):
    return ViolinPPOTrainer(policy, sched, sim_center, dr, **kwargs).train(iters = iters)
