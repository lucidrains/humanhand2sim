from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, NamedTuple
from dataclasses import asdict, dataclass, field, replace

# pytorch

import torch
from torch import Tensor, arange, cat, full, linspace, ones, stack, tensor, where, zeros
from torch.nn import Module

# einops & tensor utilities

from einops import rearrange, repeat
from torch_einops_utils import (
    pad_left_at_dim,
    pad_or_truncate_at_dim,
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
    N_ACT,
    N_ACT_1H,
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
    find_local_peaks_1d,
    gaussian_smooth_1d,
    load_video_frames,
    make_generator,
    match_onsets,
    render_shadow_frames,
    rollout_bimanual,
    run_quiet,
    safe_norm,
    soft_step,
    synergy_2h_to_ctrl_40,
    to_engine_ctrl,
    to_numpy,
    to_tensor,
    train_bimanual_bc,
    transform_frame_points,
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

# domain constants: 12-key Bb Boehm clarinet (concert D3..Bb5, 33 semitones)

N_CLARINET_KEYS = 12
CLARINET_HAND_DOF_START = N_CLARINET_KEYS
CLARINET_KEY_NAMES = (
    'REG', 'TH', 'A_KEY', 'L1', 'L2', 'L3', 'L4_CS',
    'R1', 'R2', 'R3', 'R4_EB', 'R4_LOW'
)
CLARINET_KEY_TO_IDX = {name: idx for idx, name in enumerate(CLARINET_KEY_NAMES)}

# Main acoustic column in strict bore order from upper joint to bell (indices in 0..11)
MAIN_COLUMN_KEYS = (1, 3, 4, 5, 7, 8, 9, 11)   # TH, L1, L2, L3, R1, R2, R3, R4_LOW
LH_KEY_IDXS = (0, 1, 2, 3, 4, 5, 6)
RH_KEY_IDXS = (7, 8, 9, 10, 11)

# Each key's canonical finger effector (hand_idx, finger_idx) in bimanual Shadow Hands
KEY_EFFECTOR_MAP = (
    (0, 0),  # 0 REG    <- LH thumb
    (0, 0),  # 1 TH     <- LH thumb
    (0, 1),  # 2 A_KEY  <- LH index
    (0, 1),  # 3 L1     <- LH index
    (0, 2),  # 4 L2     <- LH middle
    (0, 3),  # 5 L3     <- LH ring
    (0, 4),  # 6 L4_CS  <- LH pinky
    (1, 1),  # 7 R1     <- RH index
    (1, 2),  # 8 R2     <- RH middle
    (1, 3),  # 9 R3     <- RH ring
    (1, 4),  # 10 R4_EB <- RH pinky
    (1, 4),  # 11 R4_LOW<- RH pinky
)

# Full Bb Boehm Clarinet concert pitch range: D3 (50) .. Bb5 (82) = 33 semitones
CLARINET_MIDI_START = 50                        # Concert D3 (written E3, lowest Boehm clarinet note)
CLARINET_MIDI_END = 82                          # Concert Bb5 (written C6, top of clarion register)
N_CLARINET_NOTES = CLARINET_MIDI_END - CLARINET_MIDI_START + 1
CLARINET_NOTE_NAMES = tuple(
    f'{PITCH_NAMES[m % 12]}{(m // 12) - 1}'
    for m in range(CLARINET_MIDI_START, CLARINET_MIDI_END + 1)
)
CLARINET_NOTE_TO_IDX = {name: idx for idx, name in enumerate(CLARINET_NOTE_NAMES)}

# Bb Boehm Clarinet concert-pitch fingering table (exact 12-bit key chords across Chalumeau, Throat & Clarion)
# Key bits: 0=REG, 1=TH, 2=A_KEY, 3=L1, 4=L2, 5=L3, 6=L4_CS, 7=R1, 8=R2, 9=R3, 10=R4_EB, 11=R4_LOW
BOEHM_CHALUMEAU_CHORDS: dict[int, tuple[int, ...]] = {
    50: (1, 3, 4, 5, 7, 8, 9, 11),              # D3  (written E3):  T 123 | 123 + R4_LOW
    51: (1, 3, 4, 5, 6, 7, 8, 9, 11),           # D#3 (written F3):  T 123 | 123 + L4_CS + R4_LOW
    52: (1, 3, 4, 5, 6, 7, 8, 9),               # E3  (written F#3): T 123 | 123 + L4_CS
    53: (1, 3, 4, 5, 7, 8, 9),                  # F3  (written G3):  T 123 | 123
    54: (1, 3, 4, 5, 7, 8, 9, 10),              # F#3 (written G#3): T 123 | 123 + R4_EB
    55: (1, 3, 4, 5, 7, 8),                     # G3  (written A3):  T 123 | 12-
    56: (1, 3, 4, 5, 8),                        # G#3 (written Bb3): T 123 | -2- (forked R2)
    57: (1, 3, 4, 5, 7),                        # A3  (written B3):  T 123 | 1--
    58: (1, 3, 4, 5),                           # A#3 (written C4):  T 123 | ---
    59: (1, 3, 4, 5, 6),                        # B3  (written C#4): T 123 | --- + L4_CS
    60: (1, 3, 4),                              # C4  (written D4):  T 12- | ---
    61: (1, 3, 5),                              # C#4 (written Eb4): T 1-3 | --- (forked L3)
    62: (1, 3),                                 # D4  (written E4):  T 1-- | ---
    63: (1,),                                   # D#4 (written F4):  T --- | ---
    64: (1, 4),                                 # E4  (written F#4): T -2- | --- (forked L2)
    65: (),                                     # F4  (written G4):  open tube
    66: (2, 3),                                 # F#4 (written G#4): A_KEY + L1
    67: (2,),                                   # G4  (written A4):  throat A_KEY
    68: (0, 2),                                 # G#4 (written Bb4): throat A_KEY + REG
}

# Clarion register: exact cylindrical-pipe 12th overblow (+19 semitones) adding REG (key 0) to chalumeau D3..Eb4
BOEHM_FINGERING_TABLE: dict[int, tuple[int, ...]] = {
    **BOEHM_CHALUMEAU_CHORDS,
    **{midi + 19: (0, *keys) for midi, keys in BOEHM_CHALUMEAU_CHORDS.items() if midi <= 63}
}

# Physical clarinet geometry in clarinet_frame local coordinates (meters)
CLARINET_FRAME_POS = (0.0, 0.0, 0.120)
CLARINET_HAND_BASE_POS = (
    (-0.066, +0.356, 0.285),                    # lh_mount: +Y side pointing -Y (rotated 180 deg Z, upper joint)
    (+0.066, -0.356, 0.285)                     # rh_mount: -Y side pointing +Y (standard, lower joint)
)

# 12 Boehm key/tone-hole layout in clarinet_frame local coordinates:
# (name, x, y, z_local, col_rad, vis_rad, cap_hy, is_spatula)
# Calibrated so nominal chord actions depress every active pad cleanly to ~4.2-5.0 mm
# (well above KEY_SEAL_THRESH=3.0 mm and below KEY_OVERPRESS_THRESH=7.2 mm) with 0.0 mm open-key leakage
CLARINET_KEY_LAYOUT = (
    ('REG',    -0.1460, +0.0605, +0.0192, 0.0084, 0.0055, 0.0035, True),
    ('TH',     -0.1295, +0.0440, +0.0188, 0.0084, 0.0065, 0.0035, False),
    ('A_KEY',  -0.1190, +0.0020, +0.0156, 0.0056, 0.0050, 0.0160, True),
    ('L1',     -0.0990, +0.0005, +0.0150, 0.0056, 0.0062, 0.0160, False),
    ('L2',     -0.0770, -0.0025, +0.0144, 0.0056, 0.0062, 0.0160, False),
    ('L3',     -0.0550, +0.0005, +0.0150, 0.0056, 0.0062, 0.0160, False),
    ('L4_CS',  -0.0330, +0.0090, +0.0164, 0.0056, 0.0052, 0.0160, True),
    ('R1',     +0.0330, -0.0005, +0.0150, 0.0056, 0.0062, 0.0160, False),
    ('R2',     +0.0550, +0.0025, +0.0144, 0.0056, 0.0062, 0.0160, False),
    ('R3',     +0.0770, -0.0005, +0.0150, 0.0056, 0.0062, 0.0160, False),
    ('R4_EB',  +0.0970, -0.0165, +0.0166, 0.0054, 0.0050, 0.0120, True),
    ('R4_LOW', +0.1135, -0.0050, +0.0182, 0.0056, 0.0054, 0.0120, True),
)

# Physical key seal, leak & overpress thresholds (meters of pad slide deflection)
KEY_SEAL_THRESH = 0.0030                        # 3.0 mm airtight tone-hole pad seal
KEY_SEAL_RELEASE = 0.0014                       # 1.4 mm release hysteresis
KEY_LEAK_LO = 0.0010                            # [1.0 mm, 2.8 mm] half-hole turbulent air-leak squeak band
KEY_LEAK_HI = 0.0028
KEY_OVERPRESS_THRESH = 0.0072                   # 7.2 mm excessive pad slam
BREATH_ACTIVE_THRESH = 0.14                     # minimum pneumatic embouchure breath pressure for reed oscillation

# 28-D bimanual Shadow Hand action bounds (shared 14-D LH + 14-D RH synergy space)
CLARINET_ACT_LOW_1H = tensor([-0.06, -0.05, -0.035, -0.25, -0.75, -0.35, -0.35, -0.35, -0.35, 0.0, -0.15, -0.15, -0.15, -0.15])
CLARINET_ACT_HIGH_1H = tensor([0.06,  0.05,  0.035,  0.25,  0.90,  0.35,  0.35,  0.35,  0.35, 1.25, 1.15,  1.15,  1.15,  1.15])
CLARINET_NEUTRAL_LH = tensor([0., 0., 0.005, 0., 0.10, 0., 0., 0., 0., 0.15, 0.14, 0.14, 0.14, 0.14])
CLARINET_NEUTRAL_RH = tensor([0., 0., 0.005, 0., 0.70, 0., 0., 0., 0., 0.30, 0.14, 0.14, 0.14, 0.14])

CLARINET_ACT_LOW = cat((CLARINET_ACT_LOW_1H, CLARINET_ACT_LOW_1H))
CLARINET_ACT_HIGH = cat((CLARINET_ACT_HIGH_1H, CLARINET_ACT_HIGH_1H))
CLARINET_ACT_MID = 0.5 * (CLARINET_ACT_LOW + CLARINET_ACT_HIGH)
CLARINET_ACT_HALF = 0.5 * (CLARINET_ACT_HIGH - CLARINET_ACT_LOW)

# Observation & privileged critic dimensions
CLARINET_DIM_STATE = N_HAND_DOFS * 2 + N_CLARINET_KEYS   # q_hand(40) + dq_hand(40) + q_keys(12) = 92
# obs: state(92) + prev_act(28) + cur_chord(12) + next_chord(12) + phase_breath(4) + ret_now/d1/d2(84) = 232
CLARINET_OBS_DIM = CLARINET_DIM_STATE + N_ACT + 2 * N_CLARINET_KEYS + 4 + N_ACT * 3
CLARINET_PRIV_DIM = DIM_SIM_CONTEXT + N_CLARINET_KEYS    # sim_ctx(20) + key_target_err(12) = 32
CLARINET_CRITIC_OBS_DIM = CLARINET_OBS_DIM + CLARINET_PRIV_DIM
CLARINET_VISION_FOVY = (34., 36.)

# Bipartite contact spec: 9 playing fingertips [lh_th, lh_f1..4, rh_f1..4] x 12 clarinet keys
CLARINET_CONTACT_SPEC = BipartiteContactSpec(
    num_emb = 9,
    num_env = N_CLARINET_KEYS,
    env_dim = 8,
    competitive_groups = ((0, 1), (2, 3, 4, 5, 6), (7, 8, 9, 10, 11))
)

CLARINET_PARAM_BOUNDS = (
    ('clarinet_dx', -0.020, 0.020),
    ('clarinet_dy', -0.020, 0.020),
    ('clarinet_dz', -0.015, 0.015),
    ('clarinet_yaw', -0.08, 0.08),
    ('key_stiffness_scale', 0.35, 3.0),
    ('key_damping_scale', 0.35, 3.0),
    ('wrist_kp_scale', 0.35, 2.0),
    ('finger_kp_scale', 0.35, 2.0),
    ('hand_damping_scale', 0.35, 2.5)
)
CLARINET_GLOBAL_KEYS = tuple(key for key, _, _ in CLARINET_PARAM_BOUNDS)

# physics params, domain randomization & Metal GPU world tables

@dataclass
class ClarinetPhysicsParams:
    clarinet_dx: float = 0.
    clarinet_dy: float = 0.
    clarinet_dz: float = 0.
    clarinet_yaw: float = 0.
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
class ClarinetDomainRandRange:
    clarinet_dx: float = 0.0025
    clarinet_dy: float = 0.0025
    clarinet_dz: float = 0.0022
    clarinet_yaw: float = 0.008
    key_stiffness_scale: float = 0.30
    key_damping_scale: float = 0.25
    wrist_kp_scale: float = 0.22
    finger_kp_scale: float = 0.22
    hand_damping_scale: float = 0.22
    finger_bias_std: float = 0.020
    latency_choices: tuple[int, ...] = (0, 1)
    obs_noise_std: float = 0.0010

    @classmethod
    def zero(cls):
        return cls(**{key: 0. for key in CLARINET_GLOBAL_KEYS}, finger_bias_std = 0., latency_choices = (0,), obs_noise_std = 0.)

    def scaled(self, factor, latency_choices = None):
        updates = {key: getattr(self, key) * factor for key in CLARINET_GLOBAL_KEYS}
        return replace(
            self,
            **updates,
            finger_bias_std = self.finger_bias_std * factor,
            latency_choices = default(latency_choices, self.latency_choices)
        )

# Realistic hidden real-robot clarinet calibration mismatch:
# -3.6mm vertical drop + stiff needle springs + weaker tendon servos + 1-step latency + mixed +/- 10-finger biases
DEFAULT_REAL_CLARINET_PARAMS = ClarinetPhysicsParams(
    clarinet_dx = 0.0044,
    clarinet_dy = 0.0034,
    clarinet_dz = -0.0036,
    clarinet_yaw = 0.012,
    key_stiffness_scale = 1.82,
    key_damping_scale = 1.48,
    wrist_kp_scale = 0.72,
    finger_kp_scale = 0.62,
    hand_damping_scale = 1.40,
    action_latency = 1,
    finger_bias = (-0.052, -0.058, 0.036, -0.054, 0.042, 0.032, -0.056, 0.034, -0.052, -0.048),
    obs_noise_std = 0.0009
)

def sample_clarinet_world_params(center, dr, nworld, gen = None):
    batch = dict()
    for key, lo, hi in CLARINET_PARAM_BOUNDS:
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

def apply_clarinet_world_params_to_engine(engine, model, params_batch, act_prm_width = 6):
    apply_body_world_params_to_engine(
        engine, model, params_batch,
        body_name = 'clarinet_frame', n_env_dofs = N_CLARINET_KEYS, n_hand_dofs = N_HAND_DOFS,
        pose_keys = ('clarinet_dx', 'clarinet_dy', 'clarinet_dz', 'clarinet_yaw'),
        stiff_key = 'key_stiffness_scale', damp_key = 'key_damping_scale',
        wrist_act_idxs = WRIST_ACT_IDXS, finger_act_idxs = FINGER_ACT_IDXS,
        act_prm_width = act_prm_width
    )

# Boehm clarinet acoustic fingering & venting law

def clarinet_register_for_midi(midi):
    if midi <= 64:
        return 'chalumeau'
    if midi <= 68:
        return 'throat'
    return 'clarion'

def midi_to_clarinet_fingering(midi):
    """Map concert MIDI pitch (50..82) to (12-D binary key mask tuple, register string)."""
    m = max(CLARINET_MIDI_START, min(CLARINET_MIDI_END, int(midi)))
    active_keys = BOEHM_FINGERING_TABLE[m]
    mask = tuple(1 if i in active_keys else 0 for i in range(N_CLARINET_KEYS))
    return mask, clarinet_register_for_midi(m)

def keys_to_clarinet_midi(sealed_12):
    """
    Physical cylindrical-bore Boehm clarinet venting law (first-open-hole acoustics + 12th register overblow):
    Determines concert MIDI pitch strictly from the 12 physical pad seal bits.
    Any upstream unsealed hole vents the standing wave early -> immediately shifts pitch higher.
    """
    reg, th, a_key, l1, l2, l3, l4_cs, r1, r2, r3, r4_eb, r4_low = (bool(v) for v in sealed_12)

    # Throat tones (TH open): open tube = F4 (65), A_KEY = G4 (67), A_KEY+REG = Ab4 (68), A_KEY+L1 = F#4 (66)
    if not th:
        if a_key:
            if reg:
                return 68                               # Concert Ab4 (written Bb4)
            if l1:
                return 66                               # Concert F#4 (written G#4)
            return 67                                   # Concert G4  (written A4)
        return 65                                       # Concert F4  (written G4, open tube)

    # Main cylindrical-bore column starting from TH downward to FIRST OPEN TONE HOLE
    # Check forked upper-joint chromatic fingerings first (only when upstream is sealed):
    if not l1:
        # TH sealed, L1 open: written F4 (63), or forked L2 -> written F#4 (64)
        base_midi = 64 if l2 else 63
    elif not l2:
        # TH+L1 sealed, L2 open: written E4 (62), or forked L3 -> written Eb4 (61)
        base_midi = 61 if l3 else 62
    elif not l3:
        # TH+L1+L2 sealed, L3 open: written D4 (60)
        base_midi = 60
    elif not r1:
        # TH+L1+L2+L3 sealed, R1 open:
        #   + forked R2 -> Bb3 (56), + L4_CS -> C#4 (59), else C4 (58)
        if r2:
            base_midi = 56
        elif l4_cs:
            base_midi = 59
        else:
            base_midi = 58
    elif not r2:
        # TH..R1 sealed, R2 open: written B3 (57)
        base_midi = 57
    elif not r3:
        # TH..R2 sealed, R3 open: written A3 (55)
        base_midi = 55
    else:
        # All 7 main holes sealed (TH, L1, L2, L3, R1, R2, R3):
        # Bell/pinky chromatic spatula extensions
        if r4_low and l4_cs:
            base_midi = 51                              # Concert Eb3 / Clarion Bb4
        elif r4_low:
            base_midi = 50                              # Concert D3  / Clarion A4 (over the break)
        elif l4_cs:
            base_midi = 52                              # Concert E3  / Clarion B4
        elif r4_eb:
            base_midi = 54                              # Concert F#3 / Clarion C#5
        else:
            base_midi = 53                              # Concert F3  / Clarion C5

    # Register/speaker key vents the 3rd harmonic node -> exact cylindrical-pipe +19 semitone 12th overblow
    if reg:
        return min(CLARINET_MIDI_END, base_midi + 19)
    return base_midi

def clarinet_layout():
    """Return nominal world-frame 3D key/tone-hole positions and fingering lookup tensors."""
    base = tensor(CLARINET_FRAME_POS, dtype = torch.float32)
    key_pos_local = tensor([[row[1], row[2], row[3]] for row in CLARINET_KEY_LAYOUT], dtype = torch.float32)
    key_pos_world = base + key_pos_local
    # Top pad contact surface of each key collider
    key_strike_world = key_pos_world.clone()
    for idx, row in enumerate(CLARINET_KEY_LAYOUT):
        key_strike_world[idx, 2] += row[4] + 0.0052

    note_masks = zeros((N_CLARINET_NOTES, N_CLARINET_KEYS), dtype = torch.float32)
    for n_idx in range(N_CLARINET_NOTES):
        mask, _ = midi_to_clarinet_fingering(CLARINET_MIDI_START + n_idx)
        note_masks[n_idx] = tensor(mask, dtype = torch.float32)

    return dict(
        frame_pos = base,
        key_pos_local = key_pos_local,
        key_pos_world = key_pos_world,
        key_strike_world = key_strike_world,
        note_masks = note_masks
    )

def clarinet_act_to_norm(action):
    act = to_tensor(action)
    return ((act - CLARINET_ACT_MID.to(act.device)) / CLARINET_ACT_HALF.to(act.device)).clamp(-1., 1.)

# Menagerie bimanual Shadow Hands + 12-key Bb Boehm clarinet MJCF builder

class ClarinetSceneBuilder(ShadowHandSceneBuilder):
    forearm_tilt_deg = -6.
    arm_base_kp = 1150.
    arm_base_damp = 48.
    key_stiffness = 48.
    key_springref = -0.0022
    key_damping = 1.2
    slide_specs = (('tx', '1 0 0', '-0.06 0.06'), ('ty', '0 1 0', '-0.05 0.05'), ('tz', '0 0 1', '-0.035 0.035'))
    cam_top = ((0.00, -0.08, 0.74), (0.00, 0.00, 0.12))
    cam_hero = ((-0.26, -0.48, 0.56), (0.02, 0.00, 0.12))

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

    def _build_clarinet_hand_subtree(self, xml_path, side, base_pos, yaw_deg, params):
        root = ET.parse(xml_path).getroot()
        prefix = 'rh' if side == 'right' else 'lh'
        joint_defaults = self._extract_default_joints(root)
        meshes, mesh_rename = self._collect_meshes(root, prefix)

        forearm = root.find('worldbody').find(f"body[@name='{prefix}_forearm']")
        forearm.attrib.update(pos = '0 0 0', quat = self._forearm_quat_for_pose(self.forearm_tilt_deg, yaw_deg))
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
        for geom in mount.iter('geom'):
            gname = geom.attrib.get('name', '')
            if gname == 'lh_tip_col_0':
                # Broad ergonomic thumb pad enabling single-thumb REG+TH clarion bridge & isolated TH/REG sealing
                geom.attrib['size'] = '0.0088'
                geom.attrib['friction'] = '0.25 0.01 0.01'
            elif gname.startswith(('lh_tip_col_', 'rh_tip_col_')):
                geom.attrib['size'] = '0.0052'
                geom.attrib['friction'] = '0.25 0.01 0.01'

        actuators = self._configure_joints_and_actuators(mount, prefix, joint_defaults, params, arm_kp)
        return meshes, ET.tostring(mount, encoding = 'unicode'), actuators

    def _clarinet_key_specs(self, params):
        specs = []
        for idx, (kname, kx, ky, kz, crad, vrad, chy, is_spat) in enumerate(CLARINET_KEY_LAYOUT):
            specs.append(dict(
                idx = idx,
                name = kname,
                x = kx,
                y = ky,
                z = kz,
                col_rad = crad,
                vis_rad = vrad,
                cap_hy = chy,
                is_spatula = is_spat,
                stiffness = self.key_stiffness * params.key_stiffness_scale,
                springref = self.key_springref,
                damping = self.key_damping * params.key_damping_scale
            ))
        return specs

    def build_xml(
        self,
        params = None,
        template_name = 'bimanual_shadow_clarinet.xml.j2',
        model_name = 'bimanual_shadow_clarinet',
        extra_context = None
    ):
        params = default(params, ClarinetPhysicsParams())
        assets_root = self.ensure_assets()

        # Opposite-side clarinetist mounting: LH approaches upper joint from +Y (180 deg Z), RH approaches lower joint from -Y (0 deg Z)
        lh_meshes, lh_body, lh_acts = self._build_clarinet_hand_subtree(
            assets_root / 'left_hand.xml', 'left', CLARINET_HAND_BASE_POS[0], 180.0, params
        )
        rh_meshes, rh_body, rh_acts = self._build_clarinet_hand_subtree(
            assets_root / 'right_hand.xml', 'right', CLARINET_HAND_BASE_POS[1], 0.0, params
        )
        cpos = (
            CLARINET_FRAME_POS[0] + params.clarinet_dx,
            CLARINET_FRAME_POS[1] + params.clarinet_dy,
            CLARINET_FRAME_POS[2] + params.clarinet_dz
        )
        quat_c = yaw_to_quat(tensor([params.clarinet_yaw]))[0]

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
            clarinet_pos = f'{cpos[0]:.5f} {cpos[1]:.5f} {cpos[2]:.5f}',
            clarinet_quat = ' '.join(f'{v.item():.6f}' for v in quat_c),
            keys = self._clarinet_key_specs(params)
        ) | default(extra_context, dict())
        return TEMPLATE_ENV.get_template(template_name).render(**context)

def build_clarinet_xml(params = None, extra_context = None):
    return ClarinetSceneBuilder().build_xml(params = params, extra_context = extra_context)

def build_clarinet_model(params = None, extra_context = None):
    return mujoco.MjModel.from_xml_string(build_clarinet_xml(params = params, extra_context = extra_context))

# differentiable batched FK & multi-finger bimanual chord IK

class ClarinetKinematics(Module):
    """Differentiable batched PyTorch FK for all 10 Shadow Hand fingertips over the Bb clarinet."""

    def __init__(self, model, hand_dof_start = CLARINET_HAND_DOF_START):
        super().__init__()
        self.tips_fk = ShadowKinematics(model, hand_dof_start = hand_dof_start)
        self.tip_geom_ids = self.tips_fk.tip_geom_ids

    def forward(self, q_hand):                          # (* 40) -> (* 2 5 3)
        return self.tips_fk(q_hand)

class ClarinetHandIK:
    """Bimanual multi-finger Boehm chord IK with exact dynamic compliance verification."""
    target_press_depth = 0.0045                         # nominal ~4.5 mm airtight seal (realistic margin above 3.0 mm)
    hover_j3 = 0.14
    hover_th4 = 0.15
    press_j3 = 0.78
    press_mid_j3 = 0.76
    press_r4eb_j3 = 0.86
    press_r4low_j3 = 0.70

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    def solve_chord(self, key_mask_12, model = None, settle_verify = False):
        """Map any 12-bit Boehm key chord into an exact 28-D bimanual Shadow Hand action."""
        keys_on = {i for i, v in enumerate(key_mask_12) if float(v) > 0.5}
        lh = CLARINET_NEUTRAL_LH.clone()
        rh = CLARINET_NEUTRAL_RH.clone()

        reg, th, akey = (0 in keys_on), (1 in keys_on), (2 in keys_on)
        l1, l2, l3, l4 = (3 in keys_on), (4 in keys_on), (5 in keys_on), (6 in keys_on)
        r1, r2, r3, r4eb, r4low = (7 in keys_on), (8 in keys_on), (9 in keys_on), (10 in keys_on), (11 in keys_on)

        # Left Thumb: 4 authentic Boehm clarinet states (Open / TH only / TH+REG bridge / REG only)
        if reg and th:
            lh[4] = -0.17
            lh[9] = 0.80
        elif th:
            lh[4] = +0.02
            lh[9] = 0.84
        elif reg:
            lh[4] = -0.50
            lh[9] = 0.78
        else:
            lh[4] = +0.10
            lh[9] = self.hover_th4

        # Left Index: A_KEY (throat) vs L1 (main hole 1) vs both (F#4)
        if akey and l1:
            lh[0] = -0.004
            lh[5] = -0.18
            lh[10] = 0.82
        elif akey:
            lh[0] = -0.010
            lh[5] = -0.32
            lh[10] = self.press_j3
            if reg:
                lh[4] = -0.34
                lh[9] = 0.78
        elif l1:
            lh[5] = 0.0
            lh[10] = self.press_j3

        if l2:
            lh[11] = self.press_mid_j3
        if l3:
            lh[12] = self.press_j3
        if l4:
            lh[8] = 0.0
            lh[13] = self.press_j3

        # Right Hand: R1, R2, R3 + twin pinky spatulas (R4_EB vs R4_LOW)
        if r1:
            rh[10] = self.press_j3
        if r2:
            rh[11] = self.press_mid_j3
        if r3:
            rh[12] = self.press_j3
        if r4eb:
            rh[8] = +0.08
            rh[13] = self.press_r4eb_j3
        elif r4low:
            rh[8] = -0.32
            rh[13] = 0.76

        # Uniform engaged palm height across single-key and multi-key chords (plus mild multi-key spring compensation)
        n_lh = sum(k in keys_on for k in LH_KEY_IDXS)
        n_rh = sum(k in keys_on for k in RH_KEY_IDXS)
        lh[2] = (-0.0012 - 0.0003 * max(0, n_lh - 1)) if n_lh > 0 else 0.006
        rh[2] = (-0.0012 - 0.0003 * max(0, n_rh - 1)) if n_rh > 0 else 0.006

        act = cat((lh, rh)).clamp(CLARINET_ACT_LOW, CLARINET_ACT_HIGH)
        if not settle_verify or not exists(model):
            return act

        # 4-round closed-loop MuJoCo depth calibration toward target_press_depth (~4.5 mm)
        data = mujoco.MjData(model)
        key_to_act = {
            0: 9, 1: 9, 2: 10, 3: 10, 4: 11, 5: 12, 6: 13,
            7: 24, 8: 25, 9: 26, 10: 27, 11: 27
        }
        for _ in range(4):
            ctrl = to_numpy(synergy_2h_to_ctrl_40(act))
            data.qpos[:] = 0.
            data.qvel[:] = 0.
            data.qpos[CLARINET_HAND_DOF_START:] = ctrl
            for _ in range(14):
                data.ctrl[:] = ctrl
                mujoco.mj_step(model, data, nstep = SUBSTEPS)
            qk = data.qpos[:N_CLARINET_KEYS]
            changed = False
            # Also adjust per-hand tz gently if mean active depth on a hand is off
            for h_idx, k_group in ((0, LH_KEY_IDXS), (1, RH_KEY_IDXS)):
                active_g = [k for k in k_group if k in keys_on]
                if not active_g:
                    continue
                mean_err = self.target_press_depth - sum(float(qk[k]) for k in active_g) / len(active_g)
                if abs(mean_err) > 0.0006:
                    tz_idx = 2 + h_idx * N_ACT_1H
                    act[tz_idx] = (act[tz_idx] - max(-0.0035, min(0.0035, mean_err * 0.65))).clamp(
                        CLARINET_ACT_LOW[tz_idx], CLARINET_ACT_HIGH[tz_idx]
                    )
                    changed = True
            # Group keys sharing an effector (e.g. REG+TH on LH thumb) so shared joints step once cleanly
            eff_errs: dict[int, list[float]] = dict()
            for k_idx in sorted(keys_on):
                # Give lateral pinky spatulas (L4_CS, R4_EB, R4_LOW) +0.5mm extra nominal seal margin
                tgt_d = self.target_press_depth + (0.0005 if k_idx in (6, 10, 11) else 0.)
                err = tgt_d - float(qk[k_idx])
                if abs(err) > 0.0006:
                    eff_errs.setdefault(key_to_act[k_idx], []).append(err)
            for a_idx, errs in eff_errs.items():
                mean_e = sum(errs) / len(errs)
                step = max(-0.07, min(0.07, mean_e * 28.))
                hi_cap = 0.96 if a_idx == 9 else CLARINET_ACT_HIGH[a_idx].item()
                act[a_idx] = (act[a_idx] + step).clamp(CLARINET_ACT_LOW[a_idx].item(), hi_cap)
                changed = True
            if not changed:
                break
        return act

# real clarinetist video Human2Sim: URMP Handel La Rejouissance clip, ClarinetDetector,
# adaptive vertical-split MediaPipe tracking, ClarinetAudioExtractor & Retargeter

URMP_REJOUISSANCE_VIDEO_URL = (
    'https://huggingface.co/datasets/Eredis02/URMP/resolve/main/'
    '21_Rejouissance_cl_tbn_tba/Vid_21_Rejouissance_cl_tbn_tba.mp4'
)
URMP_REJOUISSANCE_AUDIO_URL = (
    'https://huggingface.co/datasets/Eredis02/URMP/resolve/main/'
    '21_Rejouissance_cl_tbn_tba/AuSep_1_cl_21_Rejouissance.wav'
)
# Tight studio crop around Clarinet 1 (left player in 1920x1080 URMP 21_Rejouissance_cl_tbn_tba)
URMP_REJOUISSANCE_CROP = (480, 460, 120, 415)   # w, h, x, y

@dataclass(frozen = True)
class ClarinetNoteEvent:
    note_idx: int                               # 0..32 (concert MIDI 50..82, D3..Bb5)
    note_name: str
    register: str                               # 'chalumeau' | 'throat' | 'clarion'
    key_mask: tuple[int, ...]                   # 12-bit Bb Boehm key seal chord
    start_step: int
    hold_steps: int
    end_step: int
    hand: int = 0                               # compatibility with NoteEvent-like utilities
    finger_hint: int = 1

@dataclass
class ClarinetCalib:
    mouthpiece_uv: tuple[float, float]
    bell_uv: tuple[float, float]
    bore_len_px: float
    bore_angle_rad: float
    key_u_px: Tensor                            # (12,) calibrated tone-hole u coords in video
    key_v_px: Tensor                            # (12,) calibrated tone-hole v coords in video
    calib_score: float
    crop_box: tuple[int, int, int, int]

@dataclass
class ClarinetCapture:
    frames_rgb: np.ndarray
    lh_lm21_px: Tensor                          # clarinetist's LEFT hand (upper joint, smaller Y in image)
    rh_lm21_px: Tensor                          # clarinetist's RIGHT hand (lower joint, larger Y in image)
    lh_det_rate: float
    rh_det_rate: float
    calib: ClarinetCalib
    extracted_events: list[ClarinetNoteEvent]
    breath_env: Tensor                          # (T,) non-pitched causal breath/tonguing airflow envelope [0, 1]
    a_retarget: Tensor                          # (T, 28) retargeted bimanual Shadow Hand actions
    key_pos_world: Tensor                       # (12, 3) nominal world key positions
    signals: dict[str, Any] = field(default_factory = dict)

    @property
    def total_steps(self):
        return len(self.frames_rgb)

    @property
    def register_counts(self):
        return {
            reg: sum(ev.register == reg for ev in self.extracted_events)
            for reg in ('chalumeau', 'throat', 'clarion')
        }

    @property
    def break_crossings(self):
        evs = self.extracted_events
        return sum((a.register == 'clarion') != (b.register == 'clarion') for a, b in zip(evs[:-1], evs[1:]))

def ensure_clarinet_clip(
    data_dir = 'data',
    start_sec = 1.8,
    duration_sec = 28.4,
    sample_rate = DEFAULT_SAMPLE_RATE,
    fps = 50,
    width = 600,
    height = 576,
    min_bytes = 100_000
):
    root = Path(data_dir)
    root.mkdir(parents = True, exist_ok = True)
    tag = f'{int(round(start_sec * 10))}_{int(duration_sec)}s'
    mp4_path = root / f'real_handel_rejouissance_{tag}.mp4'
    wav_path = root / f'real_handel_rejouissance_{tag}.wav'

    if not wav_path.exists() or wav_path.stat().st_size < min_bytes:
        tmp_wav = root / '_tmp_cl_raw.wav'
        # Strip studio HVAC rumble below Bb clarinet lowest D3 (146.8 Hz) with a clean 120 Hz high-pass
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', URMP_REJOUISSANCE_AUDIO_URL,
            '-af', 'highpass=f=120', '-ar', str(sample_rate), '-ac', '1', str(tmp_wav)
        ])
        y, _ = librosa.load(str(tmp_wav), sr = sample_rate, mono = True)
        peak = float(np.max(np.abs(y)))
        if peak > 1e-6:
            y = np.clip(y / peak * 0.85, -1., 1.)
        write_wav(y, wav_path, sample_rate = sample_rate)
        tmp_wav.unlink(missing_ok = True)

    if not mp4_path.exists() or mp4_path.stat().st_size < min_bytes:
        tmp_vid = root / '_tmp_cl_vid.mp4'
        cw, ch, cx, cy = URMP_REJOUISSANCE_CROP
        vf = f'crop={cw}:{ch}:{cx}:{cy},scale={width}:{height},fps={fps}'
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', URMP_REJOUISSANCE_VIDEO_URL, '-vf', vf,
            '-c:v', 'libx264', '-crf', '18', '-an', str(tmp_vid)
        ])
        run_quiet([
            'ffmpeg', '-y', '-i', str(tmp_vid), '-i', str(wav_path),
            '-c:v', 'copy', '-c:a', 'aac', '-shortest', str(mp4_path)
        ])
        tmp_vid.unlink(missing_ok = True)

    return mp4_path, wav_path

class ClarinetBimanualHandTracker(ROIBimanualHandTracker):
    """MediaPipe 42-pt bimanual tracker with vertical upper/lower-joint split and zoomed ROI fallback."""
    min_confidence = 0.14
    roi_half_w = 115
    roi_half_h = 115
    hand_ema = 0.80
    split_axis = 1
    first_is_lh = True
    sort_landmark = 9
    init_first_frac = (0.60, 0.45)
    init_second_frac = (0.58, 0.57)
    probe_max_frames = 160
    roi_margin_px = 28.
    failure_label = 'clarinet'

class ClarinetDetector:
    """Calibrate grenadilla clarinet bore axis, mouthpiece/bell endpoints & 12 key positions from video."""
    median_samples = 45
    dark_thresh = 72.

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    def detect(self, frames_rgb, lh_lm21_px, rh_lm21_px):
        stride = max(1, len(frames_rgb) // self.median_samples)
        median_rgb = to_numpy(to_tensor(frames_rgb[::stride]).median(dim = 0).values.to(torch.uint8))
        gray = to_tensor(cv2.cvtColor(median_rgb, cv2.COLOR_RGB2GRAY))
        height, width = gray.shape

        # Median fingertip centers along upper joint (LH) and lower joint (RH)
        lh_tips = lh_lm21_px[:, [8, 12, 16], :2].median(dim = 0).values.mean(dim = 0)
        rh_tips = rh_lm21_px[:, [8, 12, 16], :2].median(dim = 0).values.mean(dim = 0)

        # Estimate initial bore direction from LH upper-joint center -> RH lower-joint center
        axis = rh_tips - lh_tips
        if axis[1].item() < 12.:
            axis = tensor([38., 88.])
        mid_uv = 0.5 * (lh_tips + rh_tips)
        slope_init = axis[0].item() / max(10., axis[1].item())

        # Scan horizontal rows across the grenadilla barrel & lower joint for dark clarinet silhouette ridge
        y_lo = max(12, int(lh_tips[1].item() - 0.22 * height))
        y_hi = min(height - 12, int(rh_tips[1].item() + 0.28 * height))
        row_ys, row_xs, row_ws = [], [], []
        for ry in range(y_lo, y_hi, 3):
            x_exp = mid_uv[0].item() + slope_init * (ry - mid_uv[1].item())
            x0 = max(5, int(x_exp - 26))
            x1 = min(width - 5, int(x_exp + 26))
            if x1 - x0 < 8:
                continue
            row = gray[ry, x0:x1]
            min_v, min_x = row.min(dim = 0)
            if min_v.item() < self.dark_thresh + 35.:
                contrast = max(0., (row.quantile(0.90).item() - min_v.item()) / 255.)
                row_ys.append(float(ry))
                row_xs.append(float(x0 + min_x.item()))
                row_ws.append(contrast + 0.05)

        if len(row_ys) >= 12:
            ys = np.asarray(row_ys)
            xs = np.asarray(row_xs)
            ws = np.asarray(row_ws)
            sx, ix = np.polyfit(ys, xs, 1, w = ws)
            for _ in range(3):
                resid = np.abs(xs - (sx * ys + ix))
                inliers = resid < max(4.0, float(np.percentile(resid, 65)))
                if inliers.sum() >= 8:
                    sx, ix = np.polyfit(ys[inliers], xs[inliers], 1, w = ws[inliers])
            sx = float(np.clip(sx, -0.75, 0.75))
            ix = float(np.median(xs - sx * ys))
            inlier_frac = float(np.mean(np.abs(xs - (sx * ys + ix)) < 8.))
        else:
            sx = float(np.clip(slope_init, -0.75, 0.75))
            ix = float(mid_uv[0].item() - sx * mid_uv[1].item())
            inlier_frac = 0.65

        # Bore unit vector pointing mouthpiece -> bell
        b_len = math.hypot(sx, 1.)
        dir_u, dir_v = sx / b_len, 1. / b_len

        # Anchor physical world X coordinates (-0.077 = L2, +0.055 = R2) onto tracked LH & RH centers
        lh_v = float(lh_tips[1].item())
        rh_v = float(rh_tips[1].item())
        px_per_m = max(320., min(720., abs(rh_v - lh_v) * b_len / 0.132))
        origin_v = 0.5 * (lh_v + rh_v) + (0.011 / 0.132) * (rh_v - lh_v)
        origin_u = sx * origin_v + ix

        mouth_u = origin_u - 0.285 * px_per_m * dir_u
        mouth_v = origin_v - 0.285 * px_per_m * dir_v
        bell_u = origin_u + 0.280 * px_per_m * dir_u
        bell_v = origin_v + 0.280 * px_per_m * dir_v

        # Project all 12 physical key coordinates along calibrated bore line (with lateral offset for REG/TH/pinkies)
        perp_u, perp_v = -dir_v, dir_u
        key_u = []
        key_v = []
        for _, kx, ky, *_ in CLARINET_KEY_LAYOUT:
            u = origin_u + kx * px_per_m * dir_u + ky * 0.35 * px_per_m * perp_u
            v = origin_v + kx * px_per_m * dir_v + ky * 0.35 * px_per_m * perp_v
            key_u.append(u)
            key_v.append(v)

        hand_sep_ok = min(1., abs(rh_v - lh_v) / 60.)
        calib_score = min(0.99, 0.55 * inlier_frac + 0.45 * hand_sep_ok)
        return ClarinetCalib(
            mouthpiece_uv = (mouth_u, mouth_v),
            bell_uv = (bell_u, bell_v),
            bore_len_px = math.hypot(bell_u - mouth_u, bell_v - mouth_v),
            bore_angle_rad = math.atan2(bell_v - mouth_v, bell_u - mouth_u),
            key_u_px = tensor(key_u, dtype = torch.float32),
            key_v_px = tensor(key_v, dtype = torch.float32),
            calib_score = calib_score,
            crop_box = (0, 0, width, height)
        )

class ClarinetAudioExtractor(SignalExtractor):
    """Extract ClarinetNoteEvents & non-pitched causal breath/tonguing envelope from real audio + hands."""
    modality = 'audio'
    min_note_steps = 4                          # 80 ms minimum note duration
    voiced_rms_frac = 0.08
    same_pitch_dip_ratio = 0.68
    min_repeat_gap = 6
    max_hold_frac = 0.88

    def __init__(self, calib = None, **overrides):
        self.calib = calib
        apply_overrides(self, overrides)

    def extract_clarinet_notes(self, audio_wav, sr, lh_lm21_px, rh_lm21_px, calib, total_steps):
        audio_np = to_numpy(to_tensor(audio_wav))
        hop = int(round(sr * CTRL_DT))

        # 33-bin semitone CQT (D3..Bb5) & pure-audio monophonic pYIN pitch track
        cqt_33 = extract_cqt(audio_wav, sr, total_steps, CLARINET_MIDI_START, N_CLARINET_NOTES)
        f0, voiced = extract_microphone_f0(audio_wav, sr, total_steps, CLARINET_MIDI_START - 1, CLARINET_MIDI_END + 1)

        rms_np = librosa.feature.rms(y = audio_np, frame_length = 1024, hop_length = hop)[0]
        rms = pad_or_truncate_at_dim(to_tensor(rms_np), total_steps, dim = 0)
        rms_smooth = gaussian_smooth_1d(rms, sigma = 0.75, dim = 0)
        rms_ref = max(1e-4, torch.quantile(rms_smooth, 0.92).item())
        rms_thresh = max(1e-4, rms_ref * self.voiced_rms_frac)

        # Build frame-level concert MIDI pitch track (pYIN primary, CQT fallback on brief rapid attacks)
        midi_seq = full((total_steps,), -1, dtype = torch.long)
        for t in range(total_steps):
            if rms_smooth[t].item() < rms_thresh:
                continue
            if voiced[t].item():
                m = int(round(hz_to_midi(f0[t].item())))
                if CLARINET_MIDI_START <= m <= CLARINET_MIDI_END:
                    midi_seq[t] = m - CLARINET_MIDI_START
            else:
                col = cqt_33[:, t]
                if col.max().item() > 0.06:
                    midi_seq[t] = int(col.argmax().item())

        # Remove 1-frame pitch glitches while preserving crisp 16th-note baroque runs
        cleaned = midi_seq.numpy().copy()
        for t in range(1, total_steps - 1):
            if cleaned[t] != cleaned[t - 1] and cleaned[t] != cleaned[t + 1] and cleaned[t - 1] == cleaned[t + 1]:
                cleaned[t] = cleaned[t - 1]

        # Spectral onset strength for detecting tongued repeated-pitch articulations (e.g. G4-G4-G4-G4, B4-B4-B4-B4)
        onset_env_np = librosa.onset.onset_strength(y = audio_np, sr = sr, hop_length = hop)
        onset_env = pad_or_truncate_at_dim(to_tensor(onset_env_np), total_steps, dim = 0)
        onset_smooth = gaussian_smooth_1d(onset_env, sigma = 0.65, dim = 0)
        onset_thr = max(0.32, torch.quantile(onset_smooth, 0.70).item())

        # Segment contiguous pitch runs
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

        # Split repeated same-pitch notes on clear clarinet tonguing peaks / RMS dips
        segments = []
        tongue_steps = []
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
                    sur = max(
                        local_rms[max(0, pk - 5) : max(1, pk - 1)].max().item(),
                        local_rms[pk : min(len(local_rms), pk + 5)].max().item()
                    )
                    has_dip = dip < sur * self.same_pitch_dip_ratio
                    has_strong_atk = local_env[pk].item() > onset_thr * 1.38
                    if has_dip or has_strong_atk:
                        cuts.append(abs_t)
                        tongue_steps.append(abs_t)
            cuts.append(t1)
            for a, b in zip(cuts[:-1], cuts[1:]):
                if (b - a) >= self.min_note_steps:
                    segments.append((a, b, p))

        # Non-pitched causal breath/tonguing airflow envelope (purely loudness + tonguing dips, ZERO pitch info)
        # Gate on crisp unsmoothed RMS so Gaussian smoothing never smears breath into silent rests
        breath_env = ((rms_smooth - rms_thresh * 0.65) / max(1e-4, rms_ref * 0.55)).clamp(0., 1.)
        breath_env = where(rms >= rms_thresh, breath_env.clamp(min = 0.35), zeros(total_steps))
        # Brief 1-step tonguing reed interruption right before each detected repeated-note attack
        for ts in tongue_steps:
            if 0 < ts < total_steps:
                breath_env[ts - 1] = 0.05

        events = []
        for idx, (s0, s1, note_idx) in enumerate(segments):
            midi = CLARINET_MIDI_START + note_idx
            key_mask, reg = midi_to_clarinet_fingering(midi)
            dur = s1 - s0
            next_start = segments[idx + 1][0] if (idx + 1) < len(segments) else min(total_steps, s1 + 4)
            hold = max(self.min_note_steps, min(dur - 1 if dur > 5 else dur, int(round(dur * self.max_hold_frac))))
            end_step = min(total_steps, max(s0 + hold + 1, next_start))
            # Pick primary changing/lowest active finger as hint for digest diagnostics
            active_ks = [k for k, v in enumerate(key_mask) if v]
            f_hint = KEY_EFFECTOR_MAP[active_ks[-1]][1] if active_ks else 1

            events.append(ClarinetNoteEvent(
                note_idx = note_idx,
                note_name = CLARINET_NOTE_NAMES[note_idx],
                register = reg,
                key_mask = key_mask,
                start_step = s0,
                hold_steps = hold,
                end_step = end_step,
                hand = 0,
                finger_hint = f_hint
            ))

        return events, cqt_33, breath_env

    def extract(self, frames_rgb, lh_lm21_px, rh_lm21_px, **raw_signals):
        calib = self.calib if exists(self.calib) else ClarinetDetector().detect(frames_rgb, lh_lm21_px, rh_lm21_px)
        audio_wav = to_tensor(raw_signals['audio_wav'])
        sr = raw_signals.get('sr', DEFAULT_SAMPLE_RATE)
        events, cqt_33, breath_env = self.extract_clarinet_notes(
            audio_wav, sr, lh_lm21_px, rh_lm21_px, calib, len(frames_rgb)
        )
        return dict(
            events = events,
            cqt_real_33 = cqt_33,
            breath_env = breath_env,
            calib = calib,
            audio_wav = audio_wav,
            sr = sr,
            wav_path = raw_signals.get('wav_path')
        )

class ClarinetHandRetargeter:
    """Retarget human clarinet capture onto bimanual Shadow Hands with crisp multi-finger chord transitions."""
    rest_gap_steps = 8
    smooth_sigma = 0.12

    def __init__(self, ik = None, **overrides):
        self.ik = default(ik, ClarinetHandIK())
        apply_overrides(self, overrides)

    def retarget(self, events, total_steps, breath_env = None):
        model = build_clarinet_model()
        chord_cache = dict()
        for ev in events:
            if ev.note_idx not in chord_cache:
                chord_cache[ev.note_idx] = self.ik.solve_chord(ev.key_mask, model = model, settle_verify = True)

        open_pose = cat((CLARINET_NEUTRAL_LH, CLARINET_NEUTRAL_RH))
        init_pose = chord_cache[events[0].note_idx] if events else open_pose
        traj = repeat(init_pose, 'a -> t a', t = total_steps).clone()
        br = pad_or_truncate_at_dim(to_tensor(breath_env), total_steps, dim = 0) if exists(breath_env) else None

        for idx, ev in enumerate(events):
            pose = chord_cache[ev.note_idx]
            onset = ev.start_step
            next_ev = events[idx + 1] if (idx + 1) < len(events) else None
            # Hold chord cleanly until breath stops or 1 step before next note so fingers never lift while blowing
            if exists(next_ev) and (next_ev.start_step - (onset + ev.hold_steps)) < self.rest_gap_steps:
                hold_end = min(total_steps, max(onset + ev.hold_steps, next_ev.start_step - 1))
            else:
                hold_end = min(total_steps, onset + ev.hold_steps + 1)
                if exists(br):
                    lim = next_ev.start_step - 1 if exists(next_ev) else total_steps
                    while hold_end < lim and br[hold_end].item() >= BREATH_ACTIVE_THRESH:
                        hold_end += 1
                    hold_end = min(lim, hold_end + 1)

            # 2-step (40ms) physical lead pre-command so Shadow fingers settle airtight right at note onset
            pre_start = max(0, onset - 2)
            traj[pre_start:hold_end] = pose

            if not exists(next_ev) or (next_ev.start_step - hold_end) >= self.rest_gap_steps:
                if exists(next_ev):
                    # Place fingers silently onto the next phrase's chord 5 steps (100ms) before breath begins
                    nxt_ready = next_ev.start_step - 5
                    if exists(br):
                        t_scan = next_ev.start_step
                        while t_scan > hold_end and br[t_scan - 1].item() >= BREATH_ACTIVE_THRESH:
                            t_scan -= 1
                        nxt_ready = min(nxt_ready, t_scan - 5)
                    rest_end = min(total_steps, max(hold_end, nxt_ready))
                else:
                    rest_end = total_steps
                if rest_end > hold_end:
                    traj[hold_end:rest_end] = open_pose
                    if exists(next_ev):
                        traj[rest_end : next_ev.start_step] = chord_cache[next_ev.note_idx]

        # Light wrist smoothing only (preserve razor-sharp finger snaps over the break)
        for sl in (slice(0, 4), slice(14, 18)):
            traj[:, sl] = gaussian_smooth_1d(traj[:, sl], sigma = self.smooth_sigma, dim = 0)
        return traj.clamp(CLARINET_ACT_LOW, CLARINET_ACT_HIGH)

def run_clarinet_human2sim(
    data_dir = 'data',
    start_sec = 1.8,
    duration_sec = 28.4,
    use_cache = True,
    video_path = None,
    audio_path = None
):
    if exists(video_path) and exists(audio_path):
        mp4_path, wav_path = Path(video_path), Path(audio_path)
    else:
        mp4_path, wav_path = ensure_clarinet_clip(data_dir, start_sec = start_sec, duration_sec = duration_sec)
    frames_rgb = load_video_frames(mp4_path)
    audio_np, sr = librosa.load(str(wav_path), sr = DEFAULT_SAMPLE_RATE, mono = True)

    tag = f'{mp4_path.stem}_{int(round(start_sec * 10))}_{int(duration_sec)}s' if exists(video_path) else f'{int(round(start_sec * 10))}_{int(duration_sec)}s'
    cache_path = Path(data_dir) / f'real_clarinet_mp_cache_{tag}.npz'
    mp_out = None
    if use_cache and cache_path.exists():
        cached = np.load(cache_path)
        if cached['lh_lm21_px'].shape[0] == len(frames_rgb):
            mp_out = {k: to_tensor(cached[k]) for k in cached.files}

    if not exists(mp_out):
        mp_out = ClarinetBimanualHandTracker(data_dir = data_dir).track(frames_rgb)
        if use_cache:
            np.savez_compressed(cache_path, **{k: to_numpy(v) for k, v in mp_out.items()})

    calib = ClarinetDetector().detect(frames_rgb, mp_out['lh_lm21_px'], mp_out['rh_lm21_px'])
    extracted = ClarinetAudioExtractor(calib = calib).extract(
        frames_rgb, mp_out['lh_lm21_px'], mp_out['rh_lm21_px'],
        audio_wav = to_tensor(audio_np), sr = sr, wav_path = wav_path
    )
    events = extracted.pop('events')
    breath_env = extracted.pop('breath_env')
    layout = clarinet_layout()
    a_retarget = ClarinetHandRetargeter().retarget(events, len(frames_rgb), breath_env = breath_env)

    return ClarinetCapture(
        frames_rgb = frames_rgb,
        lh_lm21_px = mp_out['lh_lm21_px'],
        rh_lm21_px = mp_out['rh_lm21_px'],
        lh_det_rate = mp_out['lh_det_rate'][0].item(),
        rh_det_rate = mp_out['rh_det_rate'][0].item(),
        calib = calib,
        extracted_events = events,
        breath_env = breath_env,
        a_retarget = a_retarget,
        key_pos_world = layout['key_pos_world'],
        signals = dict(audio = extracted)
    )

# causal cylindrical-bore clarinet acoustics, synthesizer & pure-audio judge

def _causal_reed_energy(
    midi_seq,
    breath_seq,
    squeak_seq,
    tau_up = 0.018,
    tau_dn = 0.012,
    pitch_change_keep = 0.22
):
    """Strictly causal 1st-order cane-reed standing-wave energy ODE (zero future lookahead)."""
    alpha_up = 1. - math.exp(-CTRL_DT / tau_up)
    alpha_dn = 1. - math.exp(-CTRL_DT / tau_dn)
    energy = 0.
    prev_midi = -1
    out = []

    for cur_m, br, sq in zip(midi_seq.tolist(), breath_seq.tolist(), squeak_seq.tolist()):
        blowing = br >= BREATH_ACTIVE_THRESH
        if prev_midi >= 0 and cur_m != prev_midi:
            energy *= pitch_change_keep
        target = br * (1. - 0.15 * sq) if blowing else 0.
        if blowing:
            energy = energy + alpha_up * (target - energy)
        else:
            energy = energy * (1. - alpha_dn)
        out.append(energy if (blowing or energy > 0.05) else 0.)
        prev_midi = cur_m if blowing else -1

    return tensor(out, dtype = torch.float32)

def extract_clarinet_physical_state(qpos_seq, breath_env, clarinet_params = None):
    """
    Strictly causal physical clarinet state extractor from 12 MuJoCo key deflections & breath airflow.
    - Computes exact Boehm concert pitch purely from sealed keys (first-open-hole cylindrical-bore law).
    - Detects half-hole partial-seal leaks in [KEY_LEAK_LO, KEY_LEAK_HI] -> woodwind reed squeak.
    - Zero future lookahead: modifying qpos[t >= k] never alters phys_state[:k].
    """
    qpos = to_tensor(qpos_seq)
    total_steps = size(qpos, '[t] d')
    q_keys = qpos[:, :N_CLARINET_KEYS]
    breath = pad_or_truncate_at_dim(to_tensor(breath_env), total_steps, dim = 0).clamp(0., 1.)

    sealed = q_keys >= KEY_SEAL_THRESH
    # Half-hole partial seal severity: peaks sharply in [1.0 mm, 2.8 mm] when pad hovers/lingers leaky over chimney
    # Strictly causal velocity/persistence gate: rapid crisp 20ms key lifts/drops do not trigger bogus 1-frame squeaks
    mid_leak = 0.5 * (KEY_LEAK_LO + KEY_LEAK_HI)
    half_span = 0.5 * (KEY_LEAK_HI - KEY_LEAK_LO)
    in_leak_band = (q_keys >= KEY_LEAK_LO) & (q_keys < KEY_SEAL_THRESH)
    prev_q = cat((q_keys[:1], q_keys[:-1]), dim = 0)
    prev_leak = cat((in_leak_band[:1], in_leak_band[:-1]), dim = 0)
    sustained_leak = in_leak_band & (prev_leak | ((q_keys - prev_q).abs() < 0.0012))
    leak_per_key = where(
        sustained_leak,
        (1. - ((q_keys - mid_leak).abs() / max(1e-4, half_span)).clamp(0., 1.) * 0.45).clamp(0.45, 1.),
        zeros(q_keys.shape)
    )
    # Overpressing also introduces mechanical pad-slam instability
    overpress = ((q_keys - KEY_OVERPRESS_THRESH) / 0.0020).clamp(0., 1.)

    midi_list = []
    hz_list = []
    is_clarion_list = []
    squeak_list = []

    sealed_np = sealed.numpy()
    leak_np = leak_per_key.numpy()
    over_np = overpress.numpy()
    br_np = breath.numpy()

    for t in range(total_steps):
        s_row = sealed_np[t]
        m = keys_to_clarinet_midi(s_row)
        midi_list.append(m)
        hz_list.append(midi_to_hz(m))
        is_clarion_list.append(1. if (bool(s_row[0]) and bool(s_row[1])) else 0.)

        # Any leaking key across the bore destabilizes the reed into an audible squeak/air-leak
        # Extra penalty for contradictory throat A_KEY + upper-joint seals (venting conflict)
        conflict = 0.65 if (bool(s_row[2]) and bool(s_row[1]) and bool(s_row[3])) else 0.
        lk_max = float(leak_np[t].max())
        lk_sum = float(leak_np[t].sum())
        ov_max = float(over_np[t].max())
        sq = min(1., lk_max * 0.85 + 0.25 * max(0., lk_sum - lk_max) + conflict + 0.35 * ov_max)
        squeak_list.append(sq if br_np[t] >= BREATH_ACTIVE_THRESH else 0.)

    midi_t = tensor(midi_list, dtype = torch.long)
    freq_hz = tensor(hz_list, dtype = torch.float32)
    is_clarion = tensor(is_clarion_list, dtype = torch.float32)
    squeak = tensor(squeak_list, dtype = torch.float32)
    reed_amp = _causal_reed_energy(midi_t, breath, squeak)

    return dict(
        q_keys = q_keys,
        sealed = sealed,
        breath = breath,
        midi = midi_t,
        freq_hz = freq_hz,
        is_clarion = is_clarion,
        squeak = squeak,
        reed_amp = reed_amp
    )

def extract_clarinet_note_events_from_state(phys_state, min_note_steps = 3, max_squeak = 0.42):
    """Extract sounded discrete (onset_step, note_idx) events strictly from causal physical clarinet state."""
    reed_amp = phys_state['reed_amp']
    breath = phys_state['breath']
    midi = phys_state['midi']
    squeak = phys_state.get('squeak', torch.zeros_like(reed_amp))
    total_steps = len(reed_amp)

    clean = ((reed_amp > 0.20) & (breath >= BREATH_ACTIVE_THRESH) & (squeak <= max_squeak)).tolist()
    m_list = midi.tolist()
    br_list = breath.tolist()

    onsets = []
    cur_note = None
    cur_start = -1
    for t in range(total_steps):
        if not clean[t]:
            cur_note = None
            continue
        note_idx = m_list[t] - CLARINET_MIDI_START
        if not (0 <= note_idx < N_CLARINET_NOTES):
            cur_note = None
            continue
        tongued = (t > 0) and (br_list[t - 1] < BREATH_ACTIVE_THRESH) and ((t - cur_start) >= min_note_steps)
        is_new = (not exists(cur_note)) or (note_idx != cur_note) or tongued
        if is_new:
            # Require at least min_note_steps (60 ms) consecutive clean frames to filter rapid finger-switch transients
            if (t + min_note_steps) <= total_steps and all(
                clean[t + k] and (m_list[t + k] - CLARINET_MIDI_START == note_idx)
                for k in range(min_note_steps)
            ):
                onsets.append((t, note_idx))
                cur_note = note_idx
                cur_start = t
    return sorted(onsets)

def evaluate_clarinet_performance(qpos_seq, events, breath_env, clarinet_params = None, onset_tol_steps = 6):
    """Score clarinet rollout physically from MuJoCo key seals, Boehm venting & reed stability."""
    phys = extract_clarinet_physical_state(qpos_seq, breath_env, clarinet_params = clarinet_params)
    return match_onsets(extract_clarinet_note_events_from_state(phys), events, onset_tol_steps = onset_tol_steps), phys

class ClarinetSynthesizer:
    """Physics-driven cylindrical closed-pipe single-reed Bb clarinet synthesizer (odd-harmonic chalumeau + singing clarion)."""
    sample_rate = DEFAULT_SAMPLE_RATE
    ctrl_dt = CTRL_DT
    # Chalumeau register: canonical closed-open cylindrical pipe (strong ODD harmonics 1, 3, 5, 7, 9; suppressed even)
    chal_harmonics = (
        (1, 1.00), (2, 0.08), (3, 0.72), (4, 0.09), (5, 0.42), (6, 0.07), (7, 0.22), (8, 0.04), (9, 0.11)
    )
    # Clarion register: bright woody singing overtones with bell radiation formants
    clar_harmonics = (
        (1, 1.00), (2, 0.42), (3, 0.56), (4, 0.24), (5, 0.28), (6, 0.12), (7, 0.10)
    )
    # Clarinet acoustic bore & bell formants: (center_hz, bandwidth_hz, gain)
    bore_formants = (
        (920., 260., 0.85),
        (1650., 360., 1.25),
        (3100., 620., 0.80)
    )
    breath_noise_gain = 0.016
    squeak_gain = 1.55
    norm_gain = 0.85
    eps = 1e-6

    def __init__(self, sample_rate = DEFAULT_SAMPLE_RATE, ctrl_dt = CTRL_DT, **overrides):
        self.sample_rate = sample_rate
        self.ctrl_dt = ctrl_dt
        apply_overrides(self, overrides)

    def _bore_gain(self, freqs_hz):
        gain = torch.full_like(freqs_hz, 0.40)
        for f0, bw, g in self.bore_formants:
            gain = gain + g / (1. + ((freqs_hz - f0) / bw).square())
        return gain

    def synthesize_from_state(self, phys_state, out_path = None):
        reed_amp = to_tensor(phys_state['reed_amp']).double()
        freq_hz = to_tensor(phys_state['freq_hz']).double().clamp(min = 120., max = 2200.)
        is_clar = to_tensor(phys_state.get('is_clarion', torch.ones_like(reed_amp))).double().clamp(0., 1.)
        squeak = to_tensor(phys_state.get('squeak', torch.zeros_like(reed_amp))).double().clamp(0., 1.)
        breath = to_tensor(phys_state.get('breath', reed_amp)).double()

        num_steps = len(reed_amp)
        hop = int(round(self.ctrl_dt * self.sample_rate))
        num_samples = num_steps * hop
        if reed_amp.max().item() < 1e-4:
            out = zeros(num_samples, dtype = torch.float32)
            if exists(out_path):
                write_wav(out, out_path, sample_rate = self.sample_rate)
            return out

        gen = make_generator(2027)
        t_sample = linspace(0., float(num_steps - 1), num_samples, dtype = torch.float64)
        idx0 = t_sample.long().clamp(0, num_steps - 2)
        frac = t_sample - idx0.double()

        # Crisp tonguing articulation dip when breath drops below threshold
        art_env = where(breath >= BREATH_ACTIVE_THRESH, ones(num_steps, dtype = torch.float64), full((num_steps,), 0.08, dtype = torch.float64))
        amp_ctrl = reed_amp * art_env

        # Hold last active pitch during brief release tails so fading decay never jumps
        hz_ctrl = freq_hz.clone()
        last_hz = float(freq_hz[0].item())
        active_flag = (reed_amp > 0.12).tolist()
        for t_i in range(num_steps):
            if active_flag[t_i]:
                last_hz = freq_hz[t_i].item()
            else:
                hz_ctrl[t_i] = last_hz

        amp_s = torch.lerp(amp_ctrl[idx0], amp_ctrl[idx0 + 1], frac)
        clar_s = torch.lerp(is_clar[idx0], is_clar[idx0 + 1], frac)
        squeak_s = torch.lerp(squeak[idx0], squeak[idx0 + 1], frac)
        step_idx_s = t_sample.round().long().clamp(0, num_steps - 1)
        hz_s = hz_ctrl[step_idx_s]

        # Short 3 ms fade at pitch transitions to prevent click artifacts
        pitch_jump = pad_left_at_dim((hz_s[1:] - hz_s[:-1]).abs() > 2., 1, dim = 0, value = False)
        if pitch_jump.any().item():
            fade_len = min(72, hop // 4)
            for j_idx in pitch_jump.nonzero(as_tuple = True)[0].tolist():
                lo_j = max(0, j_idx - fade_len)
                hi_j = min(num_samples, j_idx + fade_len)
                amp_s[lo_j:hi_j] *= torch.abs(linspace(-1., 1., hi_j - lo_j, dtype = torch.float64))

        phase = torch.cumsum(2. * math.pi * hz_s / self.sample_rate, dim = 0)

        # Blend chalumeau (odd-harmonic closed pipe) & clarion (bright woodwind) waveforms
        chal_wave = zeros(num_samples, dtype = torch.float64)
        for h, w_h in self.chal_harmonics:
            hf = hz_s * h
            nyq = (hf < 0.45 * self.sample_rate).double()
            chal_wave = chal_wave + (w_h * nyq * self._bore_gain(hf)) * torch.sin(h * phase)

        clar_wave = zeros(num_samples, dtype = torch.float64)
        for h, w_h in self.clar_harmonics:
            hf = hz_s * h
            nyq = (hf < 0.45 * self.sample_rate).double()
            clar_wave = clar_wave + (w_h * nyq * self._bore_gain(hf)) * torch.sin(h * phase)

        clean_wave = (1. - clar_s) * chal_wave + clar_s * clar_wave

        # Half-hole leaky pad squeak: harsh ~2680 Hz reed-chirp + broadband air hiss collapsing fundamental
        raw_noise = torch.randn(num_samples, generator = gen, dtype = torch.float64)
        t_sec = arange(num_samples, dtype = torch.float64) / self.sample_rate
        squeak_chirp = torch.sin(2. * math.pi * (2680. + 220. * torch.sin(2. * math.pi * 19. * t_sec)) * t_sec + 1.8 * raw_noise)
        leak_wave = squeak_s * self.squeak_gain * (0.55 * squeak_chirp + 0.65 * raw_noise)
        tonal_keep = (1. - 0.90 * squeak_s).clamp(min = 0.06)

        audio = amp_s * (tonal_keep * clean_wave + self.breath_noise_gain * raw_noise + leak_wave)
        peak = audio.abs().max().item()
        if peak > self.eps:
            audio = (audio / max(peak, 0.85) * self.norm_gain).clamp(-1., 1.)

        out = audio.float()
        if exists(out_path):
            write_wav(out, out_path, sample_rate = self.sample_rate)
        return out

    def synthesize(self, qpos_seq, breath_env, clarinet_params = None, out_path = None):
        phys = extract_clarinet_physical_state(qpos_seq, breath_env, clarinet_params = clarinet_params)
        return self.synthesize_from_state(phys, out_path = out_path)

    def synthesize_ideal_events(self, events, breath_env, total_steps, out_path = None):
        """Synthesize an ideal ceiling reference directly from target ClarinetNoteEvents."""
        reed_amp = zeros(total_steps)
        freq_hz = full((total_steps,), midi_to_hz(65))
        is_clar = zeros(total_steps)
        br = pad_or_truncate_at_dim(to_tensor(breath_env), total_steps, dim = 0).clamp(0., 1.).clone()
        for ev in events:
            t0 = ev.start_step
            t1 = min(total_steps, ev.start_step + ev.hold_steps)
            if t1 <= t0:
                continue
            midi = CLARINET_MIDI_START + ev.note_idx
            reed_amp[t0:t1] = 0.90
            freq_hz[t0:t1] = midi_to_hz(midi)
            is_clar[t0:t1] = 1. if ev.register == 'clarion' else 0.
            br[t0:t1] = br[t0:t1].clamp(min = 0.80)
            if t0 > 0:
                br[t0 - 1] = 0.05
        return self.synthesize_from_state(
            dict(reed_amp = reed_amp, freq_hz = freq_hz, is_clarion = is_clar, breath = br),
            out_path = out_path
        )

class ClarinetTranscriber(CQTTranscriber):
    """Pure-audio CQT clarinet transcriber tuned for cylindrical closed-pipe odd harmonics (+19 semitone 12th)."""
    harmonic_weights = ((19, 1.45), (12, 0.75), (28, 0.65), (24, 0.45))
    attack_thresh = 0.36
    peak_thresh = 0.70
    min_gap = 4
    post_win = 4
    tail_margin = 2
    neighbor_ratio = 0.55
    check_intonation = True
    prune_overtone_shifts = (19, 12, 28, 24)
    overtone_fund_ratio = 0.25
    return_cents = True

    def transcribe(self, audio_robot, sr, total_steps, n_bins = N_CLARINET_NOTES, midi_base = CLARINET_MIDI_START):
        return super().transcribe(audio_robot, sr, total_steps, n_bins = n_bins, midi_base = midi_base)

    def __call__(self, audio_robot, sr, total_steps, n_bins = N_CLARINET_NOTES, midi_base = CLARINET_MIDI_START):
        return self.transcribe(audio_robot, sr, total_steps, n_bins = n_bins, midi_base = midi_base)

class ClarinetAudioJudge(AudioReconstructionJudge):
    """Pure-audio SignalJudge for Shadow Hands Clarinet (never peeks at joint angles or ground truth)."""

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
        synth = default(synthesizer, ClarinetSynthesizer(sample_rate = sr))
        super().__init__(
            audio_human_ref = audio_human_ref,
            sr = sr,
            cqt_real_ref = cqt_real_ref,
            target_events = target_events,
            midi_base = CLARINET_MIDI_START,
            chroma_octaves = 3,
            onset_tol_steps = onset_tol_steps,
            transcriber = default(transcriber, ClarinetTranscriber(silence_thresh = self.silence_thresh)),
            synthesizer = synth,
            audio_from_report = lambda rep, wav_out = None: synth.synthesize_from_state(rep.signals['phys_state'], out_path = wav_out),
            **overrides
        )

# rollout, hidden RealRobotEnv, gap measurement & GPU CEM ClarinetSysIDSolver

class ClarinetRolloutTrace(NamedTuple):
    actions_sent: Tensor
    qpos: Tensor
    qvel: Tensor
    key_q: Tensor

@dataclass
class ClarinetRealTestReport:
    test_name: str
    actions_sent: Tensor
    qpos_obs: Tensor
    qvel_obs: Tensor
    key_q: Tensor                               # (T, 12) physical clarinet tone-hole/key pad deflections
    score_eval: ScoreEval
    rgb_hero: np.ndarray | None = None
    signals: dict[str, Any] = field(default_factory = dict)

    @property
    def key_angles(self):
        return self.key_q

def rollout_clarinet(model, params, step_fn, a_init, total_steps, gen = None, vel_noise_mult = 5.):
    trace = rollout_bimanual(
        model, params, step_fn, a_init, total_steps,
        hand_dof_start = CLARINET_HAND_DOF_START, n_env_dofs = N_CLARINET_KEYS,
        act_low = CLARINET_ACT_LOW, act_high = CLARINET_ACT_HIGH,
        synergy_fn = synergy_2h_to_ctrl_40, gen = gen, vel_noise_mult = vel_noise_mult,
        vision_fovy = CLARINET_VISION_FOVY
    )
    return ClarinetRolloutTrace(trace.actions_sent, trace.qpos, trace.qvel, trace.key_angles)

class ClarinetRealRobotEnv:
    """Isolated hidden vanilla MuJoCo C real-robot clarinet evaluator (zero peeking)."""

    def __init__(self, target_events, breath_env, total_steps, hidden_params = None, seed = 2026, eval_seed_stride = 100):
        self.__true_params = default(hidden_params, DEFAULT_REAL_CLARINET_PARAMS).copy()
        self._model = build_clarinet_model(params = self.__true_params)
        self._gt_events = list(target_events)
        self._breath_env = pad_or_truncate_at_dim(to_tensor(breath_env), total_steps, dim = 0)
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
        trace = rollout_clarinet(self._model, self.__true_params, policy_step_fn, a_init_28, self._total_steps, gen = gen)

        rgb_hero = None
        if render_hero:
            rgb_hero = render_shadow_frames(
                self._model, trace.qpos, camera = 'cam_hero',
                width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
            )

        score, phys_state = evaluate_clarinet_performance(
            trace.qpos, self._gt_events, self._breath_env, clarinet_params = self.__true_params
        )
        audio_wav = ClarinetSynthesizer().synthesize_from_state(phys_state)
        return ClarinetRealTestReport(
            test_name = test_name,
            actions_sent = trace.actions_sent,
            qpos_obs = trace.qpos,
            qvel_obs = trace.qvel,
            key_q = trace.key_q,
            score_eval = score,
            rgb_hero = rgb_hero,
            signals = dict(key_q = trace.key_q, phys_state = phys_state, audio_wav = audio_wav)
        )

def measure_clarinet_sim_vs_real_gap(sim_params, report):
    model = build_clarinet_model(params = sim_params)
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
    hand_diff = q_sim_all[1:, CLARINET_HAND_DOF_START:] - report.qpos_obs[1:, CLARINET_HAND_DOF_START:]
    key_diff = q_sim_all[1:, :N_CLARINET_KEYS] - report.qpos_obs[1:, :N_CLARINET_KEYS]
    sim_seal = q_sim_all[1:, :N_CLARINET_KEYS] >= KEY_SEAL_THRESH
    real_seal = report.qpos_obs[1:, :N_CLARINET_KEYS] >= KEY_SEAL_THRESH

    return dict(
        hand_rmse = hand_diff.square().mean().sqrt().item(),
        key_rmse = key_diff.square().mean().sqrt().item(),
        contact_binary_acc = (sim_seal == real_seal).float().mean().item()
    )

class ClarinetSysIDLossWeights(NamedTuple):
    hand_pos: float
    hand_vel: float
    key_pos: float
    key_bin: float

class ClarinetSysIDRun(NamedTuple):
    engine: Any
    model: Any
    hand_weights_sq: Tensor
    lo: Tensor
    hi: Tensor
    min_std: Tensor
    num_elites: int
    gen: torch.Generator

class ClarinetSysIDSolver:
    """GPU-batched CEM System Identification for hidden clarinet pose, Boehm key springs & Shadow Hand dynamics."""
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
    contact_key_thresh = 0.0012
    contact_frame_weight = 0.65
    free_frame_weight = 1.35
    active_key_thresh = 0.0008
    active_key_weight = 40.
    mean_ema = 0.75
    std_ema = 0.65
    std_decay = 0.62
    finger_mean_ema = 0.78
    finger_std_decay = 0.55
    finger_min_std = 0.0020
    global_init_std = (0.0060, 0.0055, 0.0050, 0.016, 0.55, 0.42, 0.28, 0.30, 0.35)
    global_min_std = (0.00025, 0.00025, 0.00025, 0.0010, 0.025, 0.025, 0.012, 0.012, 0.018)

    search_bounds = dict(
        clarinet_dx = (-0.015, 0.015),
        clarinet_dy = (-0.015, 0.015),
        clarinet_dz = (-0.012, 0.012),
        clarinet_yaw = (-0.045, 0.045),
        key_stiffness_scale = (0.50, 2.60),
        key_damping_scale = (0.50, 2.40),
        wrist_kp_scale = (0.40, 1.50),
        finger_kp_scale = (0.40, 1.50),
        hand_damping_scale = (0.50, 2.20),
        finger_bias = (-0.11, 0.11)
    )
    loss_weights = dict(
        hand_global = ClarinetSysIDLossWeights(24., 14., 80., 0.00),
        clarinet = ClarinetSysIDLossWeights(4., 0., 2800., 1.35),
        joint = ClarinetSysIDLossWeights(18., 10., 2200., 1.00),
        fingers = ClarinetSysIDLossWeights(18., 10., 2200., 1.00)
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

    def _evaluate(self, engine, model, reports, latency, window, hand_weights_sq, candidates, loss_mode):
        w = size(candidates, '[w] d')
        n_global = len(CLARINET_GLOBAL_KEYS)
        world_tables = {key: candidates[:, idx].float() for idx, key in enumerate(CLARINET_GLOBAL_KEYS)}
        apply_clarinet_world_params_to_engine(engine, model, world_tables)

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

                hand_pos_err = q_sim[:, CLARINET_HAND_DOF_START:] - q_real[CLARINET_HAND_DOF_START:]
                hand_vel_err = v_sim[:, CLARINET_HAND_DOF_START:] - v_real[CLARINET_HAND_DOF_START:]
                real_k = q_real[:N_CLARINET_KEYS]
                sim_k = q_sim[:, :N_CLARINET_KEYS]

                if loss_mode in ('hand_global', 'fingers'):
                    in_contact = real_k.max().item() > self.contact_key_thresh
                    frame_w = self.contact_frame_weight if in_contact else self.free_frame_weight
                else:
                    frame_w = 1.

                hand_pos_loss = hand_pos_loss + frame_w * (hand_weights_sq * hand_pos_err.square()).mean(dim = 1)
                vel_sq = (hand_vel_err * self.hand_vel_scale).square()
                hand_vel_loss = hand_vel_loss + frame_w * (hand_weights_sq * vel_sq).mean(dim = 1)
                finger_loss = finger_loss + frame_w * hand_pos_err[:, PRESS_DOFS_10].square()

                active_k = (real_k > self.active_key_thresh) | (sim_k > self.active_key_thresh)
                key_w = 1. + self.active_key_weight * active_k.double()
                key_pos_loss = key_pos_loss + (key_w * (sim_k - real_k).square()).mean(dim = 1)

                sim_on = (sim_k >= KEY_SEAL_THRESH).double()
                real_on = (real_k >= KEY_SEAL_THRESH).double()
                key_bin_loss = key_bin_loss + (sim_on - real_on).abs().mean(dim = 1)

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

            losses, _ = self._evaluate(
                run.engine, run.model, reports, latency, window, run.hand_weights_sq, cands, loss_mode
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
        n_global = len(CLARINET_GLOBAL_KEYS)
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
        """Automatically select the window with highest multi-key & break-crossing diversity."""
        num_steps = size(report.actions_sent, '[t] a')
        win_len = min(self.window_steps, max(4, num_steps - 2))
        if num_steps <= win_len + 4:
            return 2, num_steps

        q_on = report.key_q >= KEY_SEAL_THRESH
        best_score = -1.
        best_start = 2
        stride = max(10, win_len // 8)
        for s in range(2, num_steps - win_len + 1, stride):
            e = s + win_len
            rates = q_on[s:e].float().mean(dim = 0)
            # Reward hitting as many distinct keys (including A_KEY, L4_CS, R4_EB, R4_LOW) + transition variance
            n_distinct = (rates > 0.02).float().sum().item()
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

        model = build_clarinet_model()
        sb = self.search_bounds
        run = ClarinetSysIDRun(
            engine = BatchedEngine(model, nworld = self.n_candidates),
            model = model,
            hand_weights_sq = self._hand_weights_sq(prioritize_gravity_sag),
            lo = tensor([sb[k][0] for k in CLARINET_GLOBAL_KEYS] + [sb['finger_bias'][0]] * N_FINGERS_TOTAL, dtype = torch.float64),
            hi = tensor([sb[k][1] for k in CLARINET_GLOBAL_KEYS] + [sb['finger_bias'][1]] * N_FINGERS_TOTAL, dtype = torch.float64),
            min_std = tensor([*self.global_min_std, *([self.finger_min_std] * N_FINGERS_TOTAL)], dtype = torch.float64),
            num_elites = max(self.min_elites, int(round(self.n_candidates * self.elite_frac))),
            gen = make_generator(seed)
        )

        n_global = len(CLARINET_GLOBAL_KEYS)
        cur_vec = tensor([getattr(prior_params, k) for k in CLARINET_GLOBAL_KEYS] + list(prior_params.finger_bias), dtype = torch.float64)
        base_std = tensor(
            [*self.global_init_std, *([self.finger_init_std] * N_FINGERS_TOTAL)],
            dtype = torch.float64
        ) * init_scale

        dims = arange(n_global + N_FINGERS_TOTAL)
        mask_hand = (dims >= 6) & (dims < n_global)
        mask_cl = dims < 6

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
            run, cur_vec, base_std, mask_cl, 'clarinet', max(self.n_generations, len(loss_a1)),
            use_reports, best_latency, full_win
        )
        cur_vec, loss_c = self._cem_stage(
            run, cur_vec, base_std * self.joint_std_scale, mask_hand | mask_cl, 'joint', self.refit_gens,
            use_reports, best_latency, full_win
        )

        if identify_finger_bias:
            cur_vec, loss_fb = self._finger_cem(
                run, cur_vec, self.finger_refine_std * init_scale, self.finger_refine_gens, use_reports, best_latency, full_win
            )
            loss_a2.extend(loss_fb)

        identified = ClarinetPhysicsParams(
            **{key: cur_vec[idx].item() for idx, key in enumerate(CLARINET_GLOBAL_KEYS)},
            action_latency = best_latency,
            finger_bias = tuple(cur_vec[n_global:].tolist()),
            obs_noise_std = prior_params.obs_noise_std
        )
        elapsed = time.perf_counter() - t0

        if verbose:
            a2_tag = f' A2:{loss_a2[0]:.5f}->{loss_a2[-1]:.5f}' if loss_a2 else ''
            print(
                f'  [ClarinetSysID] {elapsed:.1f}s | lat={best_latency} | '
                f'A1:{loss_a1[0]:.4f}->{loss_a1[-1]:.4f}{a2_tag} B:{loss_b[0]:.4f}->{loss_b[-1]:.4f} C:{loss_c[-1]:.4f}\n'
                f'      dx={identified.clarinet_dx * 1000.:+.2f}mm dy={identified.clarinet_dy * 1000.:+.2f}mm '
                f'dz={identified.clarinet_dz * 1000.:+.2f}mm yaw={identified.clarinet_yaw:+.3f} | '
                f'k_stiff={identified.key_stiffness_scale:.2f} w_kp={identified.wrist_kp_scale:.2f} '
                f'f_kp={identified.finger_kp_scale:.2f} h_damp={identified.hand_damping_scale:.2f}',
                flush = True
            )

        return identified, dict(elapsed_s = elapsed, loss_a1 = loss_a1, loss_a2 = loss_a2, loss_b = loss_b, loss_c = loss_c)

def build_clarinet_failure_digest(
    round_idx,
    report,
    signal_evals,
    events,
    key_pos_world,
    current_params,
    gap,
    tail_steps = 3
):
    """Build typed FailureDigest JSON for pydantic-ai RealToSimAgent (reusing core agent unchanged)."""
    score = report.score_eval
    num_steps = size(report.key_q, '[t] k')

    missed_samples = []
    for idx in score.missed_event_indices:
        if 0 <= idx < len(events):
            ev = events[idx]
            end_win = min(num_steps, ev.start_step + ev.hold_steps + tail_steps)
            active_k = [k for k, v in enumerate(ev.key_mask) if v]
            if active_k and ev.start_step < end_win:
                # Weakest key in the chord is the acoustic bottleneck (leaky hole)
                win_peaks = report.key_q[ev.start_step : end_win, active_k].max(dim = 0).values
                eff_resp = float(win_peaks.min().item()) * 12.
                worst_k = active_k[int(win_peaks.argmin().item())]
                hand_lbl = 'LH' if worst_k in LH_KEY_IDXS else 'RH'
                f_idx = KEY_EFFECTOR_MAP[worst_k][1]
            else:
                eff_resp = 0.
                hand_lbl = 'LH'
                f_idx = ev.finger_hint
            missed_samples.append(MissedEvent(
                event_idx = idx,
                hand = hand_lbl,
                target_name = f'{ev.note_name}({ev.register[:4]})',
                finger_idx = max(0, min(N_FINGERS - 1, f_idx)),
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
        c_idx = max(0, min(N_CLARINET_NOTES - 1, contact_idx))
        extra_samples.append(ExtraContact(
            nearest_event_idx = nearest_idx,
            hand = 'LH',
            target_name = target.note_name,
            contact_name = CLARINET_NOTE_NAMES[c_idx],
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
        sim_vs_real_key_rmse_mrad = round(gap['key_rmse'] * 1000., 3),
        current_params_summary = dict(
            clarinet_dx_mm = round(p.clarinet_dx * 1000., 2),
            clarinet_dy_mm = round(p.clarinet_dy * 1000., 2),
            clarinet_dz_mm = round(p.clarinet_dz * 1000., 2),
            clarinet_yaw_rad = round(p.clarinet_yaw, 4),
            key_stiffness_scale = round(p.key_stiffness_scale, 3),
            wrist_kp_scale = round(p.wrist_kp_scale, 3),
            finger_kp_scale = round(p.finger_kp_scale, 3),
            hand_damping_scale = round(p.hand_damping_scale, 3),
            action_latency = p.action_latency
        ),
        missed_samples = missed_samples,
        extra_samples = extra_samples
    )

def apply_clarinet_proposal_to_edits(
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
        x_clamp = (0., 0.), y_clamp = (0., 0.), z_clamp = z_clamp, weight_clamp = weight_clamp
    )

# bimanual clarinet schedule, BC, Metal GPU PPO trainer & sim evaluation

class ClarinetSimEvalResult(NamedTuple):
    qpos: Tensor
    key_q: Tensor
    phys_state: dict[str, Tensor]
    score_eval: ScoreEval
    renders: dict[str, np.ndarray]

def _pack_clarinet_state(qpos, qvel):
    return cat((qpos[:, CLARINET_HAND_DOF_START:], qvel[:, CLARINET_HAND_DOF_START:], qpos[:, :N_CLARINET_KEYS]), dim = -1)

def _transform_clarinet_targets(base_pts, world_params):
    return transform_frame_points(
        base_pts, world_params['clarinet_dx'], world_params['clarinet_dy'],
        world_params['clarinet_dz'], world_params['clarinet_yaw'], origin = CLARINET_FRAME_POS
    )

def pack_clarinet_sim_context(world_params, pos_scale = 100., yaw_scale = 25., lat_scale = 0.5, bias_scale = 15.):
    global_ctx = stack((
        world_params['clarinet_dx'] * pos_scale,
        world_params['clarinet_dy'] * pos_scale,
        world_params['clarinet_dz'] * pos_scale,
        world_params['clarinet_yaw'] * yaw_scale,
        world_params['key_stiffness_scale'] - 1.,
        world_params['key_damping_scale'] - 1.,
        world_params['wrist_kp_scale'] - 1.,
        world_params['finger_kp_scale'] - 1.,
        world_params['hand_damping_scale'] - 1.,
        world_params['latency'].float() * lat_scale
    ), dim = -1)
    return cat((global_ctx, world_params['finger_bias'] * bias_scale), dim = -1)

class ClarinetRewardWeights:
    key_progress = 16.0                         # smooth monotonic per-key depth progress toward airtight seal
    key_min_progress = 8.0                      # bottleneck weakest target key in chord (pulls stragglers over 3mm)
    key_seal = 12.0                             # per-key binary seal bonus
    chord_exact = 24.0                          # coupled all-keys-exact + zero-open-leak bimanual chord harmony bonus
    open_clear = 18.0                           # keep non-target keys cleanly lifted (zero accidental grazes)
    leak_squeak = 14.0                          # strong anti-squeak penalty for open keys hovering in half-hole band
    reach_dense = 6.0                           # dense fingertip-to-key reach gradient (eliminates contact cliff)
    overpress = 5.0                             # keep pads cleanly in 4.2-6.5mm sweet spot without starving multi-key seals
    smooth = 0.04

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

class ClarinetSchedule(Module):
    pre_offset = 3
    time_norm = 14.
    obs_q_scale = 1.2
    obs_dq_scale = 4.5
    obs_key_scale = 140.                        # maps 0..0.009 m key pad travel into 0..1.26
    obs_q_clip = (-2., 2.)
    obs_key_clip = (-0.5, 2.)
    target_key_depth = 0.0048
    overpress_depth = KEY_OVERPRESS_THRESH
    # Residual authority on top of retargeted human prior: wide enough to absorb +/- 4mm pose & +/- 0.06 rad finger bias
    residual_scale_1h = (0.016, 0.016, 0.016, 0.08, 0.16, 0.14, 0.10, 0.10, 0.16, 0.34, 0.34, 0.34, 0.34, 0.34)

    def __init__(
        self,
        events,
        key_pos_world,
        a_retarget,
        breath_env,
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
        self.weights = default(weights, ClarinetRewardWeights())

        self.key_pos_world = to_tensor(key_pos_world)
        self.a_retarget_t = to_tensor(a_retarget)
        self.breath_env_t = pad_or_truncate_at_dim(to_tensor(breath_env), total_steps, dim = 0)

        sched_tensors = self._build_schedule_tensors(events, self.breath_env_t, total_steps, self.time_norm)
        act_norm = clarinet_act_to_norm(self.a_retarget_t)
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

        layout = clarinet_layout()
        buffers = dict(
            a_retarget = self.a_retarget_t,
            a_ret_now = ret_now,
            a_ret_d1 = ret_d1,
            a_ret_d2 = ret_d2,
            key_strike_world = layout['key_strike_world'],
            act_low = CLARINET_ACT_LOW,
            act_high = CLARINET_ACT_HIGH,
            act_mid = CLARINET_ACT_MID,
            act_half = CLARINET_ACT_HALF,
            res_scale = cat((tensor(self.residual_scale_1h), tensor(self.residual_scale_1h))),
            eff_hand = tensor([h for h, _ in KEY_EFFECTOR_MAP], dtype = torch.long),
            eff_finger = tensor([f for _, f in KEY_EFFECTOR_MAP], dtype = torch.long),
            **sched_tensors
        )
        for name, buf in buffers.items():
            self.register_buffer(name, buf)

    @staticmethod
    def _build_schedule_tensors(events, breath_env, total_steps, time_norm):
        cur_chord = zeros((total_steps, N_CLARINET_KEYS))
        next_chord = zeros((total_steps, N_CLARINET_KEYS))
        cur_note = zeros(total_steps, dtype = torch.long)
        event_id = zeros(total_steps, dtype = torch.long)
        is_active = zeros(total_steps)
        note_phase = zeros(total_steps)
        time_to_next = ones(total_steps)

        if events:
            first_ev = events[0]
            c0 = tensor(first_ev.key_mask, dtype = torch.float32)
            c1 = tensor(events[min(1, len(events) - 1)].key_mask, dtype = torch.float32)
            cur_chord[:] = c0
            next_chord[:] = c1
            cur_note[:] = first_ev.note_idx

            for idx, ev in enumerate(events):
                nxt = events[min(idx + 1, len(events) - 1)]
                start, end = ev.start_step, min(total_steps, ev.end_step)
                if start >= end:
                    continue
                press_end = min(end, start + ev.hold_steps)
                c_cur = tensor(ev.key_mask, dtype = torch.float32)
                c_nxt = tensor(nxt.key_mask, dtype = torch.float32)

                # After a rest, pre-target up to 5 silent steps ahead so fingers settle before breath begins;
                # during legato transitions, keep previous note's chord intact until exact note onset
                prev_end = (events[idx - 1].start_step + events[idx - 1].hold_steps) if idx > 0 else 0
                if idx == 0 or (start - prev_end) >= 6:
                    lo = max(prev_end + 1 if idx > 0 else 0, start - 5)
                else:
                    lo = start
                event_id[lo:end] = idx
                cur_note[lo:end] = ev.note_idx
                cur_chord[lo:end] = c_cur
                next_chord[start:end] = c_nxt
                is_active[start:press_end] = 1.
                note_phase[start:press_end] = arange(press_end - start, dtype = torch.float32) / max(1, press_end - start)
                if press_end < end:
                    note_phase[press_end:end] = arange(end - press_end, dtype = torch.float32) / max(1, end - press_end)
                rem = nxt.start_step - arange(start, end, dtype = torch.float32)
                time_to_next[start:end] = (rem / time_norm).clamp(0., 1.)

            pre_end = min(total_steps, first_ev.start_step)
            if pre_end > 0:
                time_to_next[:pre_end] = ((first_ev.start_step - arange(pre_end, dtype = torch.float32)) / time_norm).clamp(0., 1.)

            last_ev = events[-1]
            tail = min(total_steps, last_ev.end_step)
            event_id[tail:] = len(events) - 1
            cur_note[tail:] = last_ev.note_idx
            cur_chord[tail:] = tensor(last_ev.key_mask, dtype = torch.float32)
            next_chord[tail:] = tensor(last_ev.key_mask, dtype = torch.float32)

        return dict(
            cur_chord = cur_chord,
            next_chord = next_chord,
            cur_note = cur_note,
            event_id = event_id,
            is_active = is_active,
            note_phase = note_phase,
            time_to_next = time_to_next,
            breath = breath_env
        )

    def decode_action(self, step_idx, action_norm):
        if not self.use_human_prior:
            return (self.act_mid + self.act_half * action_norm).clamp(self.act_low, self.act_high)
        base = self.a_retarget[step_idx.clamp(0, self.total_steps - 1)]
        return (base + self.res_scale * action_norm).clamp(self.act_low, self.act_high)

    @property
    def supermimic_spec(self):
        return dict(
            dim_state = CLARINET_DIM_STATE,
            dim_action = N_ACT,
            dim_sim_context = DIM_SIM_CONTEXT,
            num_contacts = N_CLARINET_KEYS,
            contact_thresh = KEY_SEAL_THRESH
        )

    def build_obs(self, step_idx, state, prev_act):
        step_c = step_idx.clamp(0, self.total_steps - 1)
        q_hand, dq_hand, key_q = state.split((N_HAND_DOFS, N_HAND_DOFS, N_CLARINET_KEYS), dim = -1)
        phase_feat = stack((
            self.is_active[step_c],
            self.note_phase[step_c],
            self.time_to_next[step_c],
            self.breath[step_c]
        ), dim = -1)

        return cat((
            (q_hand * self.obs_q_scale).clamp(*self.obs_q_clip),
            (dq_hand / self.obs_dq_scale).clamp(*self.obs_q_clip),
            ((prev_act - self.act_mid) / self.act_half).clamp(-1., 1.),
            (key_q * self.obs_key_scale).clamp(*self.obs_key_clip),
            self.cur_chord[step_c],
            self.next_chord[step_c],
            phase_feat,
            self.a_ret_now[step_c],
            self.a_ret_d1[step_c],
            self.a_ret_d2[step_c]
        ), dim = -1)

    def compute_reward(
        self,
        step_idx,
        next_state,
        world_key_strikes,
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
        q_hand, _, key_q = next_state.split((N_HAND_DOFS, N_HAND_DOFS, N_CLARINET_KEYS), dim = -1)

        ev_ids = self.event_id[step_c]
        active = self.is_active[step_c]
        chord = self.cur_chord[step_c]                  # (B, 12) binary desired seal chord
        open_mask = 1. - chord

        hit_boost = edit_tensors['hit_boost'][ev_ids]
        extra_boost = edit_tensors['extra_boost'][ev_ids]
        tgt_depth = rearrange(edit_tensors['target_ang'][ev_ids].clamp(0.0040, 0.0062), 'b -> b 1')

        n_on = chord.sum(dim = -1).clamp(min = 1.)

        # 1. Strictly monotonic per-key depth progress, bottleneck weakest key & binary airtight seal on target chord keys
        per_key_prog = (key_q / tgt_depth).clamp(0., 1.)
        prog = (per_key_prog * chord).sum(dim = -1) / n_on
        min_prog = where(chord > 0.5, per_key_prog, torch.ones_like(per_key_prog)).min(dim = -1).values
        sealed = soft_step(key_q - KEY_SEAL_THRESH, 1800., differentiable)
        seal_frac = (sealed * chord).sum(dim = -1) / n_on

        # 2. Clean open-key clearance & open-key half-hole leak penalty (exact-zero below threshold -> zero BPTT phantom tail)
        open_deflect = ((key_q - 0.0007).clamp(min = 0.) * open_mask)
        open_graze = (
            ((key_q - 0.0010) / (KEY_SEAL_THRESH - 0.0010)).clamp(0., 1.)
            if differentiable else sealed
        )
        open_pen = extra_boost * w.open_clear * (
            180. * open_deflect.sum(dim = -1) + 0.85 * (open_graze * open_mask).sum(dim = -1)
        )

        if differentiable:
            all_target_sealed = (1. - chord + chord * sealed).prod(dim = -1)
            open_leak_ind = ((key_q - 0.0009) / (KEY_LEAK_LO - 0.0009 + 0.0006)).clamp(0., 1.)
            all_open_clean = (1. - open_mask + open_mask * (1. - open_leak_ind)).prod(dim = -1)
            in_leak_open = open_leak_ind * (1. - sealed) * open_mask
        else:
            all_target_sealed = ((sealed >= 0.5) | (chord < 0.5)).all(dim = -1).float()
            all_open_clean = ((key_q < KEY_LEAK_LO) | (chord > 0.5)).all(dim = -1).float()
            in_leak_open = ((key_q >= KEY_LEAK_LO) & (key_q < KEY_SEAL_THRESH)).float() * open_mask

        leak_pen = extra_boost * w.leak_squeak * (in_leak_open.sum(dim = -1) / 2.0)

        # 3. Coupled exact bimanual chord harmony bonus (EVERY required key sealed + EVERY open key clean)
        exact_chord = all_target_sealed * all_open_clean
        harmony = active * hit_boost * w.chord_exact * exact_chord

        # 4. Dense fingertip-to-target-key reach shaping (smooth gradient across pose/bias perturbations)
        tips = kin(q_hand)                              # (B, 2, 5, 3)
        eff_tips = tips[:, self.eff_hand, self.eff_finger]  # (B, 12, 3)
        tip_dist = safe_norm(eff_tips - world_key_strikes)
        reach = (torch.exp(-tip_dist / 0.018) * chord).sum(dim = -1) / n_on

        # 5. Overpress & smoothness penalties
        over_pen = w.overpress * ((key_q - self.overpress_depth).clamp(min = 0.) * 250.).sum(dim = -1)
        use_prior_pen = self.use_human_prior and prior_weight > 0.
        reward_prior = (-prior_weight * action_norm.square().mean(dim = 1)) if use_prior_pen else 0.
        reward_smooth = -w.smooth * ((action_cmd - prev_act) / self.act_half).square().mean(dim = 1)

        reward = (
            (0.25 + 0.75 * active) * hit_boost * (w.key_progress * prog + w.key_min_progress * min_prog + w.key_seal * seal_frac)
            + w.reach_dense * reach
            + harmony
            + reward_prior
            + reward_smooth
            - open_pen
            - leak_pen
            - over_pen
        )
        if differentiable:
            return reward, 0., 0., 0.
        hit_cnt = (active * exact_chord).sum().item()
        act_cnt = active.sum().item()
        err_cnt = (active * (1. - exact_chord)).sum().item()
        return reward, hit_cnt, act_cnt, err_cnt

    def build_critic_obs(self, step_idx, state, prev_act, world_params, world_key_strikes, kin, obs = None, sim_ctx = None):
        """Asymmetric privileged critic obs: base obs + 20-D sim_ctx + 12-D key sealing margin error."""
        base_obs = obs if exists(obs) else self.build_obs(step_idx, state, prev_act)
        step_c = step_idx.clamp(0, self.total_steps - 1)
        ctx = sim_ctx if exists(sim_ctx) else pack_clarinet_sim_context(world_params)
        key_q = state[:, 2 * N_HAND_DOFS:]
        tgt_q = self.cur_chord[step_c] * self.target_key_depth
        key_err = ((key_q - tgt_q) * 250.).clamp(-4., 4.)
        return cat((base_obs, ctx, key_err), dim = -1)

    def build_env_tokens(self, step_idx, state):
        """Deployable local clarinet key tokens (B, 12, 8) for BipartiteContactHead."""
        step_c = step_idx.clamp(0, self.total_steps - 1)
        key_q = state[:, 2 * N_HAND_DOFS:]
        b = step_c.shape[0]
        dev = state.device
        key_ids = arange(N_CLARINET_KEYS, device = dev, dtype = torch.float32) / max(1, N_CLARINET_KEYS - 1)
        is_rh = (arange(N_CLARINET_KEYS, device = dev) >= 7).float()
        is_spat = tensor([float(r[7]) for r in CLARINET_KEY_LAYOUT], device = dev)

        return stack((
            repeat(key_ids, 'k -> b k', b = b),
            repeat(is_rh, 'k -> b k', b = b),
            repeat(is_spat, 'k -> b k', b = b),
            (key_q * self.obs_key_scale).clamp(*self.obs_key_clip),
            self.cur_chord[step_c],
            self.next_chord[step_c],
            repeat(self.is_active[step_c], 'b -> b k', k = N_CLARINET_KEYS),
            repeat(self.breath[step_c], 'b -> b k', k = N_CLARINET_KEYS)
        ), dim = -1)

    def extract_bipartite_contacts(self, step_idx, state):
        """Privileged physical contacts: emb (W, 9) [lh_th, lh_f1..4, rh_f1..4], env (W, 12), pairs (W, 9, 12)."""
        key_q = state[:, 2 * N_HAND_DOFS:]
        w = key_q.shape[0]
        sealed = (key_q >= KEY_SEAL_THRESH).float()     # (W, 12)
        env_c = sealed

        # Map 12 keys to their 9 responsible effectors: LH(0,1,2,3,4) -> 0..4, RH(1,2,3,4) -> 5..8
        k_to_emb = (0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 8)
        pair_c = zeros((w, 9, N_CLARINET_KEYS), device = key_q.device)
        for k_i, e_i in enumerate(k_to_emb):
            pair_c[:, e_i, k_i] = sealed[:, k_i]
        emb_c = (pair_c.sum(dim = -1) > 0.5).float()
        return emb_c, env_c, pair_c

def train_clarinet_bc(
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
    model = build_clarinet_model()
    extract_fn = (lambda s_idx, st: sched.extract_bipartite_contacts(s_idx, st)) if policy.use_contact_plan else None
    return train_bimanual_bc(
        policy, sched, model,
        hand_dof_start = CLARINET_HAND_DOF_START, n_env_dofs = N_CLARINET_KEYS,
        act_low = CLARINET_ACT_LOW, act_high = CLARINET_ACT_HIGH,
        synergy_fn = synergy_2h_to_ctrl_40, act_to_norm_fn = clarinet_act_to_norm,
        vision_fovy = CLARINET_VISION_FOVY,
        extract_bipartite_fn = extract_fn,
        epochs = epochs, planner_epochs = planner_epochs, lr = lr,
        num_worlds = num_worlds, batch_size = batch_size,
        init_q_noise = init_q_noise, act_noise = act_noise, seed = seed
    )

def evaluate_clarinet_in_sim(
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
    model = build_clarinet_model(params = params)
    trace = rollout_clarinet(model, params, policy.make_deploy_fn(sched), sched.event_init_a[0], sched.total_steps)
    renders = {
        cam: render_shadow_frames(
            model, trace.qpos, camera = cam,
            width = render_width, height = render_height, stride = render_stride, max_steps = render_max_steps
        )
        for cam in render_cameras
    }
    score, phys_state = evaluate_clarinet_performance(
        trace.qpos, default(gt_events, sched.events), sched.breath_env_t, clarinet_params = params
    )
    return ClarinetSimEvalResult(trace.qpos, trace.key_q, phys_state, score, renders)

class ClarinetPPOTrainer(BasePPOTrainer):
    """Parallel Metal GPU PPO trainer for Bimanual Shadow Hands Clarinet."""
    lr = 5.0e-4
    ppo_epochs = 4
    prior_weight = 0.02
    ent_coef = 0.00010
    log_prefix = 'ClarinetRL'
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
        model = build_clarinet_model()
        self._setup_rl(
            policy = policy, sched = sched, sim_center = sim_center, dr = dr,
            model = model, kin = ClarinetKinematics(model),
            scratch_pose_2h = cat((CLARINET_NEUTRAL_LH, CLARINET_NEUTRAL_RH)),
            contact_spec = CLARINET_CONTACT_SPEC, critic_obs_dim = CLARINET_CRITIC_OBS_DIM,
            vision_fovy = CLARINET_VISION_FOVY, edits = edits,
            default_target_ang = sched.target_key_depth, init_log_std = init_log_std,
            supermimic_cotrainer = supermimic_cotrainer, contact_head = contact_head, seed = seed
        )

    def _sample_world_params(self):
        world_params = sample_clarinet_world_params(self.sim_center, self.dr, self.nworld, gen = self.gen)
        apply_clarinet_world_params_to_engine(self.engine, self.model, world_params)
        return world_params

    def _eval_in_sim(self):
        return evaluate_clarinet_in_sim(self.policy, self.sched, self.sim_center)

    def collect_rollout(self, world_params):
        w = self.nworld
        horizon = self.horizon
        total_steps = self.sched.total_steps
        dev = self.policy.device
        world_strikes = _transform_clarinet_targets(self.sched.key_strike_world, world_params)
        finger_bias = world_params['finger_bias']
        latency = world_params['latency']
        record_wm = exists(self.cotrainer)
        sim_ctx = pack_clarinet_sim_context(world_params) if (self.asymmetric_critic or record_wm) else None

        chosen = torch.multinomial(self.event_probs, w, replacement = True, generator = self.gen)
        step_cur = self.sched.event_start_steps[chosen].clamp(max = max(0, total_steps - horizon - 1))

        if self.sched.use_human_prior:
            base_init = self.sched.event_init_a[chosen]
            init_noise = self.prior_init_noise
        else:
            base_init = repeat(self.scratch_pose_2h, 'a -> w a', w = w)
            init_noise = self.scratch_init_noise

        a0 = (base_init + torch.randn((w, N_ACT), generator = self.gen) * init_noise).clamp(CLARINET_ACT_LOW, CLARINET_ACT_HIGH)
        q0 = zeros((w, self.model.nq))
        q0[:, CLARINET_HAND_DOF_START:] = synergy_2h_to_ctrl_40(a0)
        self.engine.set_state(to_numpy(q0), to_numpy(zeros((w, self.model.nv))))

        delay_buf = ActionDelayBuffer(a0, latency)
        prev_act = a0.clone()
        steps_buf, wm_buf = [], []
        critic_obs_buf, vis_buf, env_buf, plan_buf = [], [], [], []
        emb_c_buf, env_c_buf, pair_c_buf = [], [], []
        hit_steps = active_steps = err_steps = 0.
        record_bipartite = exists(self.contact_head) or self.policy.use_contact_plan
        record_vis = exists(self.vis_rig)
        init_emb = init_env = None

        with temp_eval(self.policy), torch.no_grad():
            state = _pack_clarinet_state(*(to_tensor(arr) for arr in self.engine.get_state()))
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
                        step_cur, state, prev_act, world_params, world_strikes, self.kin,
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
                ctrl = synergy_2h_to_ctrl_40(delayed_act, finger_bias_10 = finger_bias)
                self.engine.step(ctrl = to_engine_ctrl(ctrl), substeps = SUBSTEPS)
                next_state = _pack_clarinet_state(*(to_tensor(arr) for arr in self.engine.get_state()))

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
                    step_cur, next_state, world_strikes, self.kin, act_cmd, prev_act,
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
                    step_cur, state, prev_act, world_params, world_strikes, self.kin,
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
                sim_ctx = sim_ctx, world_targets = (world_strikes,), latency = latency
            )
        return batch, wm_rollout, hit_steps / max(1., active_steps), err_steps / max(1., active_steps)

def train_clarinet_ppo(policy, sched, sim_center, dr, iters = 65, **kwargs):
    return ClarinetPPOTrainer(policy, sched, sim_center, dr, **kwargs).train(iters = iters)
