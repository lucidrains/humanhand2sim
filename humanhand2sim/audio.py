from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import NamedTuple
from dataclasses import dataclass

# pytorch

import torch
from torch import Tensor, arange, full, linspace, stack, tensor, where, zeros
import torch.nn.functional as F

# einops, einx & tensor utilities

import einx
from einops import einsum, rearrange
from torch_einops_utils import (
    pad_left_at_dim,
    pad_or_truncate_at_dim,
    shift_right,
    z_score
)
from torch_einops_utils.shape import size

# audio & vision

import cv2
import librosa
import numpy as np

# humanhand2sim core

from humanhand2sim.humanhand2sim import (
    CTRL_DT,
    IS_BLACK,
    MIDDLE_C_KEY_IDX,
    MIDI_START,
    N_KEYS,
    NOTE_NAMES,
    WHITE_PCS,
    NoteEvent,
    SignalEval,
    SignalExtractor,
    SignalJudge,
    apply_overrides,
    default,
    exists,
    extract_key_presses,
    find_local_peaks_1d,
    frame_cosine,
    gaussian_smooth_1d,
    load_video_frames,
    match_onsets,
    median_filter_1d,
    piano_layout,
    run_human2sim,
    run_quiet,
    to_numpy,
    to_tensor
)

# domain constants

DEFAULT_SAMPLE_RATE = 22050
MIDI_MIDDLE_C = 60
MIDI_A4 = 69
A4_HZ = 440.

PIANO_88_MIDI = (21, 109)
PIANO_88_WHITES = 52
CQT_EXTRACT_MIDI_BASE = 36
CQT_EXTRACT_BINS = 49
CQT_KEY_OFFSET = MIDI_START - CQT_EXTRACT_MIDI_BASE

PIANOVAM_VIDEO_URL = (
    'https://huggingface.co/datasets/PianoVAM/PianoVAM_v1/resolve/main/'
    'Video/2024-09-04_21-44-42.mp4'
)
PIANOVAM_AUDIO_URL = (
    'https://huggingface.co/datasets/PianoVAM/PianoVAM_v1/resolve/main/'
    'Audio/2024-09-04_21-44-42.wav'
)

class PianoEnvelope(NamedTuple):
    min_hold: float
    tail_s: float
    tau_attack: float
    tau_decay: float
    tau_release: float

@dataclass(frozen = True)
class HandBand:
    bin_lo: int
    bin_hi: int
    key_off: int
    harm_lo: int
    harm_hi: int
    h12_flux: float
    h19_flux: float
    h12_rise: float
    h19_rise: float
    flux_sigma: float
    med_win: int
    pct: float
    pct_scale: float
    thr_min: float
    min_peak_gap: int
    rise_pre: float
    lap_margin: float
    sigma_mult: float
    min_repeat_gap: int

RH_BAND = HandBand(
    bin_lo = 24, bin_hi = 41, key_off = 20, harm_lo = 0, harm_hi = 24,
    h12_flux = 0.85, h19_flux = 0.55, h12_rise = 0.92, h19_rise = 0.60,
    flux_sigma = 0.55, med_win = 51, pct = 0.78, pct_scale = 0.95, thr_min = 1.10,
    min_peak_gap = 8, rise_pre = 0.70, lap_margin = 24., sigma_mult = 1.00, min_repeat_gap = 11
)

LH_BAND = HandBand(
    bin_lo = 4, bin_hi = 24, key_off = 0, harm_lo = 4, harm_hi = 49,
    h12_flux = 0.55, h19_flux = 0.00, h12_rise = 0.65, h19_rise = 0.00,
    flux_sigma = 0.60, med_win = 61, pct = 0.82, pct_scale = 0.90, thr_min = 1.05,
    min_peak_gap = 9, rise_pre = 0.72, lap_margin = 16., sigma_mult = 1.15, min_repeat_gap = 12
)

@dataclass
class KeyboardCalib:
    x_a0: float
    x_c8: float
    y_black_top: float
    y_black_bot: float
    y_white_bot: float
    key_u_px: Tensor
    key_v_px: Tensor
    ncc_score: float
    crop_box: tuple[int, int, int, int]

# pitch & wav helpers

def midi_to_hz(midi):
    return A4_HZ * (2. ** ((midi - MIDI_A4) / 12.))

def hz_to_midi(hz):
    return MIDI_A4 + 12. * math.log2(max(1., float(hz)) / A4_HZ)

def _pad_edge_or_trim(matrix, total_steps):
    cur_steps = size(matrix, 'k [t]')
    if cur_steps >= total_steps:
        return matrix[:, :total_steps]
    padded = F.pad(rearrange(matrix, 'k t -> 1 k t'), (0, total_steps - cur_steps), mode = 'replicate')
    return rearrange(padded, '1 k t -> k t')

def _peak_norm(signal, gain = 0.82, eps = 1e-6):
    peak = signal.abs().max().item()
    return signal / peak * gain if peak > eps else signal

def write_wav(audio, out_path, sample_rate = DEFAULT_SAMPLE_RATE, pcm_scale = 32767., sample_width = 2):
    path = Path(out_path)
    path.parent.mkdir(parents = True, exist_ok = True)
    audio_t = to_tensor(audio)
    pcm = to_numpy((audio_t.clamp(-1., 1.) * pcm_scale).to(torch.int16))

    with wave.open(str(path), 'wb') as wav_file:
        wav_file.setnchannels(1 if audio_t.ndim == 1 else audio_t.shape[-1])
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return path

def save_stereo_comparison_wav(audio_human, audio_robot, out_path, sample_rate = DEFAULT_SAMPLE_RATE, peak_gain = 0.82):
    human = to_tensor(audio_human, dtype = torch.float64)
    robot = to_tensor(audio_robot, dtype = torch.float64)
    length = min(len(human), len(robot))
    stereo = stack((_peak_norm(human[:length], gain = peak_gain), _peak_norm(robot[:length], gain = peak_gain)), dim = -1)
    return write_wav(stereo, out_path, sample_rate = sample_rate)

class PianoSynthesizer:
    """Physics-driven grand piano synthesizer with hammer-escapement strike velocity."""
    sample_rate = DEFAULT_SAMPLE_RATE
    ctrl_dt = CTRL_DT
    bass_envelope = PianoEnvelope(0.18, 0.55, 0.007, 0.85, 0.14)
    treble_envelope = PianoEnvelope(0.12, 0.36, 0.005, 0.62, 0.09)
    bass_partials = ((2, 0.34, 0.28), (3, 0.14, 0.14), (4, 0.06, 0.08))
    treble_partials = ((2, 0.40, 0.28), (3, 0.16, 0.14), (4, 0.06, 0.08))
    min_strike_vel = 0.25                   # rad/s minimum key velocity for hammer escapement
    strike_vel_ref = 5.50                   # rad/s fortissimo reference velocity
    strike_vel_gamma = 0.65
    vel_bounds = (0.20, 1.05)
    brightness_gamma = 0.45                 # harder strikes excite brighter upper partials
    bass_vel_scale = 0.82
    note_gain = 0.25
    norm_floor = 0.95
    norm_gain = 0.88
    eps = 1e-6

    def __init__(self, sample_rate = DEFAULT_SAMPLE_RATE, ctrl_dt = CTRL_DT, **overrides):
        self.sample_rate = sample_rate
        self.ctrl_dt = ctrl_dt
        apply_overrides(self, overrides)

    def _strike_velocity(self, angles, onset, key_idx):
        num_steps = size(angles, '[t] k')
        seg = angles[max(0, onset - 3) : min(num_steps - 1, onset + 1) + 1, key_idx]
        if len(seg) <= 1:
            return max(0., angles[onset, key_idx].item() / self.ctrl_dt)
        return max(0., (seg[1:] - seg[:-1]).max().item() / self.ctrl_dt)

    def synthesize(self, key_angles, midi_base = None, out_path = None):
        angles = to_tensor(key_angles)
        num_steps, num_keys = angles.shape
        base_midi = default(midi_base, MIDI_START if num_keys == N_KEYS else MIDI_MIDDLE_C)
        num_samples = int(round(num_steps * self.ctrl_dt * self.sample_rate))
        audio = zeros(num_samples, dtype = torch.float64)

        for onset, release, key_idx, _ in extract_key_presses(angles, min_strike_vel = self.min_strike_vel, ctrl_dt = self.ctrl_dt):
            dq_strike = self._strike_velocity(angles, onset, key_idx)
            if dq_strike < self.min_strike_vel:
                continue

            midi = base_midi + key_idx
            is_bass = midi < MIDI_MIDDLE_C
            env = self.bass_envelope if is_bass else self.treble_envelope

            start = int(round(onset * self.ctrl_dt * self.sample_rate))
            hold_s = max(env.min_hold, (release - onset + 1) * self.ctrl_dt)
            note_samples = min(int(round((hold_s + env.tail_s) * self.sample_rate)), num_samples - start)
            if note_samples <= 0:
                continue

            vel_frac = min(1., max(0., (dq_strike - self.min_strike_vel) / max(self.eps, self.strike_vel_ref - self.min_strike_vel)))
            vel_raw = self.vel_bounds[0] + (self.vel_bounds[1] - self.vel_bounds[0]) * (vel_frac ** self.strike_vel_gamma)
            vel = vel_raw * (self.bass_vel_scale if is_bass else 1.)

            times = arange(note_samples, dtype = torch.float64) / self.sample_rate
            release_env = where(times <= hold_s, torch.ones_like(times), torch.exp(-(times - hold_s) / env.tau_release))
            envelope = (1. - torch.exp(-times / env.tau_attack)) * torch.exp(-times / env.tau_decay) * release_env

            omega = 2. * math.pi * midi_to_hz(midi) * times
            partials = self.bass_partials if is_bass else self.treble_partials
            bright = max(0.15, vel_raw)
            overtones = sum(
                amp * (bright ** (self.brightness_gamma * (h - 1))) * (h * omega).sin() * torch.exp(-times / tau)
                for h, amp, tau in partials
            )
            audio[start : start + note_samples] += self.note_gain * vel * envelope * (omega.sin() + overtones)

        peak = audio.abs().max().item()
        if peak > self.eps:
            audio = (audio / max(peak, self.norm_floor) * self.norm_gain).clamp(-1., 1.)

        out = audio.float()
        if exists(out_path):
            write_wav(out, out_path, sample_rate = self.sample_rate)
        return out

    def __call__(self, key_angles, midi_base = None, out_path = None):
        return self.synthesize(key_angles, midi_base = midi_base, out_path = out_path)

def synthesize_piano_audio(
    key_angles,
    ctrl_dt = CTRL_DT,
    sample_rate = DEFAULT_SAMPLE_RATE,
    midi_base = None,
    out_path = None
):
    return PianoSynthesizer(sample_rate = sample_rate, ctrl_dt = ctrl_dt).synthesize(
        key_angles, midi_base = midi_base, out_path = out_path
    )

# general spectral, pitch & audio-reconstruction primitives

def extract_cqt(audio, sr, total_steps, midi_start, n_bins, bins_per_octave = 12, ctrl_dt = CTRL_DT, pad_mode = 'constant'):
    audio_np = to_numpy(to_tensor(audio))
    hop = int(round(sr * ctrl_dt))
    fmin = librosa.midi_to_hz(midi_start)
    raw = to_tensor(np.abs(librosa.cqt(audio_np, sr = sr, hop_length = hop, fmin = fmin, n_bins = n_bins, bins_per_octave = bins_per_octave)))
    return _pad_edge_or_trim(raw, total_steps) if pad_mode == 'edge' else pad_or_truncate_at_dim(raw, total_steps, dim = 1)

def extract_log_mel(audio, sr, total_steps, n_mels = 64, n_fft = 1024, log_gain = 12., ctrl_dt = CTRL_DT):
    audio_np = to_numpy(to_tensor(audio))
    hop = int(round(sr * ctrl_dt))
    mel = librosa.feature.melspectrogram(y = audio_np, sr = sr, n_fft = n_fft, hop_length = hop, n_mels = n_mels, power = 1.)
    return torch.log1p(log_gain * pad_or_truncate_at_dim(to_tensor(mel), total_steps, dim = 1))

def extract_microphone_f0(audio, sr, total_steps, midi_min, midi_max, ctrl_dt = CTRL_DT):
    """Extract frame-aligned monophonic pitch (Hz) & voiced mask purely from recorded audio."""
    audio_np = to_numpy(to_tensor(audio))
    hop = int(round(sr * ctrl_dt))
    f0_np, voiced_np, _ = librosa.pyin(
        audio_np,
        fmin = librosa.midi_to_hz(midi_min),
        fmax = librosa.midi_to_hz(midi_max),
        sr = sr, hop_length = hop, frame_length = 2048
    )
    f0 = pad_or_truncate_at_dim(to_tensor(np.nan_to_num(f0_np, nan = 0.)), total_steps, dim = 0)
    voiced = pad_or_truncate_at_dim(to_tensor(voiced_np.astype(np.float32)), total_steps, dim = 0) > 0.5
    return f0, voiced & (f0 > 0.)

class CQTTranscriber:
    """Configurable pure-audio CQT pitch & onset transcriber for pitched instruments (fretted, keyed, or fretless)."""
    fine_subbins = 3
    silence_thresh = 1e-4
    harmonic_weights = ((12, 0.50), (19, 0.24))
    attack_thresh = 0.36
    peak_thresh = 0.72
    min_gap = 5
    post_win = 5
    tail_margin = 3
    neighbor_ratio = 0.35
    check_intonation = False
    intonation_center_ratio = 0.82
    prune_overtone_shifts = ()
    overtone_fund_ratio = 0.45
    return_cents = False

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    def _thresh_for(self, spec, midi):
        return spec(midi) if callable(spec) else spec

    def transcribe(self, audio_robot, sr, total_steps, n_bins = N_KEYS, midi_base = MIDI_START):
        cqt_semi = extract_cqt(audio_robot, sr, total_steps, midi_base, n_bins)
        if cqt_semi.max().item() < self.silence_thresh:
            return ([], cqt_semi, 0.) if self.return_cents else ([], cqt_semi)

        fine_bins = (n_bins - 1) * self.fine_subbins + 1
        cqt_fine_all = extract_cqt(audio_robot, sr, total_steps, midi_base, fine_bins, bins_per_octave = 12 * self.fine_subbins)
        cqt_center = cqt_fine_all[::self.fine_subbins]

        cqt_clean = cqt_center.clone()
        for shift, weight in self.harmonic_weights:
            if shift < n_bins:
                cqt_clean[shift:] = (cqt_clean[shift:] - weight * cqt_center[:-shift]).clamp(min = 0.)

        prev_max = torch.maximum(cqt_clean[:, :-1], shift_right(cqt_clean, 1, dim = 1)[:, :-1])
        attack = pad_left_at_dim((cqt_clean[:, 1:] - prev_max).clamp(min = 0.), 1, dim = 1)

        raw_onsets = []
        for bin_idx in range(n_bins):
            midi = midi_base + bin_idx
            atk_thr = self._thresh_for(self.attack_thresh, midi)
            pk_thr = self._thresh_for(self.peak_thresh, midi)
            last_step = -self.min_gap - 1

            for step in find_local_peaks_1d(attack[bin_idx], atk_thr, lo = 1, hi = total_steps - self.tail_margin):
                if (step - last_step) < self.min_gap:
                    continue

                post_end = min(total_steps, step + self.post_win)
                post_peak = cqt_clean[bin_idx, step:post_end].max().item()
                if post_peak < pk_thr:
                    continue

                lo = max(0, step - 1)
                left_nbr = cqt_clean[bin_idx - 1, lo:post_end].max().item() if bin_idx > 0 else 0.
                right_nbr = cqt_clean[bin_idx + 1, lo:post_end].max().item() if bin_idx + 1 < n_bins else 0.
                if post_peak < self.neighbor_ratio * max(left_nbr, right_nbr):
                    continue

                cents = 0.
                if self.check_intonation:
                    f_idx = bin_idx * self.fine_subbins
                    f_lo = max(0, f_idx - 1)
                    f_hi = min(fine_bins, f_idx + 2)
                    sub_slice = cqt_fine_all[f_lo:f_hi, step:post_end].mean(dim = 1)
                    if sub_slice[f_idx - f_lo].item() < self.intonation_center_ratio * sub_slice.max().item():
                        continue
                    if 0 < f_idx < fine_bins - 1:
                        a, b, c = sub_slice[0].item(), sub_slice[1].item(), sub_slice[2].item()
                        denom = a - 2. * b + c
                        if denom < -1e-6:
                            delta = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
                            cents = abs(delta) * (100. / self.fine_subbins)

                raw_onsets.append((step, bin_idx, post_peak, cents))
                last_step = step

        prune_set = set(self.prune_overtone_shifts)
        onsets = []
        cents_errs = []
        for step, bin_idx, peak_val, cents in raw_onsets:
            if prune_set and any(
                abs(s2 - step) <= 1 and (bin_idx - n2) in prune_set and p2 >= self.overtone_fund_ratio * peak_val
                for s2, n2, p2, _ in raw_onsets
            ):
                continue
            onsets.append((step, bin_idx))
            cents_errs.append(cents)

        onsets = sorted(onsets)
        if self.return_cents:
            return onsets, cqt_semi, sum(cents_errs) / max(1, len(cents_errs))
        return onsets, cqt_semi

    def __call__(self, audio_robot, sr, total_steps, n_bins = N_KEYS, midi_base = MIDI_START):
        return self.transcribe(audio_robot, sr, total_steps, n_bins = n_bins, midi_base = midi_base)

class AudioReconstructionJudge(SignalJudge):
    """Instrument-agnostic pure-audio reconstruction SignalJudge (supports arbitrary audio or pitched instruments)."""
    modality = 'audio'
    cqt_log_gain = 12.
    mel_n_mels = 64
    active_quantile = 0.18
    chroma_norm_thresh = 0.2
    silence_thresh = 1e-4
    spectral_error_thresh = 0.72

    def __init__(
        self,
        audio_human_ref,
        sr = DEFAULT_SAMPLE_RATE,
        total_steps = None,
        *,
        cqt_real_ref = None,
        target_events = None,
        midi_base = MIDI_START,
        n_bins = None,
        chroma_octaves = 3,
        onset_tol_steps = 6,
        transcriber = None,
        synthesizer = None,
        audio_from_report = None,
        **overrides
    ):
        self.audio_human_ref = to_tensor(audio_human_ref)
        self.sr = sr
        self.midi_base = midi_base
        self.chroma_octaves = chroma_octaves
        self.onset_tol_steps = onset_tol_steps
        self.target_events = list(target_events) if exists(target_events) else None
        self.transcriber = transcriber
        self.synthesizer = synthesizer
        self.audio_from_report = audio_from_report
        apply_overrides(self, overrides)

        hop = int(round(sr * CTRL_DT))
        inferred_steps = max(1, int(round(len(self.audio_human_ref) / hop)))
        if exists(cqt_real_ref):
            self.cqt_ref = to_tensor(cqt_real_ref)
            self.n_bins, self.total_steps = self.cqt_ref.shape
        elif exists(n_bins):
            self.n_bins = n_bins
            self.total_steps = default(total_steps, inferred_steps)
            self.cqt_ref = extract_cqt(self.audio_human_ref, sr, self.total_steps, midi_base, n_bins)
        else:
            self.cqt_ref = None
            self.n_bins = 0
            self.total_steps = default(total_steps, inferred_steps)

        self.mel_ref = extract_log_mel(self.audio_human_ref, sr, self.total_steps, n_mels = self.mel_n_mels, log_gain = self.cqt_log_gain)

    def _chroma_similarity(self, robot_wav):
        if robot_wav.abs().max().item() <= self.silence_thresh or self.n_bins <= 0:
            return 0.
        chroma_kwargs = dict(
            sr = self.sr,
            hop_length = int(round(self.sr * CTRL_DT)),
            fmin = librosa.midi_to_hz(self.midi_base),
            n_octaves = self.chroma_octaves
        )
        chroma_human = to_tensor(librosa.feature.chroma_cqt(y = to_numpy(self.audio_human_ref), **chroma_kwargs))
        chroma_robot = to_tensor(librosa.feature.chroma_cqt(y = to_numpy(robot_wav), **chroma_kwargs))
        n = min(size(chroma_human, 'c [t]'), size(chroma_robot, 'c [t]'))
        chroma_active = chroma_human[:, :n].norm(dim = 0) > self.chroma_norm_thresh
        return frame_cosine(chroma_human[:, :n], chroma_robot[:, :n], chroma_active, dim = 0)

    def evaluate_audio(self, audio_robot):
        robot_wav = to_tensor(audio_robot)
        silent = robot_wav.abs().max().item() <= self.silence_thresh

        mel_robot = extract_log_mel(robot_wav, self.sr, self.total_steps, n_mels = self.mel_n_mels, log_gain = self.cqt_log_gain)
        mel_norm = self.mel_ref.norm(dim = 0)
        mel_active = mel_norm > torch.quantile(mel_norm, self.active_quantile)
        mel_sim = 0. if silent else frame_cosine(self.mel_ref, mel_robot, mel_active, dim = 0)

        artifacts = dict(audio_wav = robot_wav, mel_robot = mel_robot)
        metrics = dict(mel_sim = mel_sim)

        # Pitched CQT + discrete event transcription when configured
        if exists(self.cqt_ref) and exists(self.transcriber) and exists(self.target_events):
            res = self.transcriber(robot_wav, self.sr, self.total_steps, n_bins = self.n_bins, midi_base = self.midi_base)
            heard_onsets, cqt_robot = res[0], res[1]
            mean_cents = res[2] if len(res) > 2 else None

            ref_log = torch.log1p(self.cqt_log_gain * self.cqt_ref)
            robot_log = torch.log1p(self.cqt_log_gain * cqt_robot)
            ref_norm = ref_log.norm(dim = 0)
            active = ref_norm > torch.quantile(ref_norm, self.active_quantile)
            cqt_cos = frame_cosine(ref_log, robot_log, active, dim = 0)

            score = match_onsets(heard_onsets, self.target_events, onset_tol_steps = self.onset_tol_steps)
            metrics.update(
                chroma_sim = self._chroma_similarity(robot_wav),
                hit_notes = score.hit_notes,
                missed_notes = score.missed_notes,
                extra_notes = score.extra_notes
            )
            if exists(mean_cents):
                metrics['intonation_cents'] = round(mean_cents, 2)
            artifacts['cqt_robot'] = cqt_robot
            return SignalEval(
                modality = self.modality,
                error_count = score.wrong_notes,
                similarity = cqt_cos,
                f1 = score.f1_score,
                metrics = metrics,
                artifacts = artifacts
            )

        # Pure spectral audio-reconstruction mode (drums, foley, continuous timbre, or untrimmed audio target)
        if silent:
            spec_err_frames = int(mel_active.sum().item())
            onset_sim = 0.
        else:
            ref_a = self.mel_ref[:, mel_active]
            rob_a = mel_robot[:, mel_active]
            per_frame = F.cosine_similarity(ref_a, rob_a, dim = 0)
            spec_err_frames = int((per_frame < self.spectral_error_thresh).sum().item())
            ref_flux = (self.mel_ref[:, 1:] - self.mel_ref[:, :-1]).clamp(min = 0.).sum(dim = 0)
            rob_flux = (mel_robot[:, 1:] - mel_robot[:, :-1]).clamp(min = 0.).sum(dim = 0)
            onset_sim = F.cosine_similarity(ref_flux.unsqueeze(0), rob_flux.unsqueeze(0)).item() if rob_flux.norm().item() > 1e-6 else 0.

        metrics['onset_sim'] = onset_sim
        return SignalEval(
            modality = self.modality,
            error_count = spec_err_frames,
            similarity = mel_sim,
            f1 = 0.5 * (mel_sim + max(0., onset_sim)),
            metrics = metrics,
            artifacts = artifacts
        )

    def evaluate(self, report, wav_out = None, stereo_out = None):
        if 'audio_wav' in report.signals:
            audio = report.signals['audio_wav']
            if exists(wav_out):
                write_wav(audio, wav_out, sample_rate = self.sr)
        elif exists(self.audio_from_report):
            audio = self.audio_from_report(report, wav_out = wav_out)
        elif exists(self.synthesizer):
            audio = self.synthesizer(report.key_angles, out_path = wav_out)
        else:
            raise ValueError('AudioReconstructionJudge requires report.signals["audio_wav"], audio_from_report, or synthesizer')

        if exists(stereo_out):
            save_stereo_comparison_wav(self.audio_human_ref, audio, stereo_out, sample_rate = self.sr)
        return self.evaluate_audio(audio)

# piano specialization (built on CQTTranscriber & AudioReconstructionJudge)

class PianoTranscriber(CQTTranscriber):
    octave_weight = 0.50
    twelfth_weight = 0.24
    bass_attack_thresh = 0.24
    bass_peak_thresh = 0.72
    treble_attack_thresh = 0.36
    treble_peak_thresh = 0.85

    def __init__(self, **overrides):
        super().__init__(**overrides)
        self.harmonic_weights = ((12, self.octave_weight), (19, self.twelfth_weight))
        self.attack_thresh = lambda midi: self.bass_attack_thresh if midi < MIDI_MIDDLE_C else self.treble_attack_thresh
        self.peak_thresh = lambda midi: self.bass_peak_thresh if midi < MIDI_MIDDLE_C else self.treble_peak_thresh

    def transcribe(self, audio_robot, sr, total_steps, n_keys = N_KEYS, midi_base = None, n_bins = None):
        bins = default(n_bins, n_keys)
        base_midi = default(midi_base, MIDI_START if bins == N_KEYS else MIDI_MIDDLE_C)
        return super().transcribe(audio_robot, sr, total_steps, n_bins = bins, midi_base = base_midi)

    def __call__(self, audio_robot, sr, total_steps, n_keys = N_KEYS, midi_base = None, n_bins = None):
        return self.transcribe(audio_robot, sr, total_steps, n_keys = n_keys, midi_base = midi_base, n_bins = n_bins)

def transcribe_audio_only(audio_robot, sr, total_steps, n_keys = N_KEYS, midi_base = None):
    return PianoTranscriber().transcribe(audio_robot, sr, total_steps, n_keys = n_keys, midi_base = midi_base)

class PianoAudioJudge(AudioReconstructionJudge):
    full_chroma_octaves = 3
    short_chroma_octaves = 2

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
        num_keys = to_tensor(cqt_real_ref).shape[0]
        base_midi = MIDI_START if num_keys == N_KEYS else MIDI_MIDDLE_C
        n_octaves = self.full_chroma_octaves if num_keys == N_KEYS else self.short_chroma_octaves
        super().__init__(
            audio_human_ref = audio_human_ref,
            sr = sr,
            cqt_real_ref = cqt_real_ref,
            target_events = target_events,
            midi_base = base_midi,
            chroma_octaves = n_octaves,
            onset_tol_steps = onset_tol_steps,
            transcriber = default(transcriber, PianoTranscriber(silence_thresh = self.silence_thresh)),
            synthesizer = default(synthesizer, PianoSynthesizer(sample_rate = sr)),
            **overrides
        )

def judge_by_sound(audio_robot, cqt_real_ref, audio_human_ref, target_events, sr = DEFAULT_SAMPLE_RATE, onset_tol_steps = 6):
    judge = PianoAudioJudge(cqt_real_ref, audio_human_ref, target_events, sr = sr, onset_tol_steps = onset_tol_steps)
    return judge.evaluate_audio(audio_robot)

# 88-key calibration & PianoAudioExtractor (SignalExtractor extension)

def ensure_piano_clip(
    data_dir = 'data',
    start_sec = 3.2,
    duration_sec = 28.4,
    sample_rate = DEFAULT_SAMPLE_RATE,
    fps = 50,
    width = 960,
    height = 540,
    min_bytes = 100_000
):
    root = Path(data_dir)
    root.mkdir(parents = True, exist_ok = True)
    mp4_path = root / f'real_fur_elise_{int(duration_sec)}s.mp4'
    wav_path = root / f'real_fur_elise_{int(duration_sec)}s.wav'

    if not wav_path.exists() or wav_path.stat().st_size < min_bytes:
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', PIANOVAM_AUDIO_URL, '-ar', str(sample_rate), '-ac', '1', str(wav_path)
        ])

    if not mp4_path.exists() or mp4_path.stat().st_size < min_bytes:
        tmp = root / '_tmp_vid.mp4'
        run_quiet([
            'ffmpeg', '-y', '-ss', str(start_sec), '-t', str(duration_sec),
            '-i', PIANOVAM_VIDEO_URL, '-vf', f'fps={fps},scale={width}:{height}',
            '-c:v', 'libx264', '-crf', '20', '-an', str(tmp)
        ])
        run_quiet([
            'ffmpeg', '-y', '-i', str(tmp), '-i', str(wav_path),
            '-c:v', 'copy', '-c:a', 'aac', '-shortest', str(mp4_path)
        ])
        tmp.unlink(missing_ok = True)
    return mp4_path, wav_path

class KeyboardDetector:
    template_bins_per_white = 10
    template_half_width = 3
    median_samples = 45
    white_gray = 155.
    row_band = (0.30, 0.80)
    apron_thresh_hi = 0.58
    apron_thresh_lo = 0.38
    min_apron_rows = 6
    min_apron_height = 10.
    black_scan_max_px = 100
    black_scan_thresh = 0.16
    black_scan_gap = 12
    min_black_ratio = 0.7
    fallback_black_ratio = 1.45
    dark_top_frac = 0.25
    dark_bot_frac = 0.15
    dark_ref_gray = 150.
    dark_norm_gray = 120.
    col_thresh = 0.45
    coarse_scale_grid = (0.92, 1.04, 25)
    coarse_shift_grid = (-28., 28., 57)
    fine_width_grid = (-8., 8., 33)
    fine_shift_grid = (-4., 4., 33)
    black_v_frac = 0.65
    white_v_frac = 0.55
    min_crop_width = 360
    crop_span_mult = 1.38
    crop_aspect = 0.75
    crop_top_margin = 30
    eps = 1e-6

    def __init__(self, **overrides):
        apply_overrides(self, overrides)

    def _build_template(self):
        midi_to_slot = dict()
        white_idx = 0
        for midi in range(*PIANO_88_MIDI):
            if (midi % 12) in WHITE_PCS:
                midi_to_slot[midi] = white_idx + 0.5
                white_idx += 1
            else:
                midi_to_slot[midi] = float(white_idx)

        template_len = PIANO_88_WHITES * self.template_bins_per_white
        template = zeros(template_len)
        for midi, slot in midi_to_slot.items():
            if (midi % 12) not in WHITE_PCS:
                center = int(round(slot * self.template_bins_per_white))
                template[max(0, center - self.template_half_width) : min(template_len, center + self.template_half_width)] = 1.
        return midi_to_slot, template

    def _locate_key_bands(self, gray):
        height = size(gray, '[h] w')
        row_bright = (gray > self.white_gray).float().mean(dim = 1)
        row_bright[:int(height * self.row_band[0])] = 0.
        row_bright[int(height * self.row_band[1]):] = 0.

        apron_rows = (row_bright > self.apron_thresh_hi).nonzero(as_tuple = True)[0]
        if len(apron_rows) < self.min_apron_rows:
            apron_rows = (row_bright > self.apron_thresh_lo).nonzero(as_tuple = True)[0]
        assert len(apron_rows) >= self.min_apron_rows, 'keyboard white-key apron not found'

        y_black_bot = float(apron_rows[0].item())
        y_white_bot = float(apron_rows[-1].item())
        y_black_top = y_black_bot

        for row_y in range(int(y_black_bot), max(0, int(y_black_bot) - self.black_scan_max_px), -1):
            if row_bright[row_y].item() > self.black_scan_thresh:
                y_black_top = float(row_y)
            elif (y_black_bot - row_y) > self.black_scan_gap:
                break

        apron_height = max(self.min_apron_height, y_white_bot - y_black_bot)
        if (y_black_bot - y_black_top) < self.min_black_ratio * apron_height:
            y_black_top = max(0., y_black_bot - self.fallback_black_ratio * apron_height)

        black_span = y_black_bot - y_black_top
        black_y0 = int(round(y_black_top + self.dark_top_frac * black_span))
        black_y1 = int(round(y_black_bot - self.dark_bot_frac * black_span))
        dark_band = gray[black_y0 : max(black_y0 + 2, black_y1)].mean(dim = 0)
        dark_profile = ((self.dark_ref_gray - dark_band) / self.dark_norm_gray).clamp(0., 1.)

        apron_band = gray[int(y_black_bot) : int(y_white_bot) + 1]
        keyboard_cols = ((apron_band > self.white_gray).float().mean(dim = 0) > self.col_thresh).nonzero(as_tuple = True)[0]
        init_left = float(keyboard_cols[0].item())
        init_right = float(keyboard_cols[-1].item())
        return y_black_top, y_black_bot, y_white_bot, dark_profile, init_left, init_right

    def _fit_span(self, dark_profile, width, init_left, init_right, template):
        template_norm = z_score(template, eps = self.eps)
        grid_frac = linspace(0., 1., len(template))

        def refine(left_center, widths, shifts):
            left_grid, width_grid = torch.meshgrid(left_center + shifts, widths, indexing = 'ij')
            left_flat = rearrange(left_grid, 's w -> (s w)')
            width_flat = rearrange(width_grid, 's w -> (s w)')
            valid = (left_flat >= 0.) & ((left_flat + width_flat) < width)
            left_v = left_flat[valid]
            width_v = width_flat[valid]

            sample_x = einx.add('n, n m -> n m', left_v, einsum(width_v, grid_frac, 'n, m -> n m'))
            idx0 = sample_x.long().clamp(0, width - 2)
            sampled = torch.lerp(dark_profile[idx0], dark_profile[idx0 + 1], sample_x - idx0)
            ncc = (z_score(sampled, dim = -1, eps = self.eps) * template_norm).mean(dim = -1)
            best = int(ncc.argmax().item())
            return ncc[best].item(), left_v[best].item(), (left_v[best] + width_v[best]).item()

        coarse_w = (init_right - init_left) * linspace(*self.coarse_scale_grid)
        _, left_x, right_x = refine(init_left, coarse_w, linspace(*self.coarse_shift_grid))
        fine_w = (right_x - left_x) + linspace(*self.fine_width_grid)
        return refine(left_x, fine_w, linspace(*self.fine_shift_grid))

    def detect(self, frames_rgb):
        stride = max(1, len(frames_rgb) // self.median_samples)
        median_img = to_numpy(to_tensor(frames_rgb[::stride]).median(dim = 0).values.to(torch.uint8))
        gray = to_tensor(cv2.cvtColor(median_img, cv2.COLOR_RGB2GRAY))
        height, width = gray.shape

        y_black_top, y_black_bot, y_white_bot, dark_profile, init_left, init_right = self._locate_key_bands(gray)
        midi_to_slot, template = self._build_template()
        best_ncc, left_x, right_x = self._fit_span(dark_profile, width, init_left, init_right, template)

        white_px = (right_x - left_x) / PIANO_88_WHITES
        key_u = tensor([left_x + midi_to_slot[MIDI_START + idx] * white_px for idx in range(N_KEYS)])
        black_v = y_black_top + self.black_v_frac * (y_black_bot - y_black_top)
        white_v = y_black_bot + self.white_v_frac * (y_white_bot - y_black_bot)
        key_v = where(IS_BLACK, full((N_KEYS,), black_v), full((N_KEYS,), white_v))

        crop_w = int(round(max(self.min_crop_width, (key_u[-1] - key_u[0]).item() * self.crop_span_mult)))
        crop_h = int(round(crop_w * self.crop_aspect))
        key_mid_u = 0.5 * (key_u[0] + key_u[-1]).item()
        crop_x0 = max(0, min(width - crop_w, int(round(key_mid_u - 0.5 * crop_w))))
        crop_y1 = min(height, max(0, int(round(y_black_top - self.crop_top_margin))) + crop_h)
        crop_box = (crop_x0, max(0, crop_y1 - crop_h), crop_x0 + crop_w, crop_y1)

        return KeyboardCalib(
            x_a0 = left_x,
            x_c8 = right_x,
            y_black_top = y_black_top,
            y_black_bot = y_black_bot,
            y_white_bot = y_white_bot,
            key_u_px = key_u,
            key_v_px = key_v,
            ncc_score = best_ncc,
            crop_box = crop_box
        )

    def __call__(self, frames_rgb):
        return self.detect(frames_rgb)

def detect_keyboard_88(frames_rgb):
    return KeyboardDetector().detect(frames_rgb)

class PianoAudioExtractor(SignalExtractor):
    modality = 'audio'
    lh_band = LH_BAND
    rh_band = RH_BAND
    pre_win = 3
    post_win = 5
    cqt_win = 4
    dy_weight = 0.25
    energy_floor = 0.05
    vis_floor = 0.04
    min_vis = 0.25
    min_energy = 0.28
    cqt_gain = 18.
    sigma_per_white = 0.90
    min_hold_steps = 5
    max_hold_steps = 14
    hold_ratio = 0.55
    min_note_gap = 6
    tail_hold_steps = 24
    end_pad_steps = 2

    def __init__(self, kb = None, detector = None, **overrides):
        self.kb = kb
        self.detector = default(detector, KeyboardDetector())
        apply_overrides(self, overrides)

    @staticmethod
    def _subtract_harmonics(arr, band, h12, h19):
        num_bins = band.bin_hi - band.bin_lo
        out = arr[band.bin_lo:band.bin_hi].clone()
        for shift, weight in ((12, h12), (19, h19)):
            if weight <= 0.:
                continue
            dst_lo = max(0, band.harm_lo + shift - band.bin_lo)
            dst_hi = min(num_bins, band.harm_hi + shift - band.bin_lo)
            if dst_lo < dst_hi:
                src_lo = band.bin_lo + dst_lo - shift
                src_slice = arr[src_lo : src_lo + (dst_hi - dst_lo)]
                out[dst_lo:dst_hi] = (out[dst_lo:dst_hi] - weight * src_slice).clamp(min = 0.)
        return out

    def _extract_hand_notes(self, cqt_full, cqt_log, flux_full, tips_px, kb, band, base_sigma_u):
        num_steps = size(cqt_full, 'k [t]')
        num_bins = band.bin_hi - band.bin_lo

        flux_sum = self._subtract_harmonics(flux_full, band, band.h12_flux, band.h19_flux).sum(dim = 0)
        flux = gaussian_smooth_1d(flux_sum, sigma = band.flux_sigma)
        flux_rel = (flux - median_filter_1d(flux, band.med_win)).clamp(min = 0.)
        thresh = max(band.thr_min, torch.quantile(flux_rel, band.pct).item() * band.pct_scale)
        peaks = find_local_peaks_1d(
            flux_rel, thresh, lo = 2, hi = num_steps - self.pre_win,
            min_gap = band.min_peak_gap, keep_strongest = True
        )

        key_u = kb.key_u_px[band.key_off : band.key_off + num_bins]
        key_v = kb.key_v_px[band.key_off : band.key_off + num_bins]
        sigma_u = band.sigma_mult * base_sigma_u
        notes = []

        for step in peaks:
            tips = tips_px[max(0, step - 1) : min(num_steps, step + self.pre_win)].mean(dim = 0)
            if tips[:, 1].min().item() > (kb.y_white_bot + band.lap_margin):
                continue

            post = cqt_log[:, step : min(num_steps, step + self.post_win)].mean(dim = 1)
            pre = cqt_log[:, max(0, step - self.pre_win) : step].mean(dim = 1) if step >= 2 else zeros(CQT_EXTRACT_BINS)
            rise = (post - band.rise_pre * pre).clamp(min = 0.)
            band_rise = self._subtract_harmonics(rise, band, band.h12_rise, band.h19_rise)
            cqt_amp = cqt_full[band.bin_lo:band.bin_hi, step : min(num_steps, step + self.cqt_win)].mean(dim = 1)
            energy = band_rise * torch.sqrt(cqt_amp + self.energy_floor)

            dx = einx.subtract('f, k -> k f', tips[:, 0], key_u)
            dy = einx.subtract('f, k -> k f', tips[:, 1], key_v) * self.dy_weight
            min_dist, finger = torch.hypot(dx, dy).min(dim = 1)
            vis_prox = torch.exp(-0.5 * (min_dist / sigma_u).square())

            score = energy * (self.vis_floor + (1. - self.vis_floor) * vis_prox)
            best = int(score.argmax().item())
            if vis_prox[best].item() < self.min_vis or energy[best].item() < self.min_energy:
                continue

            key_idx = band.key_off + best
            if notes and notes[-1][1] == key_idx and (step - notes[-1][0]) < band.min_repeat_gap:
                continue
            notes.append((step, key_idx, int(finger[best].item())))

        return notes

    def extract_bimanual_notes(self, audio_wav, sr, lh_tips_px, rh_tips_px, kb, total_steps):
        cqt_full = extract_cqt(audio_wav, sr, total_steps, CQT_EXTRACT_MIDI_BASE, CQT_EXTRACT_BINS, pad_mode = 'edge')
        cqt_log = torch.log1p(self.cqt_gain * cqt_full)
        flux_full = pad_left_at_dim(cqt_log.diff(dim = 1).clamp(min = 0.), 1, dim = 1)

        base_sigma_u = self.sigma_per_white * ((kb.x_c8 - kb.x_a0) / PIANO_88_WHITES)
        raw_left = self._extract_hand_notes(cqt_full, cqt_log, flux_full, lh_tips_px, kb, self.lh_band, base_sigma_u)
        raw_right = self._extract_hand_notes(cqt_full, cqt_log, flux_full, rh_tips_px, kb, self.rh_band, base_sigma_u)

        events = []
        for hand_id, raw_hand in ((0, raw_left), (1, raw_right)):
            for idx, (onset, key_idx, finger) in enumerate(raw_hand):
                if (idx + 1) < len(raw_hand):
                    next_onset = raw_hand[idx + 1][0]
                else:
                    next_onset = min(total_steps - self.end_pad_steps, onset + self.tail_hold_steps)

                gap = max(self.min_note_gap, next_onset - onset)
                hold = max(self.min_hold_steps, min(self.max_hold_steps, int(round(gap * self.hold_ratio))))
                end_step = min(total_steps, max(onset + hold + self.end_pad_steps, next_onset))
                events.append(NoteEvent(
                    hand = hand_id,
                    note_idx = key_idx,
                    note_name = NOTE_NAMES[key_idx],
                    finger_hint = finger,
                    start_step = onset,
                    hold_steps = hold,
                    end_step = end_step
                ))

        events.sort(key = lambda ev: (ev.start_step, ev.hand, ev.note_idx))
        return events, cqt_full[CQT_KEY_OFFSET : CQT_KEY_OFFSET + N_KEYS]

    def extract(self, frames_rgb, lh_tips_px, rh_tips_px, **raw_signals):
        kb = self.kb if exists(self.kb) else self.detector.detect(frames_rgb)
        audio_wav = to_tensor(raw_signals['audio_wav'])
        sr = raw_signals.get('sr', DEFAULT_SAMPLE_RATE)
        events, cqt_37 = self.extract_bimanual_notes(audio_wav, sr, lh_tips_px, rh_tips_px, kb, len(frames_rgb))
        return dict(
            events = events,
            cqt_real_37 = cqt_37,
            kb = kb,
            audio_wav = audio_wav,
            sr = sr,
            wav_path = raw_signals.get('wav_path')
        )

def extract_bimanual_notes(audio_wav, sr, lh_tips_px, rh_tips_px, kb, total_steps):
    return PianoAudioExtractor(kb = kb).extract_bimanual_notes(audio_wav, sr, lh_tips_px, rh_tips_px, kb, total_steps)

def run_piano_human2sim(
    data_dir = 'data',
    start_sec = 3.2,
    duration_sec = 28.4,
    init_left_key = 12,
    init_right_key = 28,
    use_cache = True
):
    mp4_path, wav_path = ensure_piano_clip(data_dir, start_sec = start_sec, duration_sec = duration_sec)
    frames_rgb = load_video_frames(mp4_path)
    audio_np, sr = librosa.load(str(wav_path), sr = DEFAULT_SAMPLE_RATE, mono = True)

    kb = detect_keyboard_88(frames_rgb)
    layout = piano_layout()
    strike_pos = layout['strike_pos']
    x_calib = (
        kb.key_u_px[0].item(),
        kb.key_u_px[-1].item(),
        strike_pos[0, 0].item(),
        strike_pos[-1, 0].item()
    )

    return run_human2sim(
        frames_rgb = frames_rgb,
        signal_extractor = PianoAudioExtractor(kb = kb),
        target_positions = strike_pos,
        body_positions = layout['body_pos'],
        data_dir = data_dir,
        raw_signals = dict(audio_wav = to_tensor(audio_np), sr = sr, wav_path = wav_path),
        split_x = kb.key_u_px[MIDDLE_C_KEY_IDX].item(),
        init_hand_x = (kb.key_u_px[init_left_key].item(), kb.key_u_px[init_right_key].item()),
        x_calib = x_calib,
        is_elevated = IS_BLACK,
        cache_path = Path(data_dir) / f'real_bimanual_mp_cache_{int(duration_sec)}s.npz',
        use_cache = use_cache
    )
