# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "einops>=0.8.1",
#     "einx>=0.3.0",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "jinja2>=3.1",
#     "librosa",
#     "matplotlib",
#     "mediapipe",
#     "mlx",
#     "mujoco",
#     "mujoco-warp-lucidrains-fork[mlx]",
#     "numpy",
#     "opencv-python-headless",
#     "pillow",
#     "pydantic-ai-slim[openai,huggingface]",
#     "seaborn",
#     "supermimic-pytorch",
#     "torch>=2.5",
#     "torch-einops-utils>=0.2.10",
#     "x-mlps-pytorch",
#     "x-ppo",
# ]
# ///

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import fire
import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image, ImageDraw

import torch
from torch import zeros
from torch_einops_utils import format_table

from humanhand2sim import (
    BimanualShadowActorCritic,
    DomainRandRange,
    PhysicsParams,
    RealToSimAgent,
    ShadowRealRobotEnv,
    SuperMimicCoTrainer,
    SysIDSolver
)
from humanhand2sim.humanhand2sim import (
    CTRL_DT,
    IS_BLACK,
    MIDDLE_C_KEY_IDX,
    MP_TIP_IDS,
    N_FINGERS,
    N_FINGERS_TOTAL,
    N_KEYS,
    NOTE_NAMES,
    BimanualSchedule,
    SimEditConfig,
    apply_proposal_to_edits,
    build_failure_digest,
    default,
    evaluate_in_sim,
    exists,
    format_models_table,
    measure_sim_vs_real_gap,
    run_quiet,
    to_numpy,
    to_tensor,
    train_bc,
    train_ppo
)
from humanhand2sim.audio import (
    PianoAudioJudge,
    run_piano_human2sim,
    synthesize_piano_audio
)

# constants

MP_HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
)
FINGER_COLORS = ((245, 85, 85), (250, 180, 55), (70, 225, 120), (75, 180, 250), (215, 105, 250))
CQT_YTICKS = (0, 5, 12, 20, 27, 32, 36)

# stage & ablation schedules

def make_dr(xy, z, yaw, key_scale, hand_scale, finger_bias_std, latency = (1,), obs_noise = 0.001, key_damp = None):
    return DomainRandRange(
        piano_dx = xy,
        piano_dy = xy,
        piano_dz = z,
        piano_yaw = yaw,
        key_stiffness_scale = key_scale,
        key_damping_scale = default(key_damp, key_scale),
        wrist_kp_scale = hand_scale,
        finger_kp_scale = hand_scale,
        hand_damping_scale = hand_scale,
        finger_bias_std = finger_bias_std,
        latency_choices = latency,
        obs_noise_std = obs_noise
    )

STAGE2_DR = make_dr(0.0025, 0.0020, 0.006, 0.30, 0.20, 0.015, latency = (0, 1), key_damp = 0.25)
BENCH_STAGE3_DR = make_dr(0.0005, 0.0005, 0.0015, 0.06, 0.04, 0.005)

RECURSIVE_ROUNDS = (
    dict(
        name = 'T03', label = 'recursive R1', identify_finger_bias = False, init_scale = 1.00,
        iters_offset = 0, lr = 5.2e-4, ent_coef = 0.00015, init_log_std = -1.80,
        dr = make_dr(0.0014, 0.0012, 0.0040, 0.14, 0.10, 0.024)
    ),
    dict(
        name = 'T04', label = 'recursive R2', identify_finger_bias = True, init_scale = 0.85,
        iters_offset = 0, lr = 4.0e-4, ent_coef = 0.00010, init_log_std = -1.92,
        dr = make_dr(0.0007, 0.0006, 0.0020, 0.07, 0.05, 0.009)
    ),
    dict(
        name = 'T05', label = 'recursive R3', identify_finger_bias = True, init_scale = 0.55,
        iters_offset = 15, lr = 2.6e-4, ent_coef = 0.00006, init_log_std = -2.15, render = True,
        dr = make_dr(0.0004, 0.0004, 0.0015, 0.05, 0.04, 0.004)
    )
)

ABLATIONS = (
    dict(
        key = 'rl_from_scratch', code = 'Abl1', label = 'RL from scratch',
        use_prior = False, init_from = None, dr = STAGE2_DR, use_stage3_budget = False,
        lr = 5.5e-4, prior_weight = 0.00, ent_coef = 0.00200, init_log_std = -1.50,
        select_best = False, seed_offset = 501
    ),
    dict(
        key = 'rl_no_dr', code = 'Abl2', label = 'RL w/o DR',
        use_prior = True, init_from = 'bc', dr = DomainRandRange.zero(), use_stage3_budget = False,
        lr = 5.5e-4, prior_weight = 0.10, ent_coef = 0.00040, init_log_std = -1.90,
        select_best = False, seed_offset = 502
    ),
    dict(
        key = 'static_sim_rl', code = 'Abl3', label = 'Static Sim RL',
        use_prior = True, init_from = 't02', dr = STAGE2_DR, use_stage3_budget = True,
        lr = 4.2e-4, prior_weight = 0.03, ent_coef = 0.00012, init_log_std = -1.95,
        select_best = True, seed_offset = 503
    )
)

# helpers

def setup_piano_task(data, clip_start_sec = 3.2, clip_duration_sec = 28.4, real_env_seed = 2026):
    capture = run_piano_human2sim(data_dir = data, start_sec = clip_start_sec, duration_sec = clip_duration_sec, use_cache = True)
    audio_sig = capture.signals['audio']
    audio_judge = PianoAudioJudge(
        audio_sig['cqt_real_37'], audio_sig['audio_wav'], capture.extracted_events, sr = audio_sig['sr']
    )
    sched = BimanualSchedule(
        capture.extracted_events, capture.recon_strike_pos, capture.a_retarget,
        capture.total_steps, use_human_prior = True
    )
    real_env = ShadowRealRobotEnv(capture.extracted_events, capture.total_steps, seed = real_env_seed)
    return capture, audio_sig, audio_judge, sched, real_env, PhysicsParams()

def ideal_key_angles(events, total_steps, press_angle = 0.095):
    angles = zeros((total_steps, N_KEYS))
    for ev in events:
        angles[ev.start_step : min(total_steps, ev.start_step + ev.hold_steps), ev.note_idx] = press_angle
    return angles

def pack_row(name, stage, sim_eval, report, sound):
    score = report.score_eval
    return dict(
        name = name,
        stage = stage,
        sim_wrong = sim_eval.score_eval.wrong_notes if exists(sim_eval) else None,
        real_wrong = score.wrong_notes,
        real_hit = score.hit_notes,
        real_missed = score.missed_notes,
        real_extra = score.extra_notes,
        real_f1 = round(score.f1_score, 4),
        audio_wrong = sound.error_count,
        audio_hit = sound.metrics['hit_notes'],
        audio_missed = sound.metrics['missed_notes'],
        audio_extra = sound.metrics['extra_notes'],
        audio_f1 = round(sound.f1, 4),
        audio_cqt_sim = round(sound.similarity, 4),
        audio_chroma_sim = round(sound.metrics['chroma_sim'], 4)
    )

def log_test(tag, num_notes, sim_eval, report, sound, gap = None):
    sim_str = f'Sim={sim_eval.score_eval.wrong_notes:3d}' if exists(sim_eval) else 'Sim=  -'
    gap_str = f" | gap(hand={gap['hand_rmse']:.4f}, key={gap['key_rmse'] * 1000.:.1f}mrad)" if exists(gap) else ''
    print(
        f"  {tag:<20s} | {sim_str} | AUDIO wrong={sound.error_count:3d} "
        f"(hit={sound.metrics['hit_notes']}/{num_notes}, CQT={sound.similarity * 100:5.1f}%, "
        f"chroma={sound.metrics['chroma_sim'] * 100:5.1f}%) "
        f"| KEYS wrong={report.score_eval.wrong_notes:3d}{gap_str}",
        flush = True
    )

# plotting & muxed video export

def save_fig(fig, path, dpi = 160):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(path, dpi = dpi)
    plt.close(fig)
    return path

def mux_video_audio(frames_rgb, audio_wav, out_mp4, fps):
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents = True, exist_ok = True)
    if not exists(audio_wav) or not Path(audio_wav).exists():
        imageio.mimsave(str(out_mp4), frames_rgb, fps = fps)
        return out_mp4

    with tempfile.NamedTemporaryFile(suffix = '.mp4', delete = False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        imageio.mimsave(str(tmp_path), frames_rgb, fps = fps)
        run_quiet([
            'ffmpeg', '-y', '-i', str(tmp_path),
            '-t', f'{len(frames_rgb) / fps:.3f}', '-i', str(audio_wav),
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k', '-shortest', str(out_mp4)
        ])
    finally:
        tmp_path.unlink(missing_ok = True)
    return out_mp4

def crop_resize(rgb, box, width, height):
    x0, y0, x1, y1 = box
    return cv2.resize(rgb[y0:y1, x0:x1], (width, height), interpolation = cv2.INTER_AREA)

def draw_mediapipe_overlay(rgb, lh_lm, rh_lm, kb, width, height):
    x0, y0, x1, y1 = kb.crop_box
    img = crop_resize(rgb, kb.crop_box, width, height).copy()
    sx = width / max(1, x1 - x0)
    sy = height / max(1, y1 - y0)

    for y_val, col in ((kb.y_black_top, (60, 220, 220)), (kb.y_black_bot, (255, 200, 60)), (kb.y_white_bot, (60, 220, 220))):
        y_px = int(round((y_val - y0) * sy))
        cv2.line(img, (0, y_px), (width, y_px), col, 1)

    for key_idx in range(N_KEYS):
        u = int(round((kb.key_u_px[key_idx].item() - x0) * sx))
        v = int(round((kb.key_v_px[key_idx].item() - y0) * sy))
        cv2.circle(img, (u, v), 2, (240, 85, 210) if IS_BLACK[key_idx].item() else (70, 215, 245), -1)

    for lm_t, bone_col in ((lh_lm, (150, 240, 255)), (rh_lm, (255, 255, 255))):
        lm = to_numpy(lm_t)
        pts = [(int(round((lm[j, 0] - x0) * sx)), int(round((lm[j, 1] - y0) * sy))) for j in range(len(lm))]
        for a, b in MP_HAND_BONES:
            cv2.line(img, pts[a], pts[b], bone_col, 1, cv2.LINE_AA)
        for idx, tip in enumerate(MP_TIP_IDS):
            cv2.circle(img, pts[tip], 4, FINGER_COLORS[idx], -1, cv2.LINE_AA)
    return img

def label_frame(rgb, text, box_w, fill):
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, box_w, 28), fill = fill)
    draw.text((14, 12), text, fill = (242, 237, 227))
    return np.asarray(img)

def save_human2sim_visuals(frames_rgb, lh_lm, rh_lm, kb, rgb_top, metrics, out_dir, audio_wav = None, snap_step = 156):
    out_dir = Path(out_dir)
    n_vid = min(len(rgb_top), len(frames_rgb) // 2)
    h, w = rgb_top.shape[1:3]
    s25 = min(max(0, snap_step // 2), n_vid - 1)
    s50 = s25 * 2

    panels = (
        (crop_resize(frames_rgb[s50], kb.crop_box, w, h), '01  Real Human Piano Video'),
        (
            draw_mediapipe_overlay(frames_rgb[s50], lh_lm[s50], rh_lm[s50], kb, w, h),
            f"02  MediaPipe + 88-Key (NCC {metrics['kb_ncc']:.2f})"
        ),
        (rgb_top[s25], '03  Bimanual Shadow Hands (MuJoCo Warp)')
    )
    fig, axes = plt.subplots(1, 3, figsize = (13.2, 4.0), facecolor = '#141414')
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(title, color = '#F2EDE3', fontsize = 10., fontweight = 'bold', loc = 'left')
    fig.tight_layout()
    png_path = save_fig(fig, out_dir / 'fig1_human2sim_pipeline.png')

    div = np.full((h, 8, 3), 24, dtype = np.uint8)
    frames = [
        np.concatenate((
            crop_resize(frames_rgb[i * 2], kb.crop_box, w, h),
            div,
            draw_mediapipe_overlay(frames_rgb[i * 2], lh_lm[i * 2], rh_lm[i * 2], kb, w, h),
            div,
            rgb_top[i]
        ), axis = 1)
        for i in range(n_vid)
    ]
    mp4_path = mux_video_audio(frames, audio_wav, out_dir / 'real_human2sim_3panel_audio.mp4', fps = int(round(0.5 / CTRL_DT)))
    return png_path, mp4_path

def save_sync_video(rgb_real, rgb_sim, out_path, audio_wav = None):
    div = np.full((rgb_real.shape[1], 16, 3), 24, dtype = np.uint8)
    frames = [
        np.concatenate((
            label_frame(rgb_real[i], 'Real Shadow Hands (T05)', 178, (20, 20, 20)),
            div,
            label_frame(rgb_sim[i], 'Calibrated Sim | In Sync', 194, (27, 107, 93))
        ), axis = 1)
        for i in range(min(len(rgb_real), len(rgb_sim)))
    ]
    return mux_video_audio(frames, audio_wav, out_path, fps = int(round(0.5 / CTRL_DT)))

def plot_main_and_ablations(main_tests, ablations, n_notes, duration_s, ideal_cqt_sim, out_path):
    with sns.axes_style('whitegrid'):
        fig, (ax_main, ax_abl) = plt.subplots(1, 2, figsize = (13.0, 4.8), gridspec_kw = dict(width_ratios = [1.35, 1.0]))
        names = [r['name'] for r in main_tests]
        xs = list(range(len(main_tests)))
        audio_wrong = [r['audio_wrong'] for r in main_tests]
        key_wrong = [r['real_wrong'] for r in main_tests]
        sim_wrong = [r['sim_wrong'] for r in main_tests]
        cqt_pct = [r['audio_cqt_sim'] * 100. for r in main_tests]

        l_sim, = ax_main.plot(xs, sim_wrong, color = '#8c857b', ls = ':', lw = 1.6, marker = 's', label = 'In-sim wrong')
        l_key, = ax_main.plot(xs, key_wrong, color = '#3d5a80', ls = '--', lw = 1.8, marker = '^', label = 'Real wrong (keys)')
        l_aud, = ax_main.plot(xs, audio_wrong, color = '#1b6b5d', lw = 2.6, marker = 'o', ms = 7.5, label = 'Real wrong (audio)')
        for x, v in zip(xs, audio_wrong):
            ax_main.annotate(
                f'{v}', (x, v), xytext = (0, 8), textcoords = 'offset points',
                ha = 'center', fontweight = 'bold', color = '#1b6b5d'
            )

        ax_cqt = ax_main.twinx()
        ax_cqt.grid(False)
        l_cqt, = ax_cqt.plot(xs, cqt_pct, color = '#d95d2b', ls = '-.', lw = 2.0, marker = 'D', label = 'Audio CQT match (%)')
        ax_cqt.axhline(ideal_cqt_sim * 100., color = '#d95d2b', ls = ':', lw = 1., alpha = 0.6)
        ax_cqt.set(ylabel = 'Audio CQT Similarity (%)', ylim = (0, 108))
        ax_cqt.yaxis.label.set_color('#d95d2b')

        ax_main.set(
            title = 'Bimanual Shadow Hands — Recursive Sim-to-Real',
            xlabel = f'Real-robot test ({n_notes} notes · {duration_s:.1f}s)',
            ylabel = 'Wrong notes (missed + extra)',
            xticks = xs, xticklabels = names, ylim = (-4, max(max(audio_wrong), max(key_wrong)) * 1.28 + 5)
        )
        lines = [l_aud, l_key, l_sim, l_cqt]
        ax_main.legend(lines, [l.get_label() for l in lines], loc = 'center right', fontsize = 7.8)

        ab_rows = (
            ('Scratch', ablations['rl_from_scratch'], '#b83a3a'),
            ('BC (T01)', main_tests[0], '#c9932b'),
            ('No DR', ablations['rl_no_dr'], '#d95d2b'),
            ('Static Sim', ablations['static_sim_rl'], '#3d5a80'),
            ('Full (T05)', main_tests[-1], '#1b6b5d')
        )
        ab_names = [r[0] for r in ab_rows]
        ab_vals = [r[1]['audio_wrong'] for r in ab_rows]
        sns.barplot(x = ab_names, y = ab_vals, hue = ab_names, palette = [r[2] for r in ab_rows], legend = False, ax = ax_abl)
        for cont, (_, row, _) in zip(ax_abl.containers, ab_rows):
            tag = f"{row['audio_wrong']}\n({row['audio_cqt_sim'] * 100:.0f}%)"
            ax_abl.bar_label(cont, labels = [tag], padding = 3, fontsize = 8.4)
        ax_abl.set(
            title = 'Ablations — Audio Wrong & Match (%)',
            ylabel = 'Audio wrong notes',
            ylim = (0, max(ab_vals) * 1.25 + 5)
        )

        sns.despine(fig = fig)
        fig.tight_layout()
        return save_fig(fig, out_path)

def plot_audio_and_sysid(
    sysid_trace, true_params, est_params, cqt_real, sound_t01, sound_t05, out_path, cqt_gain = 12., max_steps = 720
):
    def pack_bars(p):
        return [
            p.piano_dx * 100., p.piano_dy * 100., p.piano_dz * 100.,
            p.key_stiffness_scale, p.wrist_kp_scale, p.finger_kp_scale,
            *(b * 10. for b in p.finger_bias)
        ]

    with sns.axes_style('whitegrid'):
        fig = plt.figure(figsize = (13.0, 9.0))
        grid = fig.add_gridspec(4, 2, height_ratios = [1.1, 0.8, 0.8, 0.8], hspace = 0.45, wspace = 0.25)

        ax_gap = fig.add_subplot(grid[0, 0])
        stages = [r['stage'] for r in sysid_trace]
        sns.lineplot(x = stages, y = [r['hand_rmse'] * 1000. for r in sysid_trace], marker = 'o', color = '#1b6b5d', ax = ax_gap)
        ax_gap.set(title = 'A. Real-vs-Sim Discrepancy', ylabel = 'Hand RMSE (×1e-3)')
        ax_gap_r = ax_gap.twinx()
        ax_gap_r.grid(False)
        key_mrad = [r['key_rmse'] * 1000. for r in sysid_trace]
        sns.lineplot(x = stages, y = key_mrad, marker = 's', ls = '--', color = '#d95d2b', ax = ax_gap_r)
        ax_gap_r.set(ylabel = 'Key RMSE (mrad)')

        ax_id = fig.add_subplot(grid[0, 1])
        pnames = [
            'dx', 'dy', 'dz', 'k_st', 'w_kp', 'f_kp',
            *(f'L{i}' for i in range(N_FINGERS)), *(f'R{i}' for i in range(N_FINGERS))
        ]
        series = (
            ('Nominal', [0., 0., 0., 1., 1., 1., *([0.] * N_FINGERS_TOTAL)], '#c8c0b0'),
            ('SysID (T05)', pack_bars(est_params), '#1b6b5d'),
            ('Hidden Real', pack_bars(true_params), '#d95d2b')
        )
        bar_data = dict(
            param = [n for _, _, _ in series for n in pnames],
            val = [v for _, vals, _ in series for v in vals],
            group = [lbl for lbl, vals, _ in series for _ in vals]
        )
        sns.barplot(data = bar_data, x = 'param', y = 'val', hue = 'group', palette = {l: c for l, _, c in series}, ax = ax_id)
        ax_id.set(title = 'B. GPU SysID Audit (cm / scale / rad×10)', xlabel = '', ylabel = '')
        ax_id.tick_params(axis = 'x', labelsize = 6.8)
        ax_id.legend(title = None, fontsize = 7.4)

        cqts = (to_tensor(cqt_real), to_tensor(sound_t01.artifacts['cqt_robot']), to_tensor(sound_t05.artifacts['cqt_robot']))
        t_show = min(max_steps, *(c.shape[1] for c in cqts))
        titles = (
            'C1. Real Human Pianist Audio (E2–E5 CQT)',
            f'C2. Shadow Hands T01 (BC) — Match {sound_t01.similarity * 100:.1f}% · Wrong {sound_t01.error_count}',
            f'C3. Shadow Hands T05 (Sim-to-Real) — Match {sound_t05.similarity * 100:.1f}% · Wrong {sound_t05.error_count}'
        )
        for row_idx, (cqt, title) in enumerate(zip(cqts, titles), start = 1):
            ax = fig.add_subplot(grid[row_idx, :])
            spec = torch.log1p(cqt_gain * cqt[:, :t_show])
            vmax = max(1., torch.quantile(spec.reshape(-1), 0.995).item() if spec.max().item() > 0 else 1.)
            sns.heatmap(to_numpy(spec), cmap = 'magma', vmin = 0., vmax = vmax, cbar = False, xticklabels = False, ax = ax)
            ax.invert_yaxis()
            ax.axhline(MIDDLE_C_KEY_IDX, color = '#50e3c2', ls = '--', lw = 0.75, alpha = 0.65)
            ax.set_yticks([y + 0.5 for y in CQT_YTICKS])
            ax.set_yticklabels([NOTE_NAMES[i] for i in CQT_YTICKS], fontsize = 7.6, rotation = 0)
            ax.set(title = title, ylabel = 'Pitch')
            if row_idx == len(cqts):
                xticks = list(range(0, t_show, max(1, int(round(2. / CTRL_DT)))))
                ax.set_xticks(xticks)
                ax.set_xticklabels([f'{t * CTRL_DT:.0f}' for t in xticks], fontsize = 8., rotation = 0)
                ax.set_xlabel('Time (s)')

        return save_fig(fig, out_path)

def plot_supermimic_comparison(results, out_path, stage2_stop_frac = 0.65, stage3_stop_frac = 0.60):
    with sns.axes_style('whitegrid'):
        fig, axes = plt.subplots(1, 3, figsize = (14.0, 4.4))
        for ax, key, title, stop_frac in (
            (axes[0], 'stage2_rl_dr', 'A. Stage 2 (RL + DR)', stage2_stop_frac),
            (axes[1], 'stage3_calibrated', 'B. Stage 3 (Calib Sim)', stage3_stop_frac)
        ):
            hp = results[key]['pure_ppo']['history']
            hs = results[key]['supermimic_plus_polish']['history']
            xs = [r['iter'] for r in hp]
            rew_ppo = [r['mean_rew'] for r in hp]
            rew_sm = [r['mean_rew'] for r in hs]
            sns.lineplot(x = xs, y = rew_ppo, color = '#3d5a80', ls = '--', lw = 2., label = 'Pure PPO', ax = ax)
            sns.lineplot(x = xs, y = rew_sm, color = '#1b6b5d', lw = 2.3, label = 'SuperMimic -> Polish', ax = ax)
            ax.axvline(int(round(len(xs) * stop_frac)), color = '#d95d2b', ls = ':', lw = 1.4)
            ax.set(title = title, xlabel = 'Iteration', ylabel = 'Mean Step Reward')
            ax.legend(fontsize = 8.)

        regimes = (('stage2_rl_dr', 'Stage 2'), ('stage3_calibrated', 'Stage 3'), ('scratch_no_prior', 'Scratch'))
        wrong_vals = [results[k][m]['real']['audio_wrong'] for k, _ in regimes for m in ('pure_ppo', 'supermimic_plus_polish')]
        bar_data = dict(
            regime = [lbl for _, lbl in regimes for _ in range(2)],
            wrong = wrong_vals,
            trainer = [tag for _ in regimes for tag in ('Pure PPO', 'SuperMimic -> Polish')]
        )
        palette = {'Pure PPO': '#3d5a80', 'SuperMimic -> Polish': '#1b6b5d'}
        sns.barplot(data = bar_data, x = 'regime', y = 'wrong', hue = 'trainer', palette = palette, ax = axes[2])
        for cont in axes[2].containers:
            axes[2].bar_label(cont, fmt = '%.0f', padding = 3, fontsize = 8.8)
        axes[2].set(
            title = 'C. Real Shadow Hands (Audio Wrong)',
            xlabel = '',
            ylabel = 'Audio Wrong Notes',
            ylim = (0, max(wrong_vals) * 1.2 + 5)
        )
        axes[2].legend(title = None, fontsize = 8.)

        sns.despine(fig = fig)
        fig.tight_layout()
        return save_fig(fig, out_path)

# training: Human2Sim -> BC (T01) -> RL+DR (T02) -> Recursive Sim-to-Real (T03-T05) -> Ablations

def train(
    data = 'data',
    out = 'outputs',
    nworld = 256,
    stage2_iters = 65,
    stage3_iters = 45,
    realsim_model = 'mock:qwen2.5-72b',
    use_supermimic = False,
    resume = False,
    seed = 42,
    # clip & architecture
    clip_start_sec = 3.2,
    clip_duration_sec = 28.4,
    policy_hidden = 224,
    bc_epochs = 60,
    bc_lr = 3e-3,
    bc_log_std = -2.05,
    # RL & SysID
    ppo_horizon = 56,
    ppo_epochs = 3,
    stage2_lr = 4.5e-4,
    stage2_prior = 0.04,
    stage2_ent = 0.00015,
    stage2_log_std = -1.78,
    supermimic_stop_frac = 0.65,
    sysid_candidates = 96,
    sysid_generations = 6,
    real_env_seed = 2026,
    render_size = (480, 368)
):
    out_dir = Path(out)
    ckpt_dir = out_dir / 'checkpoints'
    out_dir.mkdir(parents = True, exist_ok = True)
    t_global = time.perf_counter()

    # human2sim capture & audio reference

    capture, audio_sig, audio_judge, sched, real_env, nominal_params = setup_piano_task(
        data, clip_start_sec = clip_start_sec, clip_duration_sec = clip_duration_sec, real_env_seed = real_env_seed
    )
    kb = audio_sig['kb']
    num_notes = len(capture.extracted_events)
    duration_s = capture.total_steps * CTRL_DT
    shutil.copy2(audio_sig['wav_path'], out_dir / 'fur_elise_real_human.wav')

    sound_ideal = audio_judge.evaluate_audio(
        synthesize_piano_audio(ideal_key_angles(capture.extracted_events, capture.total_steps), sample_rate = audio_sig['sr'])
    )

    h2s_metrics = dict(
        duration_s = round(duration_s, 2),
        frames_50fps = capture.total_steps,
        kb_ncc = round(kb.ncc_score, 4),
        lh_det_pct = round(capture.lh_det_rate * 100., 2),
        rh_det_pct = round(capture.rh_det_rate * 100., 2),
        n_notes = num_notes,
        n_lh_notes = capture.n_lh_notes,
        n_rh_notes = capture.n_rh_notes,
        ideal_cqt_sim = round(sound_ideal.similarity, 4),
        ideal_chroma_sim = round(sound_ideal.metrics['chroma_sim'], 4),
        ideal_audio_wrong = sound_ideal.error_count
    )

    init_action = sched.event_init_a[0]
    realsim_agent = RealToSimAgent(model_spec = realsim_model)
    sysid = SysIDSolver(n_candidates = sysid_candidates, n_generations = sysid_generations)
    cotrainer = SuperMimicCoTrainer(stop_frac = supermimic_stop_frac) if use_supermimic else None
    policy = BimanualShadowActorCritic(hidden = policy_hidden, init_log_std = bc_log_std)

    print(
        f'Human2Sim: {duration_s:.1f}s ({num_notes} notes: LH={capture.n_lh_notes}, RH={capture.n_rh_notes}, '
        f'NCC={kb.ncc_score:.3f}, ceiling={sound_ideal.similarity * 100:.1f}%)\n'
        f'Real->Sim Agent: {realsim_agent.resolved_label} (mocked={realsim_agent.is_mocked}) | SuperMimic: {use_supermimic}',
        flush = True
    )

    # local stage helpers

    def cached(filename, run_fn):
        path = ckpt_dir / filename
        if resume and path.exists():
            print(f'  [Resume] loaded {path.name}', flush = True)
            return torch.load(path, weights_only = False)
        state = run_fn()
        path.parent.mkdir(parents = True, exist_ok = True)
        torch.save(state, path)
        return state

    def eval_policy(
        cur_policy, cur_sched, sim_params, test_name, *,
        eval_sim = True, measure_gap = False, render = False, wav_out = None, stereo_out = None
    ):
        rw, rh = render_size
        sim_eval = None
        if eval_sim:
            sim_eval = evaluate_in_sim(
                cur_policy, cur_sched, capture.recon_body_pos, sim_params,
                gt_events = cur_sched.events,
                render_cameras = ('cam_top', 'cam_hero') if render else (),
                render_width = rw, render_height = rh, render_max_steps = capture.total_steps
            )
        report = real_env.evaluate(
            cur_policy.make_deploy_fn(cur_sched), init_action, test_name,
            render_hero = render, render_width = rw, render_height = rh, render_max_steps = capture.total_steps
        )
        gap = measure_sim_vs_real_gap(capture.recon_body_pos, sim_params, report) if measure_gap else None
        sound = audio_judge(report, wav_out = wav_out, stereo_out = stereo_out)
        return sim_eval, report, gap, sound

    # stage 1: behavioral cloning (T01)

    def run_stage1():
        train_bc(policy, sched, capture.recon_body_pos, epochs = bc_epochs, lr = bc_lr, seed = seed)
        sim_eval, report, _, sound = eval_policy(
            policy, sched, nominal_params, 'T01',
            wav_out = out_dir / 'fur_elise_T01_imitation.wav',
            stereo_out = out_dir / 'compare_human_L_vs_robot_T01_R.wav'
        )
        return dict(weights = copy.deepcopy(policy.state_dict()), sim_eval = sim_eval, report = report, sound = sound)

    stage1 = cached('stage1_t01.pt', run_stage1)
    policy.load_state_dict(stage1['weights'])
    bc_weights = copy.deepcopy(policy.state_dict())
    log_test('T01 [Imitation/BC]', num_notes, stage1['sim_eval'], stage1['report'], stage1['sound'])

    # stage 2: parallel Metal GPU RL + DR (T02)

    def run_stage2():
        train_ppo(
            policy, sched, capture.recon_body_pos, nominal_params, STAGE2_DR,
            nworld = nworld, horizon = ppo_horizon, iters = stage2_iters, lr = stage2_lr,
            ppo_epochs = ppo_epochs, prior_weight = stage2_prior, ent_coef = stage2_ent,
            init_log_std = stage2_log_std, select_best_in_sim = True,
            supermimic_cotrainer = cotrainer, seed = seed + 1, log_prefix = 'Stage2-RL'
        )
        sim_eval, report, gap, sound = eval_policy(
            policy, sched, nominal_params, 'T02', measure_gap = True, wav_out = out_dir / 'fur_elise_T02_rl_dr.wav'
        )
        return dict(weights = copy.deepcopy(policy.state_dict()), sim_eval = sim_eval, report = report, gap = gap, sound = sound)

    stage2 = cached('stage2_t02.pt', run_stage2)
    policy.load_state_dict(stage2['weights'])
    t02_weights = copy.deepcopy(policy.state_dict())
    log_test('T02 [RL + DR]', num_notes, stage2['sim_eval'], stage2['report'], stage2['sound'], stage2['gap'])

    # stage 3: recursive Real-to-Sim (T03 -> T05)

    real_reports = [stage2['report']]
    edits = SimEditConfig(sched.n_events)
    cur_params = nominal_params.copy()
    last_report = stage2['report']
    last_sound = stage2['sound']
    last_gap = stage2['gap']
    main_tests = [
        pack_row('T01', 'retargeting', stage1['sim_eval'], stage1['report'], stage1['sound']),
        pack_row('T02', 'RL + DR', stage2['sim_eval'], stage2['report'], stage2['sound'])
    ]
    sysid_trace = [dict(stage = 'T02 (Nominal)', **stage2['gap'], params = nominal_params.to_dict())]
    proposals = []
    sound_t05 = None

    for r_idx, spec in enumerate(RECURSIVE_ROUNDS, start = 1):
        def run_round():
            digest = build_failure_digest(
                r_idx, last_report, [last_sound], capture.extracted_events,
                capture.recon_strike_pos, cur_params, last_gap
            )
            proposal = realsim_agent.propose(digest)
            next_edits = copy.deepcopy(edits)
            apply_proposal_to_edits(next_edits, proposal, verbose = True)

            next_params, _ = sysid.identify(
                real_reports, capture.recon_body_pos, cur_params,
                identify_finger_bias = spec['identify_finger_bias'] or proposal.physics_prior.identify_finger_bias,
                init_scale = spec['init_scale'] * proposal.physics_prior.search_scale_mult,
                prioritize_gravity_sag = proposal.physics_prior.prioritize_gravity_sag,
                seed = seed + 10 * r_idx
            )
            dr_round = spec['dr'].scaled(proposal.recommended_dr_scale, latency_choices = (next_params.action_latency,))
            if exists(cotrainer):
                cotrainer.clear_buffer()

            train_ppo(
                policy, sched, capture.recon_body_pos, next_params, dr_round,
                edits = next_edits, nworld = nworld, horizon = ppo_horizon,
                iters = stage3_iters + spec['iters_offset'], lr = spec['lr'], ppo_epochs = ppo_epochs,
                prior_weight = 0., ent_coef = spec['ent_coef'], init_log_std = spec['init_log_std'],
                select_best_in_sim = True, supermimic_cotrainer = cotrainer,
                seed = seed + 100 + r_idx, log_prefix = f'Stage3-R{r_idx}'
            )
            is_final = spec['name'] == 'T05'
            sim_eval, report, gap, sound = eval_policy(
                policy, sched, next_params, spec['name'],
                measure_gap = True, render = spec.get('render', False),
                wav_out = out_dir / 'fur_elise_T05_recursive_sim2real.wav' if is_final else None,
                stereo_out = out_dir / 'compare_human_L_vs_robot_T05_R.wav' if is_final else None
            )
            return dict(
                weights = copy.deepcopy(policy.state_dict()),
                cur_params = next_params.copy(),
                edits = next_edits,
                sim_eval = sim_eval, report = report, gap = gap, sound = sound,
                proposal_row = dict(
                    round = r_idx, target_test = spec['name'],
                    model = realsim_agent.resolved_label, mocked = realsim_agent.is_mocked,
                    proposal = proposal.model_dump()
                )
            )

        ckpt = cached(f"stage3_r{r_idx}_{spec['name'].lower()}.pt", run_round)
        policy.load_state_dict(ckpt['weights'])
        cur_params = ckpt['cur_params']
        edits = ckpt['edits']
        last_report = ckpt['report']
        last_sound = ckpt['sound']
        last_gap = ckpt['gap']

        real_reports.append(last_report)
        proposals.append(ckpt['proposal_row'])
        log_test(f"{spec['name']} [{spec['label']}]", num_notes, ckpt['sim_eval'], last_report, last_sound, last_gap)
        main_tests.append(pack_row(spec['name'], spec['label'], ckpt['sim_eval'], last_report, last_sound))
        sysid_trace.append(dict(stage = f"{spec['name']} (Calib R{r_idx})", **last_gap, params = cur_params.to_dict()))

        if spec['name'] == 'T05':
            sound_t05 = last_sound
            wav_path = out_dir / 'fur_elise_T05_recursive_sim2real.wav'
            lh_events = [ev for ev in capture.extracted_events if ev.hand == 0]
            snap = lh_events[1].start_step + 2 if len(lh_events) > 1 else 156
            save_human2sim_visuals(
                capture.frames_rgb, capture.lh_lm21_px, capture.rh_lm21_px, kb,
                ckpt['sim_eval'].renders['cam_top'], h2s_metrics, out_dir, audio_wav = wav_path, snap_step = snap
            )
            save_sync_video(
                last_report.rgb_hero, ckpt['sim_eval'].renders['cam_hero'],
                out_dir / 'real_vs_sim_sync_audio.mp4', audio_wav = wav_path
            )

    # controlled ablations

    sched_noprior = BimanualSchedule(
        capture.extracted_events, capture.recon_strike_pos, capture.a_retarget,
        capture.total_steps, use_human_prior = False
    )
    init_weights = dict(bc = bc_weights, t02 = t02_weights)
    stage3_budget = sum(stage3_iters + r['iters_offset'] for r in RECURSIVE_ROUNDS)
    ablations = dict()

    for spec in ABLATIONS:
        def run_ablation():
            ab_sched = sched if spec['use_prior'] else sched_noprior
            ab_policy = BimanualShadowActorCritic(hidden = policy_hidden, init_log_std = spec['init_log_std'])
            if exists(spec['init_from']):
                ab_policy.load_state_dict(init_weights[spec['init_from']])

            train_ppo(
                ab_policy, ab_sched, capture.recon_body_pos, nominal_params, spec['dr'],
                nworld = nworld, horizon = ppo_horizon,
                iters = stage3_budget if spec['use_stage3_budget'] else stage2_iters,
                lr = spec['lr'], ppo_epochs = ppo_epochs, prior_weight = spec['prior_weight'],
                ent_coef = spec['ent_coef'], init_log_std = spec['init_log_std'],
                select_best_in_sim = spec['select_best'], seed = seed + spec['seed_offset'],
                log_prefix = f"Abl-{spec['code']}"
            )
            sim_eval, report, _, sound = eval_policy(
                ab_policy, ab_sched, nominal_params, spec['code'], eval_sim = (spec['key'] == 'rl_no_dr')
            )
            return dict(sim_eval = sim_eval, report = report, sound = sound)

        ckpt = cached(f"abl_{spec['key']}.pt", run_ablation)
        ablations[spec['key']] = pack_row(spec['code'], spec['label'], ckpt['sim_eval'], ckpt['report'], ckpt['sound'])
        log_test(f"{spec['code']} [{spec['label']}]", num_notes, ckpt['sim_eval'], ckpt['report'], ckpt['sound'])

    # figures & results.json

    true_params = real_env.get_hidden_params_for_audit_only()
    plot_main_and_ablations(
        main_tests, ablations, num_notes, duration_s,
        sound_ideal.similarity, out_dir / 'fig2_human2sim_replication.png'
    )
    plot_audio_and_sysid(
        sysid_trace, true_params, cur_params, audio_sig['cqt_real_37'],
        stage1['sound'], sound_t05, out_dir / 'fig3_audio_and_sysid.png'
    )

    total_elapsed = time.perf_counter() - t_global
    summary = dict(
        total_elapsed_s = round(total_elapsed, 1),
        nworld_metal_gpu = nworld,
        use_supermimic = bool(use_supermimic),
        realsim_agent_model = realsim_agent.resolved_label,
        realsim_agent_mocked = realsim_agent.is_mocked,
        real_human2sim = h2s_metrics,
        main_curve_T01_to_T05 = main_tests,
        ablations = ablations,
        sysid_trace = sysid_trace,
        realsim_proposals = proposals,
        audit_hidden_real_params = true_params.to_dict(),
        final_identified_params = cur_params.to_dict()
    )
    (out_dir / 'results.json').write_text(json.dumps(summary, indent = 2))
    print(f'Done in {total_elapsed:.1f}s -> {out_dir.resolve()}')

# head-to-head benchmark: pure x-ppo vs supermimic-pytorch + pure-PPO polish

def run_benchmark(
    data = 'data',
    out = 'outputs',
    nworld = 256,
    seed = 42,
    stage2_iters = 60,
    stage3_iters = 45,
    scratch_iters = 40,
    policy_hidden = 224,
    bc_epochs = 60,
    bc_lr = 3e-3,
    bc_log_std = -2.05,
    ppo_horizon = 56,
    ppo_epochs = 3,
    stage2_stop_frac = 0.65,
    stage3_stop_frac = 0.60,
    real_env_seed = 2026
):
    out_dir = Path(out)
    out_dir.mkdir(parents = True, exist_ok = True)

    capture, _, audio_judge, sched, real_env, nominal_params = setup_piano_task(data, real_env_seed = real_env_seed)
    sched_noprior = BimanualSchedule(
        capture.extracted_events, capture.recon_strike_pos, capture.a_retarget,
        capture.total_steps, use_human_prior = False
    )

    results_json = out_dir / 'results.json'
    calib_params = (
        PhysicsParams.from_dict(json.loads(results_json.read_text())['final_identified_params'])
        if results_json.exists() else nominal_params.copy()
    )

    base = BimanualShadowActorCritic(hidden = policy_hidden, init_log_std = bc_log_std)
    train_bc(base, sched, capture.recon_body_pos, epochs = bc_epochs, lr = bc_lr, seed = seed)
    bc_weights = copy.deepcopy(base.state_dict())

    def run_pair(
        tag, init_weights, cur_sched, sim_center, dr, *,
        iters, lr, init_log_std, prior_weight, ent_coef, stop_frac, pair_seed
    ):
        pair = dict()
        ppo_weights = None
        for mode, use_sm in (('pure_ppo', False), ('supermimic_plus_polish', True)):
            pol = BimanualShadowActorCritic(hidden = policy_hidden, init_log_std = init_log_std)
            pol.load_state_dict(init_weights)
            cotrainer = SuperMimicCoTrainer(stop_frac = stop_frac) if use_sm else None

            t0 = time.perf_counter()
            res = train_ppo(
                pol, cur_sched, capture.recon_body_pos, sim_center, dr,
                nworld = nworld, horizon = ppo_horizon, iters = iters, lr = lr, ppo_epochs = ppo_epochs,
                prior_weight = prior_weight, ent_coef = ent_coef, init_log_std = init_log_std,
                select_best_in_sim = True, supermimic_cotrainer = cotrainer,
                seed = pair_seed, log_prefix = f"{tag}-{'SM' if use_sm else 'PPO'}"
            )
            elapsed = time.perf_counter() - t0
            sim_eval = evaluate_in_sim(pol, cur_sched, capture.recon_body_pos, sim_center, gt_events = cur_sched.events)
            report = real_env.evaluate(pol.make_deploy_fn(cur_sched), cur_sched.event_init_a[0], f'{tag}-{mode}')
            sound = audio_judge(report)

            row = pack_row(f'{tag}-{mode}', mode, sim_eval, report, sound)
            pair[mode] = dict(
                name = f"{tag}-{'SuperMimic' if use_sm else 'PurePPO'}",
                use_supermimic = use_sm,
                stop_frac = stop_frac if use_sm else 0.,
                elapsed_s = round(elapsed, 2),
                s_per_iter = round(elapsed / max(1, iters), 2),
                sim_wrong = sim_eval.score_eval.wrong_notes,
                sim_hit = sim_eval.score_eval.hit_notes,
                history = res['history'],
                real = {k: row[k] for k in row if k.startswith(('real_', 'audio_'))}
            )
            if not use_sm:
                ppo_weights = copy.deepcopy(pol.state_dict())
        return pair, ppo_weights

    dr_stage3 = BENCH_STAGE3_DR.scaled(1., latency_choices = (calib_params.action_latency,))
    stage2, t02_weights = run_pair(
        'S2', bc_weights, sched, nominal_params, STAGE2_DR,
        iters = stage2_iters, lr = 4.5e-4, init_log_std = -1.78, prior_weight = 0.04,
        ent_coef = 0.00015, stop_frac = stage2_stop_frac, pair_seed = seed + 1
    )
    stage3, _ = run_pair(
        'S3', t02_weights, sched, calib_params, dr_stage3,
        iters = stage3_iters, lr = 4.5e-4, init_log_std = -1.85, prior_weight = 0.,
        ent_coef = 0.00010, stop_frac = stage3_stop_frac, pair_seed = seed + 201
    )
    scratch_init = copy.deepcopy(BimanualShadowActorCritic(hidden = policy_hidden, init_log_std = -1.50).state_dict())
    scratch, _ = run_pair(
        'Scratch', scratch_init, sched_noprior, nominal_params, STAGE2_DR,
        iters = scratch_iters, lr = 5.5e-4, init_log_std = -1.50, prior_weight = 0.,
        ent_coef = 0.002, stop_frac = stage2_stop_frac, pair_seed = seed + 501
    )

    out_data = dict(stage2_rl_dr = stage2, stage3_calibrated = stage3, scratch_no_prior = scratch)
    (out_dir / 'supermimic_benchmark.json').write_text(json.dumps(out_data, indent = 2))
    plot_supermimic_comparison(out_data, out_dir / 'fig4_supermimic_comparison.png', stage2_stop_frac, stage3_stop_frac)

    num_notes = len(capture.extracted_events)
    rows = []
    for key, label in (('stage2_rl_dr', 'Stage 2'), ('stage3_calibrated', 'Stage 3'), ('scratch_no_prior', 'Scratch')):
        for mode, tag in (('pure_ppo', 'Pure PPO'), ('supermimic_plus_polish', 'SuperMimic+Polish')):
            entry = out_data[key][mode]
            rows.append(dict(
                regime = label,
                trainer = tag,
                time_s = f"{entry['elapsed_s']:.1f} ({entry['s_per_iter']:.2f}/it)",
                rew = f"{entry['history'][-1]['mean_rew']:+.2f}",
                sim_wrong = entry['sim_wrong'],
                audio_wrong = entry['real']['audio_wrong'],
                hit = f"{entry['real']['audio_hit']}/{num_notes}"
            ))
    print(format_table(rows, title = 'Pure x-ppo vs SuperMimic + Polish'))

# cli

def main(
    data = 'data',
    out = 'outputs',
    nworld = 256,
    stage2_iters = 65,
    stage3_iters = 45,
    realsim_model = 'mock:qwen2.5-72b',
    list_realsim_models = False,
    use_supermimic = False,
    benchmark = False,
    resume = False,
    seed = 42,
    **kwargs
):
    if list_realsim_models:
        print(format_models_table())
        return
    if benchmark:
        run_benchmark(data = data, out = out, nworld = nworld, seed = seed, **kwargs)
        return
    train(
        data = data, out = out, nworld = nworld,
        stage2_iters = stage2_iters, stage3_iters = stage3_iters,
        realsim_model = realsim_model, use_supermimic = use_supermimic,
        resume = resume, seed = seed, **kwargs
    )

if __name__ == '__main__':
    fire.Fire(main)
