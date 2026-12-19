from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image, ImageDraw

import torch

from humanhand2sim.humanhand2sim import (
    CTRL_DT,
    MP_TIP_IDS,
    N_FINGERS,
    N_FINGERS_TOTAL,
    exists,
    run_quiet,
    to_numpy,
    to_tensor
)

# constants

MP_HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
)
FINGER_COLORS = ((245, 85, 85), (250, 180, 55), (70, 225, 120), (75, 180, 250), (215, 105, 250))

# evaluation row & logging helpers

def pack_eval_row(name, stage, sim_eval, report, sound):
    score = report.score_eval
    row = dict(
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
    if 'intonation_cents' in sound.metrics:
        row['intonation_cents'] = round(sound.metrics['intonation_cents'], 2)
    return row

def log_eval_row(
    tag,
    num_notes,
    sim_eval,
    report,
    sound,
    gap = None,
    *,
    phys_label = 'KEYS',
    gap_key = 'key_rmse',
    gap_unit = 'mrad',
    gap_fmt = '.1f'
):
    sim_str = f'Sim={sim_eval.score_eval.wrong_notes:3d}' if exists(sim_eval) else 'Sim=  -'
    gap_str = (
        f" | gap(hand={gap['hand_rmse']:.4f}, {gap_key.split('_')[0]}={gap[gap_key] * 1000.:{gap_fmt}}{gap_unit})"
        if exists(gap) else ''
    )
    cents_str = (
        f", cents={sound.metrics['intonation_cents']:4.1f}"
        if 'intonation_cents' in sound.metrics else ''
    )
    print(
        f"  {tag:<20s} | {sim_str} | AUDIO wrong={sound.error_count:3d} "
        f"(hit={sound.metrics['hit_notes']}/{num_notes}, CQT={sound.similarity * 100:5.1f}%, "
        f"chroma={sound.metrics['chroma_sim'] * 100:5.1f}%{cents_str}) "
        f"| {phys_label} wrong={report.score_eval.wrong_notes:3d}{gap_str}",
        flush = True
    )

# image, video & animated webp export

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

def export_webp_preview(mp4_path, webp_path, width = 860, fps = 12, quality = 72, max_sec = 14):
    webp_path = Path(webp_path)
    webp_path.parent.mkdir(parents = True, exist_ok = True)
    cmd = ['ffmpeg', '-y', '-i', str(mp4_path)]
    if exists(max_sec):
        cmd.extend(['-t', str(max_sec)])
    cmd.extend([
        '-vf', f'fps={fps},scale={width}:-1:flags=lanczos',
        '-vcodec', 'libwebp', '-lossless', '0', '-compression_level', '5',
        '-q:v', str(quality), '-loop', '0', str(webp_path)
    ])
    run_quiet(cmd)
    return webp_path

def crop_resize(rgb, box, width, height):
    x0, y0, x1, y1 = box
    return cv2.resize(rgb[y0:y1, x0:x1], (width, height), interpolation = cv2.INTER_AREA)

def draw_mediapipe_hands(img, lh_lm, rh_lm, crop_box, width, height):
    x0, y0, x1, y1 = crop_box
    sx = width / max(1, x1 - x0)
    sy = height / max(1, y1 - y0)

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

def save_3panel_human2sim(
    frames_rgb,
    lh_lm,
    rh_lm,
    crop_box,
    overlay_fn,
    rgb_sim,
    titles,
    png_path,
    mp4_path,
    audio_wav = None,
    snap_step = 156
):
    n_vid = min(len(rgb_sim), len(frames_rgb) // 2)
    h, w = rgb_sim.shape[1:3]
    s25 = min(max(0, snap_step // 2), n_vid - 1)
    s50 = s25 * 2

    panels = (
        (crop_resize(frames_rgb[s50], crop_box, w, h), titles[0]),
        (overlay_fn(frames_rgb[s50], lh_lm[s50], rh_lm[s50], w, h), titles[1]),
        (rgb_sim[s25], titles[2])
    )
    fig, axes = plt.subplots(1, 3, figsize = (13.2, 4.0), facecolor = '#141414')
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(title, color = '#F2EDE3', fontsize = 9.8, fontweight = 'bold', loc = 'left')
    fig.tight_layout()
    saved_png = save_fig(fig, png_path)

    div = np.full((h, 8, 3), 24, dtype = np.uint8)
    frames = [
        np.concatenate((
            crop_resize(frames_rgb[i * 2], crop_box, w, h),
            div,
            overlay_fn(frames_rgb[i * 2], lh_lm[i * 2], rh_lm[i * 2], w, h),
            div,
            rgb_sim[i]
        ), axis = 1)
        for i in range(n_vid)
    ]
    saved_mp4 = mux_video_audio(frames, audio_wav, mp4_path, fps = int(round(0.5 / CTRL_DT)))
    return saved_png, saved_mp4

def save_sync_video(
    rgb_real,
    rgb_sim,
    out_path,
    audio_wav = None,
    real_label = 'Real Shadow Hands (T05)',
    sim_label = 'Calibrated Sim | In Sync',
    real_box_w = 186,
    sim_box_w = 194
):
    div = np.full((rgb_real.shape[1], 16, 3), 24, dtype = np.uint8)
    frames = [
        np.concatenate((
            label_frame(rgb_real[i], real_label, real_box_w, (20, 20, 20)),
            div,
            label_frame(rgb_sim[i], sim_label, sim_box_w, (27, 107, 93))
        ), axis = 1)
        for i in range(min(len(rgb_real), len(rgb_sim)))
    ]
    return mux_video_audio(frames, audio_wav, out_path, fps = int(round(0.5 / CTRL_DT)))

# experiment figures

def plot_main_and_ablations(
    main_tests,
    ablations,
    n_notes,
    duration_s,
    ideal_cqt_sim,
    out_path,
    *,
    title = 'Bimanual Shadow Hands — Recursive Sim-to-Real',
    xlabel = None,
    phys_label = 'Real wrong (keys)',
    legend_loc = 'center right'
):
    with sns.axes_style('whitegrid'):
        fig, (ax_main, ax_abl) = plt.subplots(1, 2, figsize = (13.0, 4.8), gridspec_kw = dict(width_ratios = [1.35, 1.0]))
        names = [r['name'] for r in main_tests]
        xs = list(range(len(main_tests)))
        audio_wrong = [r['audio_wrong'] for r in main_tests]
        phys_wrong = [r['real_wrong'] for r in main_tests]
        sim_wrong = [r['sim_wrong'] for r in main_tests]
        cqt_pct = [r['audio_cqt_sim'] * 100. for r in main_tests]

        l_sim, = ax_main.plot(xs, sim_wrong, color = '#8c857b', ls = ':', lw = 1.6, marker = 's', label = 'In-sim wrong')
        l_phys, = ax_main.plot(xs, phys_wrong, color = '#3d5a80', ls = '--', lw = 1.8, marker = '^', label = phys_label)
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
            title = title,
            xlabel = xlabel or f'Real-robot test ({n_notes} notes · {duration_s:.1f}s)',
            ylabel = 'Wrong notes (missed + extra)',
            xticks = xs, xticklabels = names, ylim = (-4, max(max(audio_wrong), max(phys_wrong)) * 1.28 + 5)
        )
        lines = [l_aud, l_phys, l_sim, l_cqt]
        ax_main.legend(lines, [l.get_label() for l in lines], loc = legend_loc, fontsize = 7.8)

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
    sysid_trace,
    true_vals,
    est_vals,
    cqt_real,
    sound_t01,
    sound_t05,
    out_path,
    *,
    secondary_rmse_key = 'key_rmse',
    secondary_ylabel = 'Key RMSE (mrad)',
    stiff_param_label = 'k_st',
    note_names = (),
    cqt_yticks = (),
    guide_bins = (),
    row_titles = (),
    cqt_gain = 12.,
    max_steps = 720
):
    with sns.axes_style('whitegrid'):
        fig = plt.figure(figsize = (13.0, 9.0))
        grid = fig.add_gridspec(4, 2, height_ratios = [1.1, 0.8, 0.8, 0.8], hspace = 0.45, wspace = 0.25)

        ax_gap = fig.add_subplot(grid[0, 0])
        stages = [r['stage'] for r in sysid_trace]
        sns.lineplot(x = stages, y = [r['hand_rmse'] * 1000. for r in sysid_trace], marker = 'o', color = '#1b6b5d', ax = ax_gap)
        ax_gap.set(title = 'A. Real-vs-Sim Discrepancy', ylabel = 'Hand RMSE (×1e-3)')
        ax_gap_r = ax_gap.twinx()
        ax_gap_r.grid(False)
        sec_vals = [r[secondary_rmse_key] * 1000. for r in sysid_trace]
        sns.lineplot(x = stages, y = sec_vals, marker = 's', ls = '--', color = '#d95d2b', ax = ax_gap_r)
        ax_gap_r.set(ylabel = secondary_ylabel)

        ax_id = fig.add_subplot(grid[0, 1])
        pnames = [
            'dx', 'dy', 'dz', stiff_param_label, 'w_kp', 'f_kp',
            *(f'L{i}' for i in range(N_FINGERS)), *(f'R{i}' for i in range(N_FINGERS))
        ]
        series = (
            ('Nominal', [0., 0., 0., 1., 1., 1., *([0.] * N_FINGERS_TOTAL)], '#c8c0b0'),
            ('SysID (T05)', est_vals, '#1b6b5d'),
            ('Hidden Real', true_vals, '#d95d2b')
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
        for row_idx, (cqt, title) in enumerate(zip(cqts, row_titles), start = 1):
            ax = fig.add_subplot(grid[row_idx, :])
            spec = torch.log1p(cqt_gain * cqt[:, :t_show])
            vmax = max(1., torch.quantile(spec.reshape(-1), 0.995).item() if spec.max().item() > 0 else 1.)
            sns.heatmap(to_numpy(spec), cmap = 'magma', vmin = 0., vmax = vmax, cbar = False, xticklabels = False, ax = ax)
            ax.invert_yaxis()
            for g_bin in guide_bins:
                ax.axhline(g_bin, color = '#50e3c2', ls = '--', lw = 0.70, alpha = 0.60)
            ax.set_yticks([y + 0.5 for y in cqt_yticks])
            ax.set_yticklabels([note_names[i] for i in cqt_yticks], fontsize = 7.6, rotation = 0)
            ax.set(title = title, ylabel = 'Pitch')
            if row_idx == len(cqts):
                xticks = list(range(0, t_show, max(1, int(round(2. / CTRL_DT)))))
                ax.set_xticks(xticks)
                ax.set_xticklabels([f'{t * CTRL_DT:.0f}' for t in xticks], fontsize = 8., rotation = 0)
                ax.set_xlabel('Time (s)')

        return save_fig(fig, out_path)
