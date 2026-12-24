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
#     "mlx; sys_platform == 'darwin' and platform_machine == 'arm64'",
#     "mujoco>=3.12,<4",
#     "mujoco-warp-lucidrains-fork[mlx]; sys_platform == 'darwin' and platform_machine == 'arm64'",
#     "mujoco-warp-lucidrains-fork; sys_platform != 'darwin' or platform_machine != 'arm64'",
#     "numpy",
#     "opencv-python-headless",
#     "pillow",
#     "pydantic-ai-slim[openai,huggingface]",
#     "seaborn",
#     "supermimic-pytorch>=0.5.0",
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
import time
from pathlib import Path

import cv2
import fire
import torch

from humanhand2sim import BimanualShadowActorCritic, BipartiteContactHead, RealToSimAgent, SuperMimicCoTrainer
from humanhand2sim.humanhand2sim import (
    CTRL_DT,
    SimEditConfig,
    default,
    exists,
    format_models_table
)
from humanhand2sim.guitar import (
    GUITAR_CONTACT_SPEC,
    GUITAR_CRITIC_OBS_DIM,
    GUITAR_NOTE_NAMES,
    GUITAR_OBS_DIM,
    GUITAR_VISION_FOVY,
    N_GUITAR_ACT,
    N_GUITAR_FRETS,
    N_GUITAR_STRINGS,
    GuitarAudioJudge,
    GuitarDomainRandRange,
    GuitarPhysicsParams,
    GuitarRealRobotEnv,
    GuitarSchedule,
    GuitarSynthesizer,
    GuitarSysIDSolver,
    apply_guitar_proposal_to_edits,
    build_guitar_failure_digest,
    evaluate_guitar_in_sim,
    measure_guitar_sim_vs_real_gap,
    run_guitar_human2sim,
    train_guitar_bc,
    train_guitar_ppo
)
from humanhand2sim.viz import (
    crop_resize,
    draw_mediapipe_hands,
    log_eval_row,
    pack_eval_row,
    plot_audio_and_sysid,
    plot_main_and_ablations,
    save_3panel_human2sim,
    save_sync_video
)

# constants

# E2(0), A2(5), D3(10), G3(15), B3(19), E4(24), A4(29), E5(36)
CQT_YTICKS = (0, 5, 10, 15, 19, 24, 29, 36)
OPEN_STRING_BINS = (0, 5, 10, 15, 19, 24)       # 6 open classical guitar strings E2..E4

# stage & ablation schedules

def make_dr(xy, z, yaw, str_scale, hand_scale, finger_bias_std, latency = (1,), obs_noise = 0.0009, str_damp = None):
    return GuitarDomainRandRange(
        guitar_dx = xy,
        guitar_dy = xy,
        guitar_dz = z,
        guitar_yaw = yaw,
        string_stiffness_scale = str_scale,
        string_damping_scale = default(str_damp, str_scale),
        wrist_kp_scale = hand_scale,
        finger_kp_scale = hand_scale,
        hand_damping_scale = hand_scale,
        finger_bias_std = finger_bias_std,
        latency_choices = latency,
        obs_noise_std = obs_noise
    )

STAGE2_DR = make_dr(0.0025, 0.0020, 0.007, 0.28, 0.20, 0.018, latency = (0, 1), str_damp = 0.22)

RECURSIVE_ROUNDS = (
    dict(
        name = 'T03', label = 'recursive R1', identify_finger_bias = False, init_scale = 1.00,
        iters_offset = 0, lr = 7.5e-4, ent_coef = 0.00005, init_log_std = -1.90, final_log_std = None,
        dr = make_dr(0.0014, 0.0010, 0.0035, 0.12, 0.09, 0.022)
    ),
    dict(
        name = 'T04', label = 'recursive R2', identify_finger_bias = True, init_scale = 0.85,
        iters_offset = 20, lr = 6.0e-4, ent_coef = 0.00003, init_log_std = -2.00, final_log_std = None,
        dr = make_dr(0.0008, 0.0005, 0.0018, 0.06, 0.04, 0.006)
    ),
    dict(
        name = 'T05', label = 'recursive R3', identify_finger_bias = True, init_scale = 0.55,
        iters_offset = 40, lr = 4.2e-4, ent_coef = 0.00001, init_log_std = -2.10, final_log_std = -2.42, render = True,
        dr = make_dr(0.0005, 0.0003, 0.0010, 0.04, 0.03, 0.003)
    )
)

ABLATIONS = (
    dict(
        key = 'rl_from_scratch', code = 'Abl1', label = 'RL from scratch',
        use_prior = False, init_from = None, dr = STAGE2_DR, use_stage3_budget = False,
        lr = 5.5e-4, prior_weight = 0.00, ent_coef = 0.00150, init_log_std = -1.65,
        select_best = False, seed_offset = 501
    ),
    dict(
        key = 'rl_no_dr', code = 'Abl2', label = 'RL w/o DR',
        use_prior = True, init_from = 'bc', dr = GuitarDomainRandRange.zero(), use_stage3_budget = False,
        lr = 5.0e-4, prior_weight = 0.06, ent_coef = 0.00020, init_log_std = -2.15,
        select_best = False, seed_offset = 502
    ),
    dict(
        key = 'static_sim_rl', code = 'Abl3', label = 'Static Sim RL',
        use_prior = True, init_from = 't02', dr = STAGE2_DR, use_stage3_budget = True,
        lr = 4.0e-4, prior_weight = 0.02, ent_coef = 0.00008, init_log_std = -2.15,
        select_best = True, seed_offset = 503
    )
)

# helpers

def setup_guitar_task(data, clip_start_sec = 4.5, clip_duration_sec = 28.4, real_env_seed = 2026):
    capture = run_guitar_human2sim(
        data_dir = data, start_sec = clip_start_sec, duration_sec = clip_duration_sec, use_cache = True
    )
    audio_sig = capture.signals['audio']
    audio_judge = GuitarAudioJudge(
        audio_sig['cqt_real_37'], audio_sig['audio_wav'], capture.extracted_events, sr = audio_sig['sr']
    )
    sched = GuitarSchedule(
        capture.extracted_events, capture.fret_stop_world, capture.pluck_world,
        capture.a_retarget, capture.total_steps, use_human_prior = True
    )
    real_env = GuitarRealRobotEnv(
        capture.extracted_events, capture.total_steps, seed = real_env_seed
    )
    return capture, audio_sig, audio_judge, sched, real_env, GuitarPhysicsParams()

def draw_guitar_overlay(rgb, lh_lm, rh_lm, calib, width, height):
    x0, y0, x1, y1 = calib.crop_box
    img = crop_resize(rgb, calib.crop_box, width, height).copy()
    sx = width / max(1, x1 - x0)
    sy = height / max(1, y1 - y0)

    def to_pt(uv):
        return (int(round((uv[0] - x0) * sx)), int(round((uv[1] - y0) * sy)))

    # Soundhole rosette ring
    cv2.circle(img, to_pt(calib.soundhole_uv), max(8, int(round(calib.soundhole_rad_px * sx))), (60, 225, 235), 2, cv2.LINE_AA)

    # 6 strings spanning bridge -> ivory nut
    pu, pv = calib.string_perp_uv
    for s in range(N_GUITAR_STRINGS):
        off = (s - 2.5) * calib.string_pitch_px
        p0 = (calib.bridge_uv[0] + off * pu, calib.bridge_uv[1] + off * pv)
        p1 = (calib.nut_uv[0] + off * pu, calib.nut_uv[1] + off * pv)
        col = (255, 200, 70) if s < 3 else (225, 235, 255)
        cv2.line(img, to_pt(p0), to_pt(p1), col, 1, cv2.LINE_AA)

    # Ivory nut & 12 calibrated silver fretwires
    for k in range(N_GUITAR_FRETS + 1):
        fu, fv = calib.fret_u_px[k].item(), calib.fret_v_px[k].item()
        p0 = (fu - 2.8 * calib.string_pitch_px * pu, fv - 2.8 * calib.string_pitch_px * pv)
        p1 = (fu + 2.8 * calib.string_pitch_px * pu, fv + 2.8 * calib.string_pitch_px * pv)
        cv2.line(img, to_pt(p0), to_pt(p1), (255, 255, 255) if k == 0 else (240, 85, 210), 2 if k == 0 else 1, cv2.LINE_AA)

    return draw_mediapipe_hands(img, lh_lm, rh_lm, calib.crop_box, width, height)

def pack_guitar_param_bars(p):
    return [
        p.guitar_dx * 100., p.guitar_dy * 100., p.guitar_dz * 100.,
        p.string_stiffness_scale, p.wrist_kp_scale, p.finger_kp_scale,
        *(b * 10. for b in p.finger_bias)
    ]

# training: Human2Sim -> BC (T01) -> RL+DR (T02) -> Recursive Sim-to-Real (T03-T05) -> Ablations

def train(
    data = 'data',
    out = 'outputs_guitar',
    nworld = 256,
    stage2_iters = 75,
    stage3_iters = 90,
    realsim_model = 'mock:qwen2.5-72b',
    use_supermimic = True,
    supermimic_stop_frac = 0.40,
    use_vision = False,
    asymmetric_critic = True,
    critic_uses_vision = False,
    vision_size = (24, 32),
    vision_dim = 32,
    vision_depth = 2,
    vision_dim_out = 64,
    device = 'auto',
    use_contact_aux = False,
    use_contact_plan = False,
    contact_aux_weight = 0.20,
    contact_num_bins = 4,
    contact_bin_width = 5,
    contact_onset_only = True,
    contact_env_competitive = True,
    contact_aux_lr = 1e-3,
    resume = False,
    seed = 42,
    # clip & architecture
    clip_start_sec = 4.5,
    clip_duration_sec = 28.4,
    policy_hidden = 256,
    bc_epochs = 60,
    bc_lr = 3e-3,
    bc_log_std = -2.20,
    # RL & SysID
    ppo_horizon = 56,
    ppo_epochs = 3,
    stage2_lr = 6.5e-4,
    stage2_prior = 0.015,
    stage2_ent = 0.00008,
    stage2_log_std = -1.90,
    sysid_candidates = 96,
    sysid_generations = 6,
    real_env_seed = 2026,
    render_size = (480, 368)
):
    out_dir = Path(out)
    ckpt_dir = out_dir / 'checkpoints'
    out_dir.mkdir(parents = True, exist_ok = True)
    t_global = time.perf_counter()
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # human2sim capture & audio reference

    capture, audio_sig, audio_judge, sched, real_env, nominal_params = setup_guitar_task(
        data, clip_start_sec = clip_start_sec, clip_duration_sec = clip_duration_sec, real_env_seed = real_env_seed
    )
    calib = capture.calib
    num_notes = len(capture.extracted_events)
    duration_s = capture.total_steps * CTRL_DT
    shutil.copy2(audio_sig['wav_path'], out_dir / 'bach_bourree_real_human.wav')

    synth = GuitarSynthesizer(sample_rate = audio_sig['sr'])
    sound_ideal = audio_judge.evaluate_audio(
        synth.synthesize_ideal_events(capture.extracted_events, capture.total_steps)
    )

    h2s_metrics = dict(
        piece = 'J.S. Bach - Bourree in B minor (BWV 1002, Classical Guitar, Mario Zedog / Wikimedia Commons)',
        duration_s = round(duration_s, 2),
        frames_50fps = capture.total_steps,
        calib_score = round(calib.calib_score, 4),
        lh_det_pct = round(capture.lh_det_rate * 100., 2),
        rh_det_pct = round(capture.rh_det_rate * 100., 2),
        n_notes = num_notes,
        string_counts = capture.string_counts,
        polyphony_counts = capture.polyphony_counts,
        ideal_cqt_sim = round(sound_ideal.similarity, 4),
        ideal_chroma_sim = round(sound_ideal.metrics['chroma_sim'], 4),
        ideal_audio_wrong = sound_ideal.error_count
    )

    init_action = sched.event_init_a[0]
    realsim_agent = RealToSimAgent(model_spec = realsim_model)
    sysid = GuitarSysIDSolver(n_candidates = sysid_candidates, n_generations = sysid_generations)
    cotrainer = (
        SuperMimicCoTrainer.for_schedule(sched, stop_frac = supermimic_stop_frac)
        if (use_supermimic and not use_vision and not use_contact_plan) else None
    )
    critic_obs_dim = GUITAR_CRITIC_OBS_DIM if asymmetric_critic else GUITAR_OBS_DIM

    def make_policy(init_log_std = bc_log_std):
        return BimanualShadowActorCritic(
            obs_dim = GUITAR_OBS_DIM,
            critic_obs_dim = critic_obs_dim,
            act_dim = N_GUITAR_ACT,
            hidden = policy_hidden,
            init_log_std = init_log_std,
            use_vision = use_vision,
            vision_image_size = vision_size,
            vision_fovy = GUITAR_VISION_FOVY,
            vision_dim = vision_dim,
            vision_depth = vision_depth,
            vision_dim_out = vision_dim_out,
            critic_uses_vision = critic_uses_vision,
            contact_plan_spec = GUITAR_CONTACT_SPEC if use_contact_plan else None,
            plan_num_bins = contact_num_bins,
            plan_bin_width = contact_bin_width,
            plan_onset_only = contact_onset_only
        ).to(device)

    policy = make_policy(init_log_std = bc_log_std)
    contact_head = None
    if use_contact_aux:
        contact_head = BipartiteContactHead(
            ctx_dim = policy.dim_hidden,
            spec = GUITAR_CONTACT_SPEC,
            num_bins = contact_num_bins,
            bin_width = contact_bin_width,
            onset_only = contact_onset_only,
            env_competitive = contact_env_competitive,
            dim_action = policy.act_dim
        ).to(device)

    c_desc = (
        f'bipartite(aux={use_contact_aux}, plan={use_contact_plan}, comp={contact_env_competitive}, '
        f'{contact_num_bins}x{contact_bin_width}, w={contact_aux_weight})'
        if (use_contact_aux or use_contact_plan) else 'False'
    )
    print(
        f"Guitar Human2Sim: {duration_s:.1f}s ({num_notes} notes: {capture.string_counts}, "
        f"polyphony={capture.polyphony_counts}, "
        f"LH={capture.lh_det_rate * 100:.1f}%, RH={capture.rh_det_rate * 100:.1f}%, "
        f"calib={calib.calib_score:.3f}, ceiling={sound_ideal.similarity * 100:.1f}%)\n"
        f"Real->Sim Agent: {realsim_agent.resolved_label} (mocked={realsim_agent.is_mocked}) | "
        f"VisionSimba: {use_vision} | AsymCritic: {asymmetric_critic} ({critic_obs_dim}D) | "
        f"SuperMimic: {exists(cotrainer)} | Contact: {c_desc}",
        flush = True
    )

    # local stage helpers

    def cached(filename, run_fn):
        path = ckpt_dir / filename
        if resume and path.exists():
            print(f'  [Resume] loaded {path.name}', flush = True)
            return torch.load(path, map_location = 'cpu', weights_only = False)
        state = run_fn()
        path.parent.mkdir(parents = True, exist_ok = True)
        torch.save(state, path)
        return state

    def log_gtr(tag, sim_eval, report, sound, gap = None):
        log_eval_row(
            tag, num_notes, sim_eval, report, sound, gap = gap,
            phys_label = 'STRS', gap_key = 'string_rmse', gap_unit = 'mm', gap_fmt = '.2f'
        )

    def eval_policy(
        cur_policy, cur_sched, sim_params, test_name, *,
        eval_sim = True, measure_gap = False, render = False, wav_out = None, stereo_out = None
    ):
        rw, rh = render_size
        sim_eval = None
        if eval_sim:
            sim_eval = evaluate_guitar_in_sim(
                cur_policy, cur_sched, sim_params,
                gt_events = cur_sched.events,
                render_cameras = ('cam_hero', 'cam_top') if render else (),
                render_width = rw, render_height = rh, render_max_steps = capture.total_steps
            )
        report = real_env.evaluate(
            cur_policy.make_deploy_fn(cur_sched), init_action, test_name,
            render_hero = render, render_width = rw, render_height = rh, render_max_steps = capture.total_steps
        )
        gap = measure_guitar_sim_vs_real_gap(sim_params, report) if measure_gap else None
        sound = audio_judge(report, wav_out = wav_out, stereo_out = stereo_out)
        return sim_eval, report, gap, sound

    # stage 1: behavioral cloning (T01)

    def run_stage1():
        train_guitar_bc(policy, sched, epochs = bc_epochs, lr = bc_lr, seed = seed)
        sim_eval, report, _, sound = eval_policy(
            policy, sched, nominal_params, 'T01',
            wav_out = out_dir / 'bach_bourree_T01_imitation.wav',
            stereo_out = out_dir / 'compare_human_L_vs_robot_T01_R.wav'
        )
        return dict(weights = copy.deepcopy(policy.state_dict()), sim_eval = sim_eval, report = report, sound = sound)

    stage1 = cached('stage1_t01.pt', run_stage1)
    policy.load_state_dict(stage1['weights'])
    bc_weights = copy.deepcopy(policy.state_dict())
    log_gtr('T01 [Imitation/BC]', stage1['sim_eval'], stage1['report'], stage1['sound'])

    # stage 2: parallel Metal GPU RL + DR (T02)

    def run_stage2():
        train_guitar_ppo(
            policy, sched, nominal_params, STAGE2_DR,
            nworld = nworld, horizon = ppo_horizon, iters = stage2_iters, lr = stage2_lr,
            ppo_epochs = ppo_epochs, prior_weight = stage2_prior, ent_coef = stage2_ent,
            init_log_std = stage2_log_std, select_best_by_rew = True,
            supermimic_cotrainer = cotrainer, contact_head = contact_head,
            contact_aux_weight = contact_aux_weight, contact_aux_lr = contact_aux_lr,
            seed = seed + 1, log_prefix = 'Stage2-RL'
        )
        sim_eval, report, gap, sound = eval_policy(
            policy, sched, nominal_params, 'T02', measure_gap = True,
            wav_out = out_dir / 'bach_bourree_T02_rl_dr.wav'
        )
        return dict(
            weights = copy.deepcopy(policy.state_dict()),
            contact_head = copy.deepcopy(contact_head.state_dict()) if exists(contact_head) else None,
            sim_eval = sim_eval, report = report, gap = gap, sound = sound
        )

    stage2 = cached('stage2_t02.pt', run_stage2)
    policy.load_state_dict(stage2['weights'])
    if exists(contact_head) and exists(stage2.get('contact_head')):
        contact_head.load_state_dict(stage2['contact_head'])
    t02_weights = copy.deepcopy(policy.state_dict())
    log_gtr('T02 [RL + DR]', stage2['sim_eval'], stage2['report'], stage2['sound'], stage2['gap'])

    # stage 3: recursive Real-to-Sim (T03 -> T05)

    real_reports = [stage2['report']]
    edits = SimEditConfig(sched.n_events, default_target_ang = sched.target_str_depth)
    cur_params = nominal_params.copy()
    last_report = stage2['report']
    last_sound = stage2['sound']
    last_gap = stage2['gap']
    main_tests = [
        pack_eval_row('T01', 'retargeting', stage1['sim_eval'], stage1['report'], stage1['sound']),
        pack_eval_row('T02', 'RL + DR', stage2['sim_eval'], stage2['report'], stage2['sound'])
    ]
    sysid_trace = [dict(stage = 'T02 (Nominal)', **stage2['gap'], params = nominal_params.to_dict())]
    proposals = []
    sound_t05 = None

    for r_idx, spec in enumerate(RECURSIVE_ROUNDS, start = 1):
        def run_round():
            digest = build_guitar_failure_digest(
                r_idx, last_report, [last_sound], capture.extracted_events,
                capture.fret_stop_world, cur_params, last_gap
            )
            proposal = realsim_agent.propose(digest)
            next_edits = copy.deepcopy(edits)
            apply_guitar_proposal_to_edits(next_edits, proposal, verbose = True)

            next_params, _ = sysid.identify(
                real_reports, cur_params,
                identify_finger_bias = spec['identify_finger_bias'] or proposal.physics_prior.identify_finger_bias,
                init_scale = spec['init_scale'] * proposal.physics_prior.search_scale_mult,
                prioritize_gravity_sag = proposal.physics_prior.prioritize_gravity_sag,
                seed = seed + 10 * r_idx
            )
            dr_round = spec['dr'].scaled(proposal.recommended_dr_scale, latency_choices = (next_params.action_latency,))
            if exists(cotrainer):
                cotrainer.clear_buffer()

            train_guitar_ppo(
                policy, sched, next_params, dr_round,
                edits = next_edits, nworld = nworld, horizon = ppo_horizon,
                iters = stage3_iters + spec['iters_offset'], lr = spec['lr'], ppo_epochs = ppo_epochs,
                prior_weight = 0., ent_coef = spec['ent_coef'], init_log_std = spec['init_log_std'],
                final_log_std = spec.get('final_log_std'),
                select_best_in_sim = True, supermimic_cotrainer = cotrainer,
                contact_head = contact_head, contact_aux_weight = contact_aux_weight,
                contact_aux_lr = contact_aux_lr, contact_warmup_iters = 0,
                seed = seed + 100 + r_idx, log_prefix = f'Stage3-R{r_idx}'
            )
            is_final = spec['name'] == 'T05'
            sim_eval, report, gap, sound = eval_policy(
                policy, sched, next_params, spec['name'],
                measure_gap = True, render = spec.get('render', False),
                wav_out = out_dir / 'bach_bourree_T05_recursive_sim2real.wav' if is_final else None,
                stereo_out = out_dir / 'compare_human_L_vs_robot_T05_R.wav' if is_final else None
            )
            return dict(
                weights = copy.deepcopy(policy.state_dict()),
                contact_head = copy.deepcopy(contact_head.state_dict()) if exists(contact_head) else None,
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
        if exists(contact_head) and exists(ckpt.get('contact_head')):
            contact_head.load_state_dict(ckpt['contact_head'])
        cur_params = ckpt['cur_params']
        edits = ckpt['edits']
        last_report = ckpt['report']
        last_sound = ckpt['sound']
        last_gap = ckpt['gap']

        real_reports.append(last_report)
        proposals.append(ckpt['proposal_row'])
        log_gtr(f"{spec['name']} [{spec['label']}]", ckpt['sim_eval'], last_report, last_sound, last_gap)
        main_tests.append(pack_eval_row(spec['name'], spec['label'], ckpt['sim_eval'], last_report, last_sound))
        sysid_trace.append(dict(stage = f"{spec['name']} (Calib R{r_idx})", **last_gap, params = cur_params.to_dict()))

        if spec['name'] == 'T05':
            sound_t05 = last_sound
            wav_path = out_dir / 'bach_bourree_T05_recursive_sim2real.wav'
            triad_events = [ev for ev in capture.extracted_events if ev.chord_size >= 3]
            snap = triad_events[2].start_step + 1 if len(triad_events) > 2 else 180
            save_3panel_human2sim(
                capture.frames_rgb, capture.lh_lm21_px, capture.rh_lm21_px, calib.crop_box,
                lambda f, lh, rh, w, h: draw_guitar_overlay(f, lh, rh, calib, w, h),
                ckpt['sim_eval'].renders['cam_hero'],
                titles = (
                    '01  Real Classical Guitarist (Bach Bourree BWV 1002)',
                    f"02  MediaPipe + Fretboard Calib (Score {h2s_metrics['calib_score']:.2f})",
                    '03  Bimanual Shadow Hands Guitar (MuJoCo Warp)'
                ),
                png_path = out_dir / 'fig1_guitar_human2sim_pipeline.png',
                mp4_path = out_dir / 'guitar_human2sim_3panel_audio.mp4',
                audio_wav = wav_path,
                snap_step = snap
            )
            save_sync_video(
                last_report.rgb_hero, ckpt['sim_eval'].renders['cam_hero'],
                out_dir / 'guitar_real_vs_sim_sync_audio.mp4',
                audio_wav = wav_path,
                real_label = 'Real Shadow Guitar (T05)'
            )

    # controlled ablations

    sched_noprior = GuitarSchedule(
        capture.extracted_events, capture.fret_stop_world, capture.pluck_world,
        capture.a_retarget, capture.total_steps, use_human_prior = False
    )
    init_weights = dict(bc = bc_weights, t02 = t02_weights)
    stage3_budget = sum(stage3_iters + r['iters_offset'] for r in RECURSIVE_ROUNDS)
    ablations = dict()

    for spec in ABLATIONS:
        def run_ablation():
            ab_sched = sched if spec['use_prior'] else sched_noprior
            ab_policy = make_policy(init_log_std = spec['init_log_std'])
            if exists(spec['init_from']):
                ab_policy.load_state_dict(init_weights[spec['init_from']])

            train_guitar_ppo(
                ab_policy, ab_sched, nominal_params, spec['dr'],
                nworld = nworld, horizon = ppo_horizon,
                iters = stage3_budget if spec['use_stage3_budget'] else stage2_iters,
                lr = spec['lr'], ppo_epochs = ppo_epochs, prior_weight = spec['prior_weight'],
                ent_coef = spec['ent_coef'], init_log_std = spec['init_log_std'],
                select_best_by_rew = spec['select_best'], seed = seed + spec['seed_offset'],
                log_prefix = f"Abl-{spec['code']}"
            )
            sim_eval, report, _, sound = eval_policy(
                ab_policy, ab_sched, nominal_params, spec['code'], eval_sim = (spec['key'] == 'rl_no_dr')
            )
            return dict(sim_eval = sim_eval, report = report, sound = sound)

        ckpt = cached(f"abl_{spec['key']}.pt", run_ablation)
        ablations[spec['key']] = pack_eval_row(spec['code'], spec['label'], ckpt['sim_eval'], ckpt['report'], ckpt['sound'])
        log_gtr(f"{spec['code']} [{spec['label']}]", ckpt['sim_eval'], ckpt['report'], ckpt['sound'])

    # figures & results.json

    true_params = real_env.get_hidden_params_for_audit_only()
    plot_main_and_ablations(
        main_tests, ablations, num_notes, duration_s,
        sound_ideal.similarity, out_dir / 'fig2_guitar_human2sim_replication.png',
        title = 'Bimanual Shadow Hands Classical Guitar — Recursive Sim-to-Real',
        xlabel = f'Real-robot test (Bach Bourree BWV 1002 · {num_notes} notes · {duration_s:.1f}s)',
        phys_label = 'Real wrong (strings)',
        legend_loc = 'upper right'
    )
    plot_audio_and_sysid(
        sysid_trace, pack_guitar_param_bars(true_params), pack_guitar_param_bars(cur_params),
        audio_sig['cqt_real_37'], stage1['sound'], sound_t05,
        out_dir / 'fig3_guitar_audio_and_sysid.png',
        secondary_rmse_key = 'string_rmse',
        secondary_ylabel = 'String RMSE (mm)',
        stiff_param_label = 's_st',
        note_names = GUITAR_NOTE_NAMES,
        cqt_yticks = CQT_YTICKS,
        guide_bins = OPEN_STRING_BINS,
        row_titles = (
            'C1. Real Human Classical Guitarist Audio (Bach Bourree BWV 1002 · E2–E5 CQT)',
            f"C2. Shadow Hands Guitar T01 (BC) — Match {stage1['sound'].similarity * 100:.1f}% · Wrong {stage1['sound'].error_count}",
            f'C3. Shadow Hands Guitar T05 (Sim-to-Real) — Match {sound_t05.similarity * 100:.1f}% · Wrong {sound_t05.error_count}'
        ),
        max_steps = 760
    )

    total_elapsed = time.perf_counter() - t_global
    summary = dict(
        total_elapsed_s = round(total_elapsed, 1),
        nworld_metal_gpu = nworld,
        use_vision = bool(use_vision),
        asymmetric_critic = bool(asymmetric_critic),
        use_supermimic = bool(exists(cotrainer)),
        use_contact_aux = bool(use_contact_aux),
        use_contact_plan = bool(use_contact_plan),
        contact_config = dict(
            weight = contact_aux_weight, num_bins = contact_num_bins,
            bin_width = contact_bin_width, onset_only = contact_onset_only,
            env_competitive = contact_env_competitive
        ) if (use_contact_aux or use_contact_plan) else None,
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

# cli

def main(
    data = 'data',
    out = 'outputs_guitar',
    nworld = 256,
    stage2_iters = 75,
    stage3_iters = 90,
    realsim_model = 'mock:qwen2.5-72b',
    list_realsim_models = False,
    use_supermimic = True,
    use_vision = False,
    asymmetric_critic = True,
    use_contact_aux = False,
    use_contact_plan = False,
    resume = False,
    seed = 42,
    **kwargs
):
    if list_realsim_models:
        print(format_models_table())
        return
    train(
        data = data, out = out, nworld = nworld,
        stage2_iters = stage2_iters, stage3_iters = stage3_iters,
        realsim_model = realsim_model, use_supermimic = use_supermimic, use_vision = use_vision,
        asymmetric_critic = asymmetric_critic, use_contact_aux = use_contact_aux,
        use_contact_plan = use_contact_plan, resume = resume, seed = seed, **kwargs
    )

if __name__ == '__main__':
    fire.Fire(main)
