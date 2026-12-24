import math
import subprocess
import sys
import pytest

import mujoco

import torch
from torch import cat, zeros
from einops import rearrange, repeat
from torch_einops_utils import uniform
from torch_einops_utils.shape import assert_shape

from humanhand2sim import BimanualShadowActorCritic, RealToSimAgent, SignalJudge, SuperMimicCoTrainer
from humanhand2sim.humanhand2sim import (
    BatchedEngine,
    N_HAND_DOFS,
    PUBLIC_MODEL_PRESETS,
    SUBSTEPS,
    TEMPLATE_ENV,
    SimEditConfig,
    make_generator,
    resolve_model,
    to_engine_ctrl,
    to_numpy,
    to_tensor
)
from humanhand2sim.guitar import (
    DEFAULT_REAL_GUITAR_PARAMS,
    FRET_MUTE_LO,
    FRET_STOP_THRESH,
    GUITAR_CONTACT_SPEC,
    GUITAR_CRITIC_OBS_DIM,
    GUITAR_HAND_DOF_START,
    GUITAR_MIDI_END,
    GUITAR_MIDI_START,
    GUITAR_NEUTRAL_RH,
    GUITAR_OBS_DIM,
    GUITAR_STRING_OPEN_MIDI,
    GUITAR_VISION_FOVY,
    N_GUITAR_ACT,
    N_GUITAR_DOFS,
    N_GUITAR_FRETS,
    N_GUITAR_STRINGS,
    PLUCK_THRESH,
    GuitarAudioJudge,
    GuitarDomainRandRange,
    GuitarHandIK,
    GuitarKinematics,
    GuitarPPOTrainer,
    GuitarPhysicsParams,
    GuitarRealRobotEnv,
    GuitarSceneBuilder,
    GuitarSchedule,
    GuitarSynthesizer,
    apply_guitar_proposal_to_edits,
    apply_guitar_world_params_to_engine,
    build_guitar_failure_digest,
    build_guitar_model,
    enumerate_chord_voicings,
    evaluate_guitar_in_sim,
    extract_guitar_note_events_from_state,
    extract_guitar_physical_state,
    fret_stop_x_local,
    fret_wire_x_local,
    guitar_layout,
    guitar_synergy_2h_to_ctrl_40,
    measure_guitar_sim_vs_real_gap,
    run_guitar_human2sim,
    sample_guitar_world_params,
    train_guitar_bc,
    x_local_to_fret_and_buzz
)

# fixtures & helpers

@pytest.fixture(scope = 'module')
def guitar_model():
    return build_guitar_model()

@pytest.fixture(scope = 'module')
def guitar_capture():
    return run_guitar_human2sim(data_dir = 'data', start_sec = 4.5, duration_sec = 28.4, use_cache = True)

@pytest.fixture(scope = 'module')
def guitar_realsim_digest(guitar_capture):
    env = GuitarRealRobotEnv(guitar_capture.extracted_events, total_steps = 160, seed = 42)
    report = env.evaluate(open_loop(guitar_capture.a_retarget), guitar_capture.a_retarget[0], 'T02')
    nominal = GuitarPhysicsParams()
    gap = measure_guitar_sim_vs_real_gap(nominal, report)
    aud = guitar_capture.signals['audio']
    judge = GuitarAudioJudge(
        aud['cqt_real_37'][:, :160],
        aud['audio_wav'][: int(round(160 * 0.02 * aud['sr']))],
        [ev for ev in guitar_capture.extracted_events if ev.start_step < 160],
        sr = aud['sr']
    )
    return build_guitar_failure_digest(
        2, report, [judge(report)], guitar_capture.extracted_events,
        guitar_capture.fret_stop_world, nominal, gap
    )

def open_loop(actions):
    return lambda step, *_args: actions[step]

# fretboard acoustics, polyphonic voicing, kinematics & batched Metal guitar physics

def test_guitar_fretboard_acoustics_buzz_and_polyphonic_voicings():
    # Every fret 1..12 optimal landing X round-trips to exact fret with zero buzz
    for k in range(1, N_GUITAR_FRETS + 1):
        det_k, buzz = x_local_to_fret_and_buzz(fret_stop_x_local(k), 0.0044)
        assert det_k == k and buzz == 0.0

    # Landing far behind fretwire or shallow half-press triggers metallic fret buzz
    bad_x = 0.08 * fret_wire_x_local(3) + 0.92 * fret_wire_x_local(2)
    _, buzz_far = x_local_to_fret_and_buzz(bad_x, 0.0044)
    _, buzz_shallow = x_local_to_fret_and_buzz(fret_stop_x_local(3), 0.0020)
    assert buzz_far > 0.50 and buzz_shallow > 0.65

    # Every chromatic pitch E2..E5 and representative polyphonic Baroque triads find valid voicings
    for midi in range(GUITAR_MIDI_START, GUITAR_MIDI_END + 1):
        assert len(enumerate_chord_voicings((midi,))) >= 1
    for triad in ((47, 54, 59), (52, 58, 67), (42, 54, 61), (47, 55, 62)):
        voicings = enumerate_chord_voicings(triad)
        assert len(voicings) >= 1
        _, sf, lh_f, rh_f, _ = voicings[0]
        assert len({s for s, _ in sf}) == 3
        assert len(set(rh_f)) == 3

def test_bimanual_guitar_fk_matches_mujoco(guitar_model):
    data = mujoco.MjData(guitar_model)
    kin = GuitarKinematics(guitar_model)

    for act_idx in range(guitar_model.nu):
        assert int(guitar_model.actuator_trnid[act_idx, 0]) == GUITAR_HAND_DOF_START + act_idx

    q_hand = uniform((8, N_HAND_DOFS), -0.15, 0.45, generator = make_generator(7)).requires_grad_(True)
    fk_tips = kin(q_hand)
    assert_shape(fk_tips, '8 2 5 3')

    fk_tips.sum().backward()
    assert q_hand.grad is not None and torch.isfinite(q_hand.grad).all()

    tip_ids_np = to_numpy(kin.tip_geom_ids)
    for i in range(q_hand.shape[0]):
        data.qpos[:] = 0.
        data.qpos[GUITAR_HAND_DOF_START:] = to_numpy(q_hand[i])
        mujoco.mj_fwdPosition(guitar_model, data)
        assert (to_tensor(data.geom_xpos[tip_ids_np]) - fk_tips.detach()[i]).abs().max().item() < 1e-5

def test_bimanual_guitar_polyphonic_chords_mlx_vs_mujoco_c_contact_parity(guitar_model):
    ik = GuitarHandIK()
    lay = guitar_layout()
    kin = GuitarKinematics(guitar_model)
    engine = BatchedEngine(guitar_model, nworld = 1)
    data_c = mujoco.MjData(guitar_model)

    # Single note, two-voice counterpoint double stop, 3-note triads & high 7th-position double stop
    test_chords = (
        (66,),                  # F#4 single
        (47, 54),               # B2 + F#3 double stop
        (52, 58, 67),           # E3 + A#3 + G4 3-finger LH + 3-finger RH triad
        (47, 54, 59),           # B2 + F#3 + B3 Bm triad (2 fretted + 1 open string)
        (42, 54, 61),           # F#2 + F#3 + C#4 wide 5-string F#m triad
        (47, 55, 62),           # B2 + G3 + D4 G/B triad
        (62, 71),               # D4 + B4 7th-position same-fret stack
    )

    for midis in test_chords:
        _, sf, lh_f, rh_f, _ = enumerate_chord_voicings(midis)[0]
        lh_stops = [(s, f, lf) for (s, f), lf in zip(sf, lh_f) if f > 0]
        rh_plucks = [(s, rf) for (s, _), rf in zip(sf, rh_f)]
        a_lh = ik.solve_left_chord(lh_stops, model = guitar_model, layout = lay, settle_verify = True)
        a_rh = ik.solve_right_pluck(rh_plucks, model = guitar_model, layout = lay, settle_verify = True)
        ctrl_np = to_numpy(guitar_synergy_2h_to_ctrl_40(cat((a_lh, a_rh))))

        hover_lh = a_lh.clone(); hover_lh[2] = min(0.065, a_lh[2].item() + 0.022); hover_lh[10:14] = 0.14; hover_lh[14:18] = 0.15
        hover_rh = a_rh.clone(); hover_rh[2] = min(0.065, a_rh[2].item() + 0.022); hover_rh[9] = 0.12; hover_rh[10:14] = 0.14
        hover_ctrl = to_numpy(guitar_synergy_2h_to_ctrl_40(cat((hover_lh, hover_rh))))

        data_c.qpos[:] = 0.
        data_c.qvel[:] = 0.
        data_c.qpos[GUITAR_HAND_DOF_START:] = hover_ctrl
        engine.set_state(to_numpy(rearrange(to_tensor(data_c.qpos), 'd -> 1 d')), to_numpy(zeros((1, guitar_model.nv))))

        for _ in range(18):
            data_c.ctrl[:] = ctrl_np
            mujoco.mj_step(guitar_model, data_c, nstep = SUBSTEPS)
            engine.step(ctrl = to_engine_ctrl(ctrl_np[None]), substeps = SUBSTEPS)

        q_mlx, _ = engine.get_state()
        q_c = to_tensor(data_c.qpos)
        qf, qp = q_c[:N_GUITAR_STRINGS], q_c[N_GUITAR_STRINGS:N_GUITAR_DOFS]
        tips = kin(q_c[GUITAR_HAND_DOF_START:].unsqueeze(0))[0]

        stopped_s = {s for s in range(N_GUITAR_STRINGS) if qf[s].item() >= FRET_STOP_THRESH}
        plucked_s = {s for s in range(N_GUITAR_STRINGS) if qp[s].item() >= PLUCK_THRESH}
        exp_fret_s = {s for s, _, _ in lh_stops}
        exp_pluck_s = {s for s, _ in rh_plucks}

        assert stopped_s == exp_fret_s, f'midis {midis}: fret {stopped_s} != {exp_fret_s}'
        assert plucked_s == exp_pluck_s, f'midis {midis}: pluck {plucked_s} != {exp_pluck_s}'
        for s, f, lf in lh_stops:
            det_f, buzz = x_local_to_fret_and_buzz(tips[0, lf, 0].item(), qf[s].item())
            assert det_f == f and buzz < 0.15
        assert (q_c - to_tensor(q_mlx[0])).abs().max().item() < 3e-3

def test_bimanual_guitar_world_table_overrides_match_xml(guitar_model):
    modified = GuitarPhysicsParams(
        guitar_dx = 0.005,
        guitar_dy = -0.003,
        guitar_dz = -0.002,
        guitar_yaw = 0.012,
        string_stiffness_scale = 1.6,
        string_damping_scale = 1.4,
        wrist_kp_scale = 0.75,
        finger_kp_scale = 0.70,
        hand_damping_scale = 1.3
    )
    model_mod = build_guitar_model(params = modified)

    engine = BatchedEngine(guitar_model, nworld = 2)
    world_params = sample_guitar_world_params(modified, GuitarDomainRandRange.zero(), 2, gen = make_generator(0))
    apply_guitar_world_params_to_engine(engine, guitar_model, world_params)

    ctrl = zeros(N_HAND_DOFS)
    ctrl[0], ctrl[6], ctrl[7] = 0.01, 0.55, 0.45
    ctrl[20], ctrl[26] = -0.01, 0.55
    ctrl_batch = to_numpy(repeat(ctrl, 'u -> w u', w = 2))

    engine.set_state(to_numpy(zeros((2, guitar_model.nq))), to_numpy(zeros((2, guitar_model.nv))))
    data_mod = mujoco.MjData(model_mod)

    for _ in range(10):
        data_mod.ctrl[:] = to_numpy(ctrl)
        mujoco.mj_step(model_mod, data_mod, nstep = SUBSTEPS)
        engine.step(ctrl = to_engine_ctrl(ctrl_batch), substeps = SUBSTEPS)

    q_mlx, _ = engine.get_state()
    assert (to_tensor(data_mod.qpos) - to_tensor(q_mlx[0])).abs().max().item() < 1e-3

# jinja template & lazy librosa invariant

def test_guitar_jinja_template_and_lazy_librosa():
    check = [sys.executable, '-c', 'import sys, humanhand2sim; assert "librosa" not in sys.modules']
    assert subprocess.run(check, check = True).returncode == 0

    assert TEMPLATE_ENV.get_template('bimanual_shadow_guitar.xml.j2') is not None
    custom_xml = GuitarSceneBuilder(cam_hero = ((-0.12, -0.42, 0.70), (0., 0., 0.14))).build_xml()
    assert 'pos="-0.120 -0.420 0.700"' in custom_xml

# real classical guitarist human2sim, pure audio judge, anti-cheat, SysID & Real-to-Sim agent

def test_bimanual_guitar_real_video_human2sim_and_audio_judge(guitar_capture):
    audio_sig = guitar_capture.signals['audio']
    assert guitar_capture.calib.calib_score > 0.60
    assert guitar_capture.lh_det_rate > 0.92 and guitar_capture.rh_det_rate > 0.92
    assert len(guitar_capture.extracted_events) >= 95
    assert sum(cnt > 0 for cnt in guitar_capture.string_counts.values()) == N_GUITAR_STRINGS
    assert guitar_capture.polyphony_counts[2] >= 10 and guitar_capture.polyphony_counts[3] >= 5

    env = GuitarRealRobotEnv(guitar_capture.extracted_events, guitar_capture.total_steps, seed = 123)
    assert not hasattr(env, 'true_params') and not hasattr(env, '_true_params')

    judge = GuitarAudioJudge(
        audio_sig['cqt_real_37'], audio_sig['audio_wav'], guitar_capture.extracted_events, sr = audio_sig['sr']
    )
    assert isinstance(judge, SignalJudge) and judge.modality == 'audio'

    synth = GuitarSynthesizer(sample_rate = audio_sig['sr'])
    audio_ideal = synth.synthesize_ideal_events(guitar_capture.extracted_events, guitar_capture.total_steps)
    ideal_eval = judge.evaluate_audio(audio_ideal)
    assert ideal_eval.error_count <= 6 and ideal_eval.similarity > 0.76

    # Silent output fails pure-audio judge completely
    silent_eval = judge.evaluate_audio(torch.zeros_like(audio_ideal))
    assert silent_eval.similarity == 0. and silent_eval.error_count == len(guitar_capture.extracted_events)

def test_guitar_anti_cheat_no_pluck_slow_rest_open_strings_buzz_damping_and_causality(guitar_model, guitar_capture):
    ik = GuitarHandIK()
    lay = guitar_layout()
    a_lh = ik.solve_left_chord([(1, 2, 1)], model = guitar_model, layout = lay, settle_verify = False)   # B2 (A2 fret 2)
    ctrl_lh = guitar_synergy_2h_to_ctrl_40(cat((a_lh, GUITAR_NEUTRAL_RH)))

    # 1. Firm LH fretting with ZERO RH pluck -> ZERO sound
    q_nopluck = zeros((40, guitar_model.nq))
    q_nopluck[:, GUITAR_HAND_DOF_START:] = ctrl_lh
    q_nopluck[:, 1] = 0.0046
    phys_nopluck = extract_guitar_physical_state(q_nopluck)
    assert len(phys_nopluck['plucks']) == 0
    assert GuitarSynthesizer().synthesize_from_state(phys_nopluck).abs().max().item() == 0.

    # 2. Slow RH finger rest (below PLUCK_VEL_MIN) -> ZERO pluck (mutes instead of sounding)
    q_slow = q_nopluck.clone()
    for t in range(40):
        q_slow[t, N_GUITAR_STRINGS + 1] = min(0.0040, 0.00025 * t)      # 0.0125 m/s < 0.045 m/s
    phys_slow = extract_guitar_physical_state(q_slow)
    assert len(phys_slow['plucks']) == 0

    # 3. Crisp RH pluck with clean LH stop -> clean B2 (MIDI 47); lifting LH -> open A2 (MIDI 45); half-press -> muted/buzz
    q_clean = q_nopluck.clone()
    q_clean[10:13, N_GUITAR_STRINGS + 1] = 0.0045
    phys_clean = extract_guitar_physical_state(q_clean)
    assert len(phys_clean['plucks']) == 1
    assert phys_clean['plucks'][0]['midi'] == 47 and phys_clean['plucks'][0]['buzz'] < 0.15
    assert extract_guitar_note_events_from_state(phys_clean) == [(10, 47 - GUITAR_MIDI_START)]

    # Open string (no LH fret stop) plays A2 (45), NOT B2 (47)
    q_open = q_clean.clone()
    q_open[:, 1] = 0.0
    phys_open = extract_guitar_physical_state(q_open)
    assert phys_open['plucks'][0]['midi'] == GUITAR_STRING_OPEN_MIDI[1]

    # Half-pressed LH graze (1.8 mm) -> accidentally muted / metallic fret buzz -> rejected cleanly
    q_muted = q_clean.clone()
    q_muted[:, 1] = 0.5 * (FRET_MUTE_LO + FRET_STOP_THRESH)
    phys_muted = extract_guitar_physical_state(q_muted)
    assert phys_muted['plucks'][0]['lh_muted'] is True
    assert len(extract_guitar_note_events_from_state(phys_muted)) == 0

    # 4. RH resting finger lingering after pluck audibly damps string sustain vs crisp release
    q_lingering = q_clean.clone()
    q_lingering[10:35, N_GUITAR_STRINGS + 1] = 0.0038
    phys_linger = extract_guitar_physical_state(q_lingering)
    assert phys_linger['ring_env'][24, 1].item() < 0.15 * phys_clean['ring_env'][24, 1].item()

    # 5. Pure-audio judge rejects unfretted open-string-only strumming across the full Bach piece
    aud = guitar_capture.signals['audio']
    judge = GuitarAudioJudge(
        aud['cqt_real_37'], aud['audio_wav'], guitar_capture.extracted_events, sr = aud['sr']
    )
    synth = GuitarSynthesizer(sample_rate = aud['sr'])
    q_open_full = zeros((guitar_capture.total_steps, guitar_model.nq))
    for ev in guitar_capture.extracted_events:
        q_open_full[ev.start_step : min(guitar_capture.total_steps, ev.start_step + 3), N_GUITAR_STRINGS + ev.string_idx] = 0.0045
    open_eval = judge.evaluate_audio(synth.synthesize(q_open_full))
    assert open_eval.f1 < 0.35

    # 6. Strict 100% causality (zero future lookahead in extract_guitar_physical_state)
    q_future = q_clean.clone()
    q_future[20:, :N_GUITAR_DOFS] = 0.0050
    phys_fut = extract_guitar_physical_state(q_future)
    assert (phys_clean['ring_env'][:20] - phys_fut['ring_env'][:20]).abs().max().item() == 0.
    assert (phys_clean['buzz'][:20] - phys_fut['buzz'][:20]).abs().max().item() == 0.
    assert [p for p in phys_clean['plucks'] if p['step'] < 20] == [p for p in phys_fut['plucks'] if p['step'] < 20]

def test_guitar_sysid_exact_timestamp_alignment(guitar_capture):
    env = GuitarRealRobotEnv(guitar_capture.extracted_events, total_steps = 160, seed = 42)
    report = env.evaluate(open_loop(guitar_capture.a_retarget), guitar_capture.a_retarget[0], 'Align')

    gap_true = measure_guitar_sim_vs_real_gap(DEFAULT_REAL_GUITAR_PARAMS, report)
    assert gap_true['hand_rmse'] < 1e-4 and gap_true['string_rmse'] < 1e-4
    assert measure_guitar_sim_vs_real_gap(GuitarPhysicsParams(), report)['hand_rmse'] > 0.02

@pytest.mark.parametrize('preset', ('qwen2.5-72b', 'llama-3.3-70b', 'deepseek-r1', 'ollama-qwen'))
def test_pydantic_ai_realsim_agent_guitar_presets(guitar_capture, guitar_realsim_digest, preset):
    assert preset in PUBLIC_MODEL_PRESETS
    _, label, mocked = resolve_model(preset)
    assert not mocked and len(label) > 0

    agent = RealToSimAgent(f'mock:{preset}')
    proposal = agent.propose(guitar_realsim_digest)
    assert agent.is_mocked
    assert len(proposal.sim_edits) > 0

    edits = SimEditConfig(len(guitar_capture.extracted_events), default_target_ang = 0.0046)
    applied = apply_guitar_proposal_to_edits(edits, proposal, verbose = False)
    assert applied['events_edited'] > 0 and edits.event_sample_weight.max().item() > 1.

def test_pydantic_ai_realsim_agent_guitar_test_model(guitar_realsim_digest):
    assert RealToSimAgent('test').propose(guitar_realsim_digest).physics_prior is not None

@pytest.mark.parametrize('use_contact_aux,use_contact_plan', ((True, False), (False, True)))
def test_guitar_vision_asym_bipartite_and_deploy_rollout(guitar_capture, use_contact_aux, use_contact_plan):
    short_steps = 36
    short_events = [ev for ev in guitar_capture.extracted_events if ev.start_step < short_steps - 4][:3]
    sched = GuitarSchedule(
        short_events, guitar_capture.fret_stop_world, guitar_capture.pluck_world,
        guitar_capture.a_retarget[:short_steps], short_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(
        obs_dim = GUITAR_OBS_DIM, critic_obs_dim = GUITAR_CRITIC_OBS_DIM, act_dim = N_GUITAR_ACT, hidden = 48,
        use_vision = True, vision_image_size = (16, 24), vision_fovy = GUITAR_VISION_FOVY,
        vision_dim = 16, vision_depth = 1, vision_dim_proj = 8, vision_dim_out = 32,
        contact_plan_spec = GUITAR_CONTACT_SPEC if use_contact_plan else None,
        plan_dim_hidden = 32, plan_num_bins = 3, plan_bin_width = 3
    )
    bc_res = train_guitar_bc(policy, sched, epochs = 2, planner_epochs = 2, num_worlds = 2, batch_size = 32, seed = 4)
    assert math.isfinite(bc_res['bc_mse'])

    trainer = GuitarPPOTrainer(
        policy, sched, GuitarPhysicsParams(), GuitarDomainRandRange(guitar_dx = 0.003, guitar_dy = 0.003),
        nworld = 4, horizon = 12, ppo_epochs = 1, minibatch = 24,
        use_contact_aux = use_contact_aux, contact_num_bins = 3, contact_bin_width = 3,
        contact_warmup_iters = 1, verbose = False, seed = 25
    )
    res = trainer.train(iters = 2)
    assert trainer.asymmetric_critic and trainer.vis_rig is not None
    assert all(math.isfinite(row['contact_loss']) for row in res['history'])

    sim_eval = evaluate_guitar_in_sim(policy, sched, GuitarPhysicsParams())
    assert sim_eval.qpos.shape[0] == short_steps
    real_env = GuitarRealRobotEnv(short_events, short_steps, seed = 99)
    report = real_env.evaluate(policy.make_deploy_fn(sched), sched.event_init_a[0], 'guitar_bip_smoke')
    assert report.string_q.shape == (short_steps, N_GUITAR_DOFS)

def test_guitar_supermimic_cotrainer(guitar_capture):
    short_steps = 36
    short_events = [ev for ev in guitar_capture.extracted_events if ev.start_step < short_steps - 4][:3]
    sched = GuitarSchedule(
        short_events, guitar_capture.fret_stop_world, guitar_capture.pluck_world,
        guitar_capture.a_retarget[:short_steps], short_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(
        obs_dim = GUITAR_OBS_DIM, critic_obs_dim = GUITAR_CRITIC_OBS_DIM, act_dim = N_GUITAR_ACT, hidden = 64
    )
    cotrainer = SuperMimicCoTrainer.for_schedule(
        sched, num_members = 2, wm_hiddens = (64, 64), wm_horizon = 4, wm_updates = 2, wm_warmup_updates = 2,
        wm_batch_size = 16, wm_loss_gate = 10., bptt_horizon = 4, bptt_updates = 2, bptt_batch_size = 16,
        warmup_iters = 0, stop_frac = 1.
    )
    trainer = GuitarPPOTrainer(
        policy, sched, GuitarPhysicsParams(), GuitarDomainRandRange(guitar_dx = 0.002, guitar_dy = 0.002),
        nworld = 8, horizon = 12, ppo_epochs = 1, minibatch = 32,
        supermimic_cotrainer = cotrainer, verbose = False, seed = 11
    )
    res = trainer.train(iters = 2)
    assert all(row['bptt_active'] for row in res['history'])
    assert all(math.isfinite(row['wm_loss']) and math.isfinite(row['bptt_cos']) for row in res['history'])
