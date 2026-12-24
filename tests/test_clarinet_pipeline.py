import math
import subprocess
import sys
import pytest

import mujoco

import torch
from torch import cat, full, zeros
from einops import rearrange, repeat
from torch_einops_utils import uniform
from torch_einops_utils.shape import assert_shape

from humanhand2sim import BimanualShadowActorCritic, RealToSimAgent, SignalJudge, SuperMimicCoTrainer
from humanhand2sim.humanhand2sim import (
    BatchedEngine,
    N_ACT,
    N_HAND_DOFS,
    PUBLIC_MODEL_PRESETS,
    SUBSTEPS,
    TEMPLATE_ENV,
    SimEditConfig,
    make_generator,
    resolve_model,
    synergy_2h_to_ctrl_40,
    to_engine_ctrl,
    to_numpy,
    to_tensor
)
from humanhand2sim.clarinet import (
    CLARINET_CONTACT_SPEC,
    CLARINET_CRITIC_OBS_DIM,
    CLARINET_HAND_DOF_START,
    CLARINET_MIDI_END,
    CLARINET_MIDI_START,
    CLARINET_NEUTRAL_LH,
    CLARINET_NEUTRAL_RH,
    CLARINET_OBS_DIM,
    CLARINET_VISION_FOVY,
    DEFAULT_REAL_CLARINET_PARAMS,
    KEY_LEAK_HI,
    KEY_LEAK_LO,
    KEY_SEAL_THRESH,
    N_CLARINET_KEYS,
    ClarinetAudioJudge,
    ClarinetDomainRandRange,
    ClarinetHandIK,
    ClarinetKinematics,
    ClarinetPPOTrainer,
    ClarinetPhysicsParams,
    ClarinetRealRobotEnv,
    ClarinetSceneBuilder,
    ClarinetSchedule,
    ClarinetSynthesizer,
    apply_clarinet_proposal_to_edits,
    apply_clarinet_world_params_to_engine,
    build_clarinet_failure_digest,
    build_clarinet_model,
    evaluate_clarinet_in_sim,
    extract_clarinet_note_events_from_state,
    extract_clarinet_physical_state,
    keys_to_clarinet_midi,
    measure_clarinet_sim_vs_real_gap,
    midi_to_clarinet_fingering,
    run_clarinet_human2sim,
    sample_clarinet_world_params,
    train_clarinet_bc
)

# fixtures & helpers

@pytest.fixture(scope = 'module')
def clarinet_model():
    return build_clarinet_model()

@pytest.fixture(scope = 'module')
def clarinet_capture():
    return run_clarinet_human2sim(data_dir = 'data', start_sec = 1.8, duration_sec = 28.4, use_cache = True)

@pytest.fixture(scope = 'module')
def clarinet_realsim_digest(clarinet_capture):
    env = ClarinetRealRobotEnv(
        clarinet_capture.extracted_events, clarinet_capture.breath_env, total_steps = 160, seed = 42
    )
    report = env.evaluate(open_loop(clarinet_capture.a_retarget), clarinet_capture.a_retarget[0], 'T02')
    nominal = ClarinetPhysicsParams()
    gap = measure_clarinet_sim_vs_real_gap(nominal, report)
    aud = clarinet_capture.signals['audio']
    judge = ClarinetAudioJudge(
        aud['cqt_real_33'][:, :160],
        aud['audio_wav'][: int(round(160 * 0.02 * aud['sr']))],
        [ev for ev in clarinet_capture.extracted_events if ev.start_step < 160],
        sr = aud['sr']
    )
    return build_clarinet_failure_digest(
        2, report, [judge(report)], clarinet_capture.extracted_events,
        clarinet_capture.key_pos_world, nominal, gap
    )

def open_loop(actions):
    return lambda step, *_args: actions[step]

# Boehm acoustics, kinematics & batched Metal clarinet physics

def test_boehm_clarinet_chromatic_acoustics_and_first_open_hole_law():
    # Every chromatic concert pitch D3 (50) .. Bb5 (82) round-trips cleanly through the physical Boehm venting law
    for midi in range(CLARINET_MIDI_START, CLARINET_MIDI_END + 1):
        mask, _ = midi_to_clarinet_fingering(midi)
        assert keys_to_clarinet_midi(mask) == midi

    # Verify cylindrical closed-pipe 12th overblow (+19 semitones) on every chalumeau fingering D3..Eb4
    for midi in range(50, 64):
        chal_mask, _ = midi_to_clarinet_fingering(midi)
        clar_mask = (1, *chal_mask[1:])
        assert keys_to_clarinet_midi(clar_mask) == midi + 19

    # Verify first-open-hole venting law: lifting R2 (index 8) in a C5 chord vents at R2 -> plays E5 instead of C5
    c5_mask = list(midi_to_clarinet_fingering(72)[0])
    c5_mask[8] = 0
    assert keys_to_clarinet_midi(c5_mask) == 76     # Concert E5

def test_bimanual_clarinet_fk_matches_mujoco(clarinet_model):
    data = mujoco.MjData(clarinet_model)
    kin = ClarinetKinematics(clarinet_model)

    for act_idx in range(clarinet_model.nu):
        assert int(clarinet_model.actuator_trnid[act_idx, 0]) == CLARINET_HAND_DOF_START + act_idx

    q_hand = uniform((8, N_HAND_DOFS), -0.15, 0.45, generator = make_generator(7)).requires_grad_(True)
    fk_tips = kin(q_hand)
    assert_shape(fk_tips, '8 2 5 3')

    fk_tips.sum().backward()
    assert q_hand.grad is not None and torch.isfinite(q_hand.grad).all()

    tip_ids_np = to_numpy(kin.tip_geom_ids)
    for i in range(q_hand.shape[0]):
        data.qpos[:] = 0.
        data.qpos[CLARINET_HAND_DOF_START:] = to_numpy(q_hand[i])
        mujoco.mj_fwdPosition(clarinet_model, data)
        assert (to_tensor(data.geom_xpos[tip_ids_np]) - fk_tips.detach()[i]).abs().max().item() < 1e-5

def test_bimanual_clarinet_chords_mlx_vs_mujoco_c_contact_parity(clarinet_model):
    ik = ClarinetHandIK()
    engine = BatchedEngine(clarinet_model, nworld = 1)
    data_c = mujoco.MjData(clarinet_model)
    open_ctrl = to_numpy(synergy_2h_to_ctrl_40(cat((CLARINET_NEUTRAL_LH, CLARINET_NEUTRAL_RH))))

    # Test representative chords across all 3 registers + break crossing + all 4 thumb states + both RH pinky keys
    test_midis = (
        65,     # F4  (open tube)
        67,     # G4  (throat A_KEY)
        68,     # Ab4 (throat A_KEY + REG only)
        62,     # D4  (chalumeau TH only + L1)
        69,     # A4  (clarion break 9 keys incl. REG+TH+R4_LOW)
        71,     # B4  (clarion 9 keys incl. L4_CS)
        72,     # C5  (clarion 8 keys)
        73,     # C#5 (clarion 9 keys incl. R4_EB)
        74,     # D5  (clarion 7 keys)
        76,     # E5  (clarion 6 keys)
        78,     # F#5 (clarion 6 keys LH only)
        79,     # G5  (clarion 4 keys)
    )

    for midi in test_midis:
        mask, _ = midi_to_clarinet_fingering(midi)
        target_set = {i for i, v in enumerate(mask) if v}
        act = ik.solve_chord(mask, model = clarinet_model, settle_verify = True)
        ctrl_np = to_numpy(synergy_2h_to_ctrl_40(act))

        data_c.qpos[:] = 0.
        data_c.qvel[:] = 0.
        data_c.qpos[CLARINET_HAND_DOF_START:] = open_ctrl
        engine.set_state(to_numpy(rearrange(to_tensor(data_c.qpos), 'd -> 1 d')), to_numpy(zeros((1, clarinet_model.nv))))

        for _ in range(18):
            data_c.ctrl[:] = ctrl_np
            mujoco.mj_step(clarinet_model, data_c, nstep = SUBSTEPS)
            engine.step(ctrl = to_engine_ctrl(ctrl_np[None]), substeps = SUBSTEPS)

        q_mlx, _ = engine.get_state()
        q_c = to_tensor(data_c.qpos)
        qk = q_c[:N_CLARINET_KEYS]
        sealed = {i for i in range(N_CLARINET_KEYS) if qk[i].item() >= KEY_SEAL_THRESH}
        leaks = {i for i in range(N_CLARINET_KEYS) if KEY_LEAK_LO <= qk[i].item() < KEY_SEAL_THRESH}

        assert sealed == target_set, f'midi {midi}: got sealed {sealed}, expected {target_set}'
        assert len(leaks) == 0, f'midi {midi}: unexpected half-hole leaks {leaks}'
        assert keys_to_clarinet_midi([i in sealed for i in range(N_CLARINET_KEYS)]) == midi
        assert (q_c - to_tensor(q_mlx[0])).abs().max().item() < 3e-3

def test_bimanual_clarinet_world_table_overrides_match_xml(clarinet_model):
    modified = ClarinetPhysicsParams(
        clarinet_dx = 0.005,
        clarinet_dy = -0.003,
        clarinet_dz = -0.002,
        clarinet_yaw = 0.012,
        key_stiffness_scale = 1.6,
        key_damping_scale = 1.4,
        wrist_kp_scale = 0.75,
        finger_kp_scale = 0.70,
        hand_damping_scale = 1.3
    )
    model_mod = build_clarinet_model(params = modified)

    engine = BatchedEngine(clarinet_model, nworld = 2)
    world_params = sample_clarinet_world_params(modified, ClarinetDomainRandRange.zero(), 2, gen = make_generator(0))
    apply_clarinet_world_params_to_engine(engine, clarinet_model, world_params)

    ctrl = zeros(N_HAND_DOFS)
    ctrl[0], ctrl[6] = 0.01, 0.55
    ctrl[20], ctrl[26] = -0.01, 0.55
    ctrl_batch = to_numpy(repeat(ctrl, 'u -> w u', w = 2))

    engine.set_state(to_numpy(zeros((2, clarinet_model.nq))), to_numpy(zeros((2, clarinet_model.nv))))
    data_mod = mujoco.MjData(model_mod)

    for _ in range(10):
        data_mod.ctrl[:] = to_numpy(ctrl)
        mujoco.mj_step(model_mod, data_mod, nstep = SUBSTEPS)
        engine.step(ctrl = to_engine_ctrl(ctrl_batch), substeps = SUBSTEPS)

    q_mlx, _ = engine.get_state()
    assert (to_tensor(data_mod.qpos) - to_tensor(q_mlx[0])).abs().max().item() < 1e-3

# jinja template & lazy librosa invariant

def test_clarinet_jinja_template_and_lazy_librosa():
    check = [sys.executable, '-c', 'import sys, humanhand2sim; assert "librosa" not in sys.modules']
    assert subprocess.run(check, check = True).returncode == 0

    assert TEMPLATE_ENV.get_template('bimanual_shadow_clarinet.xml.j2') is not None
    custom_xml = ClarinetSceneBuilder(cam_hero = ((-0.20, -0.40, 0.60), (0., 0., 0.12))).build_xml()
    assert 'pos="-0.200 -0.400 0.600"' in custom_xml

# real clarinetist human2sim, pure audio judge, anti-cheat, SysID & Real-to-Sim agent

def test_bimanual_clarinet_real_video_human2sim_and_audio_judge(clarinet_capture):
    audio_sig = clarinet_capture.signals['audio']
    assert clarinet_capture.calib.calib_score > 0.55
    assert clarinet_capture.lh_det_rate > 0.90 and clarinet_capture.rh_det_rate > 0.90
    assert len(clarinet_capture.extracted_events) >= 75
    assert clarinet_capture.break_crossings >= 4

    env = ClarinetRealRobotEnv(
        clarinet_capture.extracted_events, clarinet_capture.breath_env, clarinet_capture.total_steps, seed = 123
    )
    assert not hasattr(env, 'true_params') and not hasattr(env, '_true_params')

    judge = ClarinetAudioJudge(
        audio_sig['cqt_real_33'], audio_sig['audio_wav'], clarinet_capture.extracted_events, sr = audio_sig['sr']
    )
    assert isinstance(judge, SignalJudge) and judge.modality == 'audio'

    synth = ClarinetSynthesizer(sample_rate = audio_sig['sr'])
    audio_ideal = synth.synthesize_ideal_events(
        clarinet_capture.extracted_events, clarinet_capture.breath_env, clarinet_capture.total_steps
    )
    ideal_eval = judge.evaluate_audio(audio_ideal)
    assert ideal_eval.error_count == 0 and ideal_eval.similarity > 0.78

    # Silent output fails pure-audio judge completely
    silent_eval = judge.evaluate_audio(torch.zeros_like(audio_ideal))
    assert silent_eval.similarity == 0. and silent_eval.error_count == len(clarinet_capture.extracted_events)

def test_clarinet_anti_cheat_breath_leaks_register_open_hands_and_causality(clarinet_model, clarinet_capture):
    # 1. Zero breath produces ZERO sound even when all clarinet keys are firmly sealed
    q_c5 = zeros((40, clarinet_model.nq))
    c5_mask = midi_to_clarinet_fingering(72)[0]
    for k, on in enumerate(c5_mask):
        if on:
            q_c5[:, k] = 0.0048
    phys_nobreath = extract_clarinet_physical_state(q_c5, zeros(40))
    assert phys_nobreath['reed_amp'].max().item() == 0.
    assert ClarinetSynthesizer().synthesize_from_state(phys_nobreath).abs().max().item() == 0.

    # 2. Clean C5 chord with steady breath sounds cleanly; lifting R2 vents to E5; half-hole leak causes reed squeak
    breath_on = full((40,), 0.85)
    phys_clean = extract_clarinet_physical_state(q_c5, breath_on)
    assert phys_clean['squeak'].max().item() < 0.05
    assert int(phys_clean['midi'][10].item()) == 72
    assert len(extract_clarinet_note_events_from_state(phys_clean)) >= 1

    # Single upstream hole lifted -> wrong higher pitch (E5 = 76)
    q_vent = q_c5.clone()
    q_vent[:, 8] = 0.0
    phys_vent = extract_clarinet_physical_state(q_vent, breath_on)
    assert int(phys_vent['midi'][10].item()) == 76

    # Missing register key -> drops exact 12th (-19 semitones: C5=72 -> F3=53)
    q_noreg = q_c5.clone()
    q_noreg[:, 0] = 0.0
    phys_noreg = extract_clarinet_physical_state(q_noreg, breath_on)
    assert int(phys_noreg['midi'][10].item()) == 53

    # Half-hole partial seal leak (1.8 mm) -> turbulent reed squeak kills clean note & fails pure-audio judge
    q_leak = q_c5.clone()
    q_leak[:, 8] = 0.5 * (KEY_LEAK_LO + KEY_LEAK_HI)
    phys_leak = extract_clarinet_physical_state(q_leak, breath_on)
    assert phys_leak['squeak'][5:].mean().item() > 0.70
    assert len(extract_clarinet_note_events_from_state(phys_leak)) == 0

    # Verify ClarinetAudioJudge rejects leaky squeak AND open/untrained hands strictly from sound
    aud = clarinet_capture.signals['audio']
    judge = ClarinetAudioJudge(
        aud['cqt_real_33'], aud['audio_wav'], clarinet_capture.extracted_events, sr = aud['sr']
    )
    synth = ClarinetSynthesizer(sample_rate = aud['sr'])

    q_open_full = zeros((clarinet_capture.total_steps, clarinet_model.nq))
    phys_open = extract_clarinet_physical_state(q_open_full, clarinet_capture.breath_env)
    open_eval = judge.evaluate_audio(synth.synthesize_from_state(phys_open))
    assert open_eval.f1 < 0.10 and open_eval.metrics['hit_notes'] == 0

    # Full-piece half-hole squeak fails pure-audio judge
    q_squeak_full = zeros((clarinet_capture.total_steps, clarinet_model.nq))
    for ev in clarinet_capture.extracted_events:
        t0, t1 = ev.start_step, min(clarinet_capture.total_steps, ev.start_step + ev.hold_steps)
        for k, on in enumerate(ev.key_mask):
            if on:
                q_squeak_full[t0:t1, k] = 0.0048
        q_squeak_full[t0:t1, 4] = 0.0018            # half-sealed L2 squeak
    phys_sq = extract_clarinet_physical_state(q_squeak_full, clarinet_capture.breath_env)
    sq_eval = judge.evaluate_audio(synth.synthesize_from_state(phys_sq))
    assert sq_eval.f1 < 0.15 and sq_eval.similarity < 0.55

    # 3. Strict 100% causality (zero future lookahead in extract_clarinet_physical_state)
    q_future = q_c5.clone()
    q_future[20:, :N_CLARINET_KEYS] = 0.0
    phys_fut = extract_clarinet_physical_state(q_future, breath_on)
    assert (phys_clean['reed_amp'][:20] - phys_fut['reed_amp'][:20]).abs().max().item() == 0.
    assert (phys_clean['freq_hz'][:20] - phys_fut['freq_hz'][:20]).abs().max().item() == 0.
    assert (phys_clean['squeak'][:20] - phys_fut['squeak'][:20]).abs().max().item() == 0.

def test_clarinet_sysid_exact_timestamp_alignment(clarinet_capture):
    env = ClarinetRealRobotEnv(
        clarinet_capture.extracted_events, clarinet_capture.breath_env, total_steps = 160, seed = 42
    )
    report = env.evaluate(open_loop(clarinet_capture.a_retarget), clarinet_capture.a_retarget[0], 'Align')

    gap_true = measure_clarinet_sim_vs_real_gap(DEFAULT_REAL_CLARINET_PARAMS, report)
    assert gap_true['hand_rmse'] < 1e-4 and gap_true['key_rmse'] < 1e-4
    assert measure_clarinet_sim_vs_real_gap(ClarinetPhysicsParams(), report)['hand_rmse'] > 0.02

@pytest.mark.parametrize('preset', ('qwen2.5-72b', 'llama-3.3-70b', 'deepseek-r1', 'ollama-qwen'))
def test_pydantic_ai_realsim_agent_clarinet_presets(clarinet_capture, clarinet_realsim_digest, preset):
    assert preset in PUBLIC_MODEL_PRESETS
    _, label, mocked = resolve_model(preset)
    assert not mocked and len(label) > 0

    agent = RealToSimAgent(f'mock:{preset}')
    proposal = agent.propose(clarinet_realsim_digest)
    assert agent.is_mocked
    assert len(proposal.sim_edits) > 0

    edits = SimEditConfig(len(clarinet_capture.extracted_events), default_target_ang = 0.0048)
    applied = apply_clarinet_proposal_to_edits(edits, proposal, verbose = False)
    assert applied['events_edited'] > 0 and edits.event_sample_weight.max().item() > 1.

def test_pydantic_ai_realsim_agent_clarinet_test_model(clarinet_realsim_digest):
    assert RealToSimAgent('test').propose(clarinet_realsim_digest).physics_prior is not None

@pytest.mark.parametrize('use_contact_aux,use_contact_plan', ((True, False), (False, True)))
def test_clarinet_vision_asym_bipartite_and_deploy_rollout(clarinet_capture, use_contact_aux, use_contact_plan):
    short_steps = 30
    short_events = [ev for ev in clarinet_capture.extracted_events if ev.start_step < short_steps - 4][:3]
    sched = ClarinetSchedule(
        short_events, clarinet_capture.key_pos_world, clarinet_capture.a_retarget[:short_steps],
        clarinet_capture.breath_env[:short_steps], short_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(
        obs_dim = CLARINET_OBS_DIM, critic_obs_dim = CLARINET_CRITIC_OBS_DIM, act_dim = N_ACT, hidden = 48,
        use_vision = True, vision_image_size = (16, 24), vision_fovy = CLARINET_VISION_FOVY,
        vision_dim = 16, vision_depth = 1, vision_dim_proj = 8, vision_dim_out = 32,
        contact_plan_spec = CLARINET_CONTACT_SPEC if use_contact_plan else None,
        plan_dim_hidden = 32, plan_num_bins = 3, plan_bin_width = 3
    )
    bc_res = train_clarinet_bc(policy, sched, epochs = 2, planner_epochs = 2, num_worlds = 2, batch_size = 32, seed = 4)
    assert math.isfinite(bc_res['bc_mse'])

    trainer = ClarinetPPOTrainer(
        policy, sched, ClarinetPhysicsParams(), ClarinetDomainRandRange(clarinet_dx = 0.003, clarinet_dy = 0.003),
        nworld = 4, horizon = 12, ppo_epochs = 1, minibatch = 24,
        use_contact_aux = use_contact_aux, contact_num_bins = 3, contact_bin_width = 3,
        contact_warmup_iters = 1, verbose = False, seed = 25
    )
    res = trainer.train(iters = 2)
    assert trainer.asymmetric_critic and trainer.vis_rig is not None
    assert all(math.isfinite(row['contact_loss']) for row in res['history'])

    sim_eval = evaluate_clarinet_in_sim(policy, sched, ClarinetPhysicsParams())
    assert sim_eval.qpos.shape[0] == short_steps
    real_env = ClarinetRealRobotEnv(short_events, clarinet_capture.breath_env[:short_steps], short_steps, seed = 99)
    report = real_env.evaluate(policy.make_deploy_fn(sched), sched.event_init_a[0], 'clarinet_bip_smoke')
    assert report.key_q.shape == (short_steps, N_CLARINET_KEYS)

def test_clarinet_supermimic_cotrainer(clarinet_capture):
    short_steps = 32
    short_events = [ev for ev in clarinet_capture.extracted_events if ev.start_step < short_steps - 4][:3]
    sched = ClarinetSchedule(
        short_events, clarinet_capture.key_pos_world, clarinet_capture.a_retarget[:short_steps],
        clarinet_capture.breath_env[:short_steps], short_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(
        obs_dim = CLARINET_OBS_DIM, critic_obs_dim = CLARINET_CRITIC_OBS_DIM, act_dim = N_ACT, hidden = 64
    )
    cotrainer = SuperMimicCoTrainer.for_schedule(
        sched, num_members = 2, wm_hiddens = (64, 64), wm_horizon = 4, wm_updates = 2, wm_warmup_updates = 2,
        wm_batch_size = 16, wm_loss_gate = 10., bptt_horizon = 4, bptt_updates = 2, bptt_batch_size = 16,
        warmup_iters = 0, stop_frac = 1.
    )
    trainer = ClarinetPPOTrainer(
        policy, sched, ClarinetPhysicsParams(), ClarinetDomainRandRange(clarinet_dx = 0.002, clarinet_dy = 0.002),
        nworld = 8, horizon = 12, ppo_epochs = 1, minibatch = 32,
        supermimic_cotrainer = cotrainer, verbose = False, seed = 11
    )
    res = trainer.train(iters = 2)
    assert all(row['bptt_active'] for row in res['history'])
    assert all(math.isfinite(row['wm_loss']) and math.isfinite(row['bptt_cos']) for row in res['history'])
