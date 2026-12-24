import math
import subprocess
import sys
import pytest

import mlx.core as mx
import mujoco
from mujoco_warp.mps.robot import BatchedEngine

import torch
from torch import cat, zeros
from einops import rearrange, repeat
from torch_einops_utils import uniform
from torch_einops_utils.shape import assert_shape

from humanhand2sim import BimanualShadowActorCritic, RealToSimAgent, SignalJudge, SuperMimicCoTrainer
from humanhand2sim.humanhand2sim import (
    N_ACT,
    PUBLIC_MODEL_PRESETS,
    SUBSTEPS,
    TEMPLATE_ENV,
    SimEditConfig,
    make_generator,
    resolve_model,
    to_numpy,
    to_tensor
)
from humanhand2sim.audio import AudioReconstructionJudge, CQTTranscriber
from humanhand2sim.violin import (
    BOW_CONTACT_THRESH,
    BOW_OVERPRESS_THRESH,
    DEFAULT_REAL_VIOLIN_PARAMS,
    N_STRINGS,
    N_VIOLIN_DOFS,
    N_VIOLIN_HAND_CTRL,
    N_VIOLIN_STATE_HAND,
    STRING_BOW_ANGLES_DEG,
    STRING_STOP_THRESH,
    VIOLIN_CRITIC_OBS_DIM,
    VIOLIN_HAND_DOF_START,
    VIOLIN_NEUTRAL_LH,
    VIOLIN_NEUTRAL_RH,
    VIOLIN_NOTE_TO_IDX,
    VIOLIN_OBS_DIM,
    ViolinAudioJudge,
    ViolinDomainRandRange,
    ViolinHandIK,
    ViolinKinematics,
    ViolinPPOTrainer,
    ViolinPhysicsParams,
    ViolinRealRobotEnv,
    ViolinSceneBuilder,
    ViolinSchedule,
    ViolinSynthesizer,
    apply_violin_proposal_to_edits,
    apply_violin_world_params_to_engine,
    build_violin_failure_digest,
    build_violin_model,
    extract_violin_note_events_from_state,
    extract_violin_physical_state,
    measure_violin_sim_vs_real_gap,
    run_violin_human2sim,
    sample_violin_world_params,
    violin_layout,
    violin_synergy_2h_to_ctrl_41
)

# fixtures & helpers

@pytest.fixture(scope = 'module')
def violin_model():
    return build_violin_model()

@pytest.fixture(scope = 'module')
def violin_capture():
    return run_violin_human2sim(data_dir = 'data', start_sec = 15.5, duration_sec = 28.4, use_cache = True)

@pytest.fixture(scope = 'module')
def violin_realsim_digest(violin_capture):
    env = ViolinRealRobotEnv(violin_capture.extracted_events, total_steps = 160, seed = 42)
    report = env.evaluate(open_loop(violin_capture.a_retarget), violin_capture.a_retarget[0], 'T02')
    nominal = ViolinPhysicsParams()
    gap = measure_violin_sim_vs_real_gap(nominal, report)
    aud = violin_capture.signals['audio']
    judge = ViolinAudioJudge(
        aud['cqt_real_34'][:, :160],
        aud['audio_wav'][: int(round(160 * 0.02 * aud['sr']))],
        [ev for ev in violin_capture.extracted_events if ev.start_step < 160],
        sr = aud['sr']
    )
    return build_violin_failure_digest(
        2, report, [judge(report)], violin_capture.extracted_events,
        violin_capture.note_stop_pos, nominal, gap
    )

def open_loop(actions):
    return lambda step, *_args: actions[step]

# kinematics & batched Metal violin physics

def test_bimanual_violin_fk_matches_mujoco(violin_model):
    data = mujoco.MjData(violin_model)
    kin = ViolinKinematics(violin_model)

    for act_idx in range(violin_model.nu):
        assert int(violin_model.actuator_trnid[act_idx, 0]) == VIOLIN_HAND_DOF_START + act_idx

    q_hand = uniform((8, N_VIOLIN_STATE_HAND), -0.15, 0.45, generator = make_generator(7)).requires_grad_(True)
    fk_tips, fk_bow = kin(q_hand)
    assert_shape(fk_tips, '8 2 5 3')
    assert_shape(fk_bow, '8 2 3')

    (fk_tips.sum() + fk_bow.sum()).backward()
    assert q_hand.grad is not None and torch.isfinite(q_hand.grad).all()
    # Verify passive rh_bow_pitch DOF gradient flows to bow endpoints
    assert q_hand.grad[:, N_VIOLIN_HAND_CTRL].abs().mean().item() > 1e-2

    tip_ids_np = to_numpy(kin.tips_fk.tip_geom_ids)
    bow_ids_np = to_numpy(kin.bow_site_ids)
    for i in range(q_hand.shape[0]):
        data.qpos[:] = 0.
        data.qpos[VIOLIN_HAND_DOF_START:] = to_numpy(q_hand[i])
        mujoco.mj_fwdPosition(violin_model, data)
        assert (to_tensor(data.geom_xpos[tip_ids_np]) - fk_tips.detach()[i]).abs().max().item() < 1e-5
        assert (to_tensor(data.site_xpos[bow_ids_np]) - fk_bow.detach()[i]).abs().max().item() < 1e-5

def test_bimanual_violin_4string_mlx_vs_mujoco_c_contact_parity(violin_model):
    data_ik = mujoco.MjData(violin_model)
    ik = ViolinHandIK()
    layout = violin_layout()
    test_notes = (
        (0, 'A3', 1),
        (1, 'F#4', 2),
        (2, 'D5', 3),
        (3, 'B5', 4)
    )

    engine = BatchedEngine(violin_model, nworld = 1)
    data_c = mujoco.MjData(violin_model)

    for s_idx, note_name, finger in test_notes:
        target_stop = layout['note_stop_pos'][VIOLIN_NOTE_TO_IDX[note_name]].clone()
        target_stop[2] += 0.0064
        act_l = ik.solve_left_stop(violin_model, data_ik, finger, target_stop)
        act_r = ik.solve_right_bow(violin_model, data_ik, s_idx, stroke_y = 0.0, press_depth = 0.0044)

        hover_l = act_l.clone()
        hover_l[2] += 0.015
        hover_l[10:14] = 0.26
        hover_r = ik.solve_right_bow(violin_model, data_ik, s_idx, stroke_y = 0.0, press_depth = 0., hover_lift = 0.015)

        data_c.qpos[:] = 0.
        data_c.qvel[:] = 0.
        data_c.qpos[VIOLIN_HAND_DOF_START : VIOLIN_HAND_DOF_START + N_VIOLIN_HAND_CTRL] = to_numpy(
            violin_synergy_2h_to_ctrl_41(cat((hover_l, hover_r)))
        )
        q_init = to_numpy(rearrange(to_tensor(data_c.qpos), 'd -> 1 d'))
        engine.set_state(q_init, to_numpy(zeros((1, violin_model.nv))))

        ctrl_press_np = to_numpy(violin_synergy_2h_to_ctrl_41(cat((act_l, act_r))))
        for _ in range(18):
            data_c.ctrl[:] = ctrl_press_np
            mujoco.mj_step(violin_model, data_c, nstep = SUBSTEPS)
            engine.step(ctrl = mx.array(ctrl_press_np[None]), substeps = SUBSTEPS)

        q_mlx, _ = engine.get_state()
        q_c = to_tensor(data_c.qpos)
        other_s = [k for k in range(N_STRINGS) if k != s_idx]

        # Single-string selectivity on BOTH fingerboard stop and arched-bridge bowing
        assert q_c[s_idx].item() >= STRING_STOP_THRESH
        assert q_c[other_s].max().item() < 0.0012
        assert q_c[N_STRINGS + s_idx].item() >= BOW_CONTACT_THRESH
        assert q_c[[N_STRINGS + k for k in other_s]].max().item() < BOW_CONTACT_THRESH
        assert (q_c - to_tensor(q_mlx[0])).abs().max().item() < 3e-3

def test_bimanual_violin_world_table_overrides_match_xml(violin_model):
    modified = ViolinPhysicsParams(
        violin_dx = 0.005,
        violin_dy = -0.003,
        violin_dz = -0.002,
        violin_yaw = 0.012,
        string_stiffness_scale = 1.6,
        string_damping_scale = 1.4,
        wrist_kp_scale = 0.75,
        finger_kp_scale = 0.70,
        hand_damping_scale = 1.3
    )
    model_mod = build_violin_model(params = modified)

    engine = BatchedEngine(violin_model, nworld = 2)
    world_params = sample_violin_world_params(modified, ViolinDomainRandRange.zero(), 2, gen = make_generator(0))
    apply_violin_world_params_to_engine(engine, violin_model, world_params)

    ctrl = zeros(N_VIOLIN_HAND_CTRL)
    ctrl[0], ctrl[6] = 0.02, 0.45
    ctrl[21], ctrl[23] = -0.04, -0.15
    ctrl_batch = to_numpy(repeat(ctrl, 'u -> w u', w = 2))

    engine.set_state(to_numpy(zeros((2, violin_model.nq))), to_numpy(zeros((2, violin_model.nv))))
    data_mod = mujoco.MjData(model_mod)

    for _ in range(10):
        data_mod.ctrl[:] = to_numpy(ctrl)
        mujoco.mj_step(model_mod, data_mod, nstep = SUBSTEPS)
        engine.step(ctrl = mx.array(ctrl_batch), substeps = SUBSTEPS)

    q_mlx, _ = engine.get_state()
    assert (to_tensor(data_mod.qpos) - to_tensor(q_mlx[0])).abs().max().item() < 1e-3

# jinja template & lazy librosa invariant

def test_violin_jinja_template_and_lazy_librosa():
    check = [sys.executable, '-c', 'import sys, humanhand2sim; assert "librosa" not in sys.modules']
    assert subprocess.run(check, check = True).returncode == 0

    assert TEMPLATE_ENV.get_template('bimanual_shadow_violin.xml.j2') is not None
    custom_xml = ViolinSceneBuilder(cam_hero = ((0.12, -0.40, 0.70), (0., 0., 0.14))).build_xml()
    assert 'pos="0.120 -0.400 0.700"' in custom_xml

# real violinist human2sim, pure audio judge, SysID & Real-to-Sim agent

def test_bimanual_violin_real_video_human2sim_and_audio_judge(violin_capture):
    audio_sig = violin_capture.signals['audio']
    assert violin_capture.calib.calib_score > 0.55
    assert violin_capture.lh_det_rate > 0.90 and violin_capture.rh_det_rate > 0.90
    assert len(violin_capture.extracted_events) >= 100
    assert sum(cnt > 0 for cnt in violin_capture.string_counts.values()) >= 3

    env = ViolinRealRobotEnv(violin_capture.extracted_events, violin_capture.total_steps, seed = 123)
    assert not hasattr(env, 'true_params') and not hasattr(env, '_true_params')

    judge = ViolinAudioJudge(
        audio_sig['cqt_real_34'], audio_sig['audio_wav'], violin_capture.extracted_events, sr = audio_sig['sr']
    )
    assert isinstance(judge, SignalJudge) and judge.modality == 'audio'

    synth = ViolinSynthesizer(sample_rate = audio_sig['sr'])
    audio_ideal = synth.synthesize_ideal_events(violin_capture.extracted_events, violin_capture.total_steps)
    ideal_eval = judge.evaluate_audio(audio_ideal)
    assert ideal_eval.error_count == 0 and ideal_eval.similarity > 0.85

    # Verify pure-audio judge catches fretless intonation error (+55 cents off) strictly from sound
    bow_active = zeros((violin_capture.total_steps, N_STRINGS))
    freq_hz = repeat(torch.tensor([196., 293.66, 440., 659.25]), 's -> t s', t = violin_capture.total_steps).clone()
    bow_vel = zeros(violin_capture.total_steps)
    for ev_i, ev in enumerate(violin_capture.extracted_events):
        t0 = ev.start_step
        t1 = min(violin_capture.total_steps, ev.start_step + ev.hold_steps)
        detune = (2. ** (0.55 / 12.)) if ev_i < 6 else 1.
        hz = 440. * (2. ** ((55 + ev.note_idx - 69) / 12.)) * detune
        bow_active[t0:t1, ev.string_idx] = 0.90
        freq_hz[t0:t1, ev.string_idx] = hz
        bow_vel[t0:t1] = float(ev.bow_dir) * 0.25
    detuned_eval = judge.evaluate_audio(synth.synthesize_from_state(dict(bow_active = bow_active, freq_hz = freq_hz, bow_vel = bow_vel)))
    assert detuned_eval.error_count >= 5

    # Verify pure-audio judge catches adjacent-string double-stop grazes strictly from sound
    bow_graze = bow_active.clone()
    freq_graze = freq_hz.clone()
    for ev_i, ev in enumerate(violin_capture.extracted_events[:6]):
        t0 = ev.start_step
        t1 = min(violin_capture.total_steps, ev.start_step + ev.hold_steps)
        freq_graze[t0:t1, ev.string_idx] = 440. * (2. ** ((55 + ev.note_idx - 69) / 12.))
        adj_s = max(0, ev.string_idx - 1) if ev.string_idx > 0 else 1
        bow_graze[t0 : min(t1, t0 + 6), adj_s] = 0.80
    grazed_eval = judge.evaluate_audio(synth.synthesize_from_state(dict(bow_active = bow_graze, freq_hz = freq_graze, bow_vel = bow_vel)))
    assert grazed_eval.metrics['extra_notes'] >= 4

    silent_eval = judge.evaluate_audio(torch.zeros_like(audio_ideal))
    assert silent_eval.similarity == 0. and silent_eval.error_count == len(violin_capture.extracted_events)

def test_violin_sysid_exact_timestamp_alignment(violin_capture):
    env = ViolinRealRobotEnv(violin_capture.extracted_events, total_steps = 160, seed = 42)
    report = env.evaluate(open_loop(violin_capture.a_retarget), violin_capture.a_retarget[0], 'Align')

    gap_true = measure_violin_sim_vs_real_gap(DEFAULT_REAL_VIOLIN_PARAMS, report)
    assert gap_true['hand_rmse'] < 1e-4 and gap_true['string_rmse'] < 1e-4
    assert measure_violin_sim_vs_real_gap(ViolinPhysicsParams(), report)['hand_rmse'] > 0.02

@pytest.mark.parametrize('preset', ('qwen2.5-72b', 'llama-3.3-70b', 'deepseek-r1', 'ollama-qwen'))
def test_pydantic_ai_realsim_agent_violin_presets(violin_capture, violin_realsim_digest, preset):
    assert preset in PUBLIC_MODEL_PRESETS
    _, label, mocked = resolve_model(preset)
    assert not mocked and len(label) > 0

    agent = RealToSimAgent(f'mock:{preset}')
    proposal = agent.propose(violin_realsim_digest)
    assert agent.is_mocked
    assert len(proposal.sim_edits) > 0

    edits = SimEditConfig(len(violin_capture.extracted_events), default_target_ang = 0.0044)
    applied = apply_violin_proposal_to_edits(edits, proposal, verbose = False)
    assert applied['events_edited'] > 0 and edits.event_sample_weight.max().item() > 1.

def test_pydantic_ai_realsim_agent_violin_test_model(violin_realsim_digest):
    assert RealToSimAgent('test').propose(violin_realsim_digest).physics_prior is not None

def test_bimanual_violin_dexterity_and_bow_angles(violin_model):
    data_ik = mujoco.MjData(violin_model)
    ik = ViolinHandIK()
    kin = ViolinKinematics(violin_model)

    # Verify right Shadow Hand tracks exact arched-bridge bow plane across ALL 4 strings (G3..E5)
    # and articulates its 5 bow-hold fingers dynamically between frog (+0.08) and tip (-0.08)
    for s_idx, target_deg in enumerate(STRING_BOW_ANGLES_DEG):
        act_frog = ik.solve_right_bow(violin_model, data_ik, s_idx, stroke_y = +0.08, press_depth = 0.0044)
        act_tip = ik.solve_right_bow(violin_model, data_ik, s_idx, stroke_y = -0.08, press_depth = 0.0044)

        # Bow-hold finger balance: index pronates toward tip, pinky counterbalances toward frog
        assert act_tip[10].item() > act_frog[10].item() + 0.04
        assert act_frog[13].item() > act_tip[13].item() + 0.04

        # Physical world bow angle matches bridge arch tangent within 1.5 degrees on every string
        q_hand = zeros((1, N_VIOLIN_STATE_HAND))
        q_hand[0, :N_VIOLIN_HAND_CTRL] = violin_synergy_2h_to_ctrl_41(cat((zeros(14), act_frog)))
        _, bow = kin(q_hand)
        bdir = bow[0, 1] - bow[0, 0]
        actual_deg = torch.rad2deg(torch.atan2(bdir[2], bdir[1])).item()
        assert abs(actual_deg - target_deg) < 1.5

def test_violin_anti_cheat_5finger_bow_hold_screech_and_causality(violin_model, violin_capture):
    # 1. Physical 5-finger contact on the 60g Tourte bow:
    #    - BALANCED HOLD engages ALL 5 right-hand fingertips and holds bow level against real gravity
    #    - OPEN hand loses all contacts and real gravity drops bow tip < -10 deg
    #    - INDEX PRONATION drives bow tip DOWN; PINKY COUNTERBALANCE levers bow tip UP
    def settle_bow_hold(th4, ff_j3):
        d = mujoco.MjData(violin_model)
        act_r = VIOLIN_NEUTRAL_RH.clone()
        act_r[2] = 0.20                             # high free air above strings
        act_r[9] = th4
        act_r[10:14] = torch.tensor(ff_j3)
        ctrl = to_numpy(violin_synergy_2h_to_ctrl_41(cat((VIOLIN_NEUTRAL_LH, act_r))))
        d.qpos[VIOLIN_HAND_DOF_START : VIOLIN_HAND_DOF_START + N_VIOLIN_HAND_CTRL] = ctrl
        mujoco.mj_forward(violin_model, d)
        for _ in range(70):
            d.ctrl[:] = ctrl
            mujoco.mj_step(violin_model, d, nstep = SUBSTEPS)
        tips_hit = set()
        for ci in range(d.ncon):
            g1 = mujoco.mj_id2name(violin_model, mujoco.mjtObj.mjOBJ_GEOM, d.contact[ci].geom1)
            g2 = mujoco.mj_id2name(violin_model, mujoco.mjtObj.mjOBJ_GEOM, d.contact[ci].geom2)
            for gn in (g1, g2):
                if gn.startswith('rh_tip_col_'):
                    tips_hit.add(gn)
        return float(torch.rad2deg(torch.tensor(d.qpos[VIOLIN_HAND_DOF_START + N_VIOLIN_HAND_CTRL])).item()), tips_hit

    p_open, tips_open = settle_bow_hold(0.05, [0.05, 0.05, 0.05, 0.05])
    p_bal, tips_bal = settle_bow_hold(1.16, [0.80, 0.78, 0.82, 0.90])
    p_pron, _ = settle_bow_hold(1.16, [1.04, 0.84, 0.72, 0.62])
    p_pinky, _ = settle_bow_hold(1.16, [0.60, 0.72, 0.88, 1.12])

    assert len(tips_open) == 0 and p_open < -10.0
    assert len(tips_bal) == 5 and abs(p_bal) < 3.0
    assert p_pron < p_bal - 4.0
    assert p_pinky > p_bal + 3.0

    # 2. Stationary bow (firm contact, zero bow speed) produces ZERO sound
    kin = ViolinKinematics(violin_model)
    q_stat = zeros((40, violin_model.nq))
    q_stat[:, VIOLIN_HAND_DOF_START : VIOLIN_HAND_DOF_START + N_VIOLIN_HAND_CTRL] = violin_synergy_2h_to_ctrl_41(
        cat((VIOLIN_NEUTRAL_LH, VIOLIN_NEUTRAL_RH))
    )
    q_stat[:, N_STRINGS + 2] = 0.0045
    phys_stat = extract_violin_physical_state(q_stat, kin = kin)
    assert phys_stat['bow_active'].max().item() == 0.
    assert ViolinSynthesizer().synthesize_from_state(phys_stat).abs().max().item() == 0.

    # 3. Schelleng overpress rosin screech: smashing bow > BOW_OVERPRESS_THRESH kills clean tone & fails pure-audio judge
    q_clean = q_stat.clone()
    q_clean[:, VIOLIN_HAND_DOF_START + 21] = torch.linspace(-0.08, 0.08, 40)  # smooth bow stroke along rh_ty (~0.20 m/s)
    q_smash = q_clean.clone()
    q_smash[:, N_STRINGS + 2] = BOW_OVERPRESS_THRESH + 0.0028                 # 9.6 mm heavy smash
    phys_clean = extract_violin_physical_state(q_clean, kin = kin)
    phys_smash = extract_violin_physical_state(q_smash, kin = kin)
    assert phys_clean['screech'][:, 2].max().item() < 0.05
    assert phys_smash['screech'][5:, 2].mean().item() > 0.80
    assert len(extract_violin_note_events_from_state(phys_clean)) >= 1
    assert len(extract_violin_note_events_from_state(phys_smash)) == 0

    # Verify ViolinAudioJudge rejects screechy overpressed bowing strictly from audio
    aud = violin_capture.signals['audio']
    judge = ViolinAudioJudge(aud['cqt_real_34'], aud['audio_wav'], violin_capture.extracted_events, sr = aud['sr'])
    synth = ViolinSynthesizer(sample_rate = aud['sr'])
    bow_act = zeros((violin_capture.total_steps, N_STRINGS))
    freq_hz = repeat(torch.tensor([196., 293.66, 440., 659.25]), 's -> t s', t = violin_capture.total_steps).clone()
    bow_vel = zeros(violin_capture.total_steps)
    screech_mat = zeros((violin_capture.total_steps, N_STRINGS))
    for ev in violin_capture.extracted_events:
        t0, t1 = ev.start_step, min(violin_capture.total_steps, ev.start_step + ev.hold_steps)
        bow_act[t0:t1, ev.string_idx] = 0.90
        freq_hz[t0:t1, ev.string_idx] = 440. * (2. ** ((55 + ev.note_idx - 69) / 12.))
        bow_vel[t0:t1] = float(ev.bow_dir) * 0.25
        screech_mat[t0:t1, ev.string_idx] = 0.95
    ev_screech = judge.evaluate_audio(synth.synthesize_from_state(
        dict(bow_active = bow_act, freq_hz = freq_hz, bow_vel = bow_vel, screech = screech_mat)
    ))
    assert ev_screech.f1 < 0.15 and ev_screech.error_count > 100 and ev_screech.similarity < 0.60

    # 4. Strict 100% causality (zero future lookahead in extract_violin_physical_state)
    q_future = q_clean.clone()
    q_future[20:, :N_VIOLIN_DOFS] = 0.009
    q_future[20:, VIOLIN_HAND_DOF_START:] += 0.15
    phys_fut = extract_violin_physical_state(q_future, kin = kin)
    assert (phys_clean['bow_active'][:20] - phys_fut['bow_active'][:20]).abs().max().item() == 0.
    assert (phys_clean['freq_hz'][:20] - phys_fut['freq_hz'][:20]).abs().max().item() == 0.
    assert (phys_clean['screech'][:20] - phys_fut['screech'][:20]).abs().max().item() == 0.

def test_general_audio_reconstruction_judge_and_custom_instrument():
    # 1. Non-pitched / percussive audio reconstruction target (drums / foley — zero MIDI assumptions)
    sr = 22050
    t = torch.arange(sr * 2, dtype = torch.float32) / sr
    gen = make_generator(99)
    noise = torch.randn(len(t), generator = gen)
    # 4 rhythmic percussive hits (kick + snare bursts)
    ref_wav = zeros(len(t))
    for onset_s, freq in ((0.2, 85.), (0.7, 220.), (1.2, 85.), (1.7, 220.)):
        dt = (t - onset_s).clamp(min = 0.)
        env = ((t >= onset_s).float()) * torch.exp(-dt / 0.07)
        ref_wav = ref_wav + env * (0.65 * torch.sin(2. * 3.14159265 * freq * dt) + 0.35 * noise)
    ref_wav = ref_wav / ref_wav.abs().max() * 0.85

    judge_general = AudioReconstructionJudge(ref_wav, sr = sr)
    perfect = judge_general.evaluate_audio(ref_wav)
    shifted = judge_general.evaluate_audio(torch.roll(ref_wav, shifts = int(0.25 * sr)))
    silent = judge_general.evaluate_audio(torch.zeros_like(ref_wav))

    assert perfect.similarity > 0.99 and perfect.error_count == 0
    assert shifted.error_count > perfect.error_count and shifted.similarity < perfect.similarity
    assert silent.similarity == 0. and silent.error_count > 10

    # 2. Custom pitched instrument (e.g., cello C2..G4) configured in 5 lines with CQTTranscriber
    cello_midi_base = 36
    cello_n_bins = 32
    cello_wav = zeros(len(t))
    for onset_s, note_off in ((0.2, 0), (0.7, 7), (1.2, 12), (1.6, 19)):
        dt = (t - onset_s).clamp(min = 0.)
        env = ((t >= onset_s) & (t < onset_s + 0.35)).float() * (1. - torch.exp(-dt / 0.015))
        hz = 440. * (2. ** ((cello_midi_base + note_off - 69) / 12.))
        cello_wav = cello_wav + env * (torch.sin(2. * 3.14159265 * hz * dt) + 0.4 * torch.sin(4. * 3.14159265 * hz * dt))
    cello_wav = cello_wav / cello_wav.abs().max() * 0.85

    transcriber = CQTTranscriber(check_intonation = True, return_cents = True, min_gap = 4, post_win = 4, tail_margin = 2)
    onsets, cqt_mat, mean_cents = transcriber(cello_wav, sr, total_steps = 100, n_bins = cello_n_bins, midi_base = cello_midi_base)
    assert cqt_mat.shape == (cello_n_bins, 100)
    assert len(onsets) >= 4 and mean_cents < 15.

def test_violin_supermimic_cotrainer(violin_capture):
    short_steps = 40
    short_events = [ev for ev in violin_capture.extracted_events if ev.start_step < short_steps - 4][:3]
    sched = ViolinSchedule(
        short_events, violin_capture.note_stop_pos, violin_capture.bow_pos_world,
        violin_capture.a_retarget[:short_steps], short_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(
        obs_dim = VIOLIN_OBS_DIM, critic_obs_dim = VIOLIN_CRITIC_OBS_DIM, act_dim = N_ACT, hidden = 64
    )
    cotrainer = SuperMimicCoTrainer.for_schedule(
        sched, num_members = 2, wm_hiddens = (64, 64), wm_horizon = 4, wm_updates = 2, wm_warmup_updates = 2,
        wm_batch_size = 16, wm_loss_gate = 10., bptt_horizon = 4, bptt_updates = 2, bptt_batch_size = 16,
        warmup_iters = 0, stop_frac = 1.
    )
    trainer = ViolinPPOTrainer(
        policy, sched, ViolinPhysicsParams(), ViolinDomainRandRange(violin_dx = 0.002, violin_dy = 0.002),
        nworld = 8, horizon = 12, ppo_epochs = 1, minibatch = 32,
        supermimic_cotrainer = cotrainer, verbose = False, seed = 11
    )
    res = trainer.train(iters = 2)
    assert all(row['bptt_active'] for row in res['history'])
    assert all(math.isfinite(row['wm_loss']) and math.isfinite(row['bptt_cos']) for row in res['history'])

