import subprocess
import sys
import pytest

import mlx.core as mx
import mujoco
from mujoco_warp.mps.robot import BatchedEngine

import torch
from torch import arange, cat, linspace, ones, stack, tensor, zeros
from einops import rearrange, repeat
from torch_einops_utils import uniform
from torch_einops_utils.shape import assert_shape

from humanhand2sim import (
    BimanualShadowActorCritic,
    CompositeSignalJudge,
    DomainRandRange,
    PhysicsParams,
    RealToSimAgent,
    ShadowKinematics,
    ShadowRealRobotEnv,
    SignalJudge,
    SuperMimicCoTrainer
)
from humanhand2sim.humanhand2sim import (
    DEFAULT_REAL_PARAMS,
    DIM_SIM_CONTEXT,
    DIM_STATE,
    HAND_DOF_START,
    KEY_PRESS_THRESH,
    N_ACT,
    N_HAND_DOFS,
    N_KEYS,
    NOTE_TO_IDX,
    PUBLIC_MODEL_PRESETS,
    SUBSTEPS,
    TEMPLATE_ENV,
    BimanualSchedule,
    ObjectPoseExtractor,
    ObjectPoseJudge,
    RealTestReport,
    ScoreEval,
    ShadowHandSceneBuilder,
    SimEditConfig,
    StateEventJudge,
    TactileForceJudge,
    VisionFeatureJudge,
    WorldModelRollout,
    apply_proposal_to_edits,
    apply_world_params_to_engine,
    build_failure_digest,
    build_shadow_model,
    make_generator,
    measure_sim_vs_real_gap,
    piano_layout,
    resolve_model,
    sample_world_params,
    solve_shadow_hand_ik,
    synergy_2h_to_ctrl_40,
    to_numpy,
    to_tensor
)
from humanhand2sim.audio import PianoAudioJudge, run_piano_human2sim, synthesize_piano_audio

# fixtures & helpers

@pytest.fixture(scope = 'module')
def shadow_model():
    return build_shadow_model()

@pytest.fixture(scope = 'module')
def piano_capture():
    return run_piano_human2sim(data_dir = 'data', use_cache = True)

@pytest.fixture(scope = 'module')
def realsim_digest(piano_capture):
    env = ShadowRealRobotEnv(piano_capture.extracted_events, total_steps = 160, seed = 42)
    report = env.evaluate(open_loop(piano_capture.a_retarget), piano_capture.a_retarget[0], 'T02')
    nominal = PhysicsParams()
    gap = measure_sim_vs_real_gap(piano_capture.recon_body_pos, nominal, report)
    return build_failure_digest(
        2, report, [StateEventJudge()(report)], piano_capture.extracted_events,
        piano_capture.recon_strike_pos, nominal, gap
    )

def open_loop(actions):
    return lambda step, *_args: actions[step]

# kinematics & batched Metal physics

def test_bimanual_shadow_fk_matches_mujoco(shadow_model):
    data = mujoco.MjData(shadow_model)
    kin = ShadowKinematics(shadow_model)

    for act_idx in range(shadow_model.nu):
        assert int(shadow_model.actuator_trnid[act_idx, 0]) == HAND_DOF_START + act_idx

    q_hand = uniform((8, N_HAND_DOFS), -0.15, 0.45, generator = make_generator(7)).requires_grad_(True)
    fk_tips = kin(q_hand)
    assert_shape(fk_tips, '8 2 5 3')

    fk_tips.sum().backward()
    assert q_hand.grad is not None and torch.isfinite(q_hand.grad).all()

    tip_ids_np = to_numpy(kin.tip_geom_ids)
    for i in range(q_hand.shape[0]):
        data.qpos[:] = 0.
        data.qpos[HAND_DOF_START:] = to_numpy(q_hand[i])
        mujoco.mj_fwdPosition(shadow_model, data)
        assert (to_tensor(data.geom_xpos[tip_ids_np]) - fk_tips.detach()[i]).abs().max().item() < 1e-5

def test_bimanual_shadow_mlx_vs_mujoco_c_contact_parity(shadow_model):
    data_ik = mujoco.MjData(shadow_model)
    strike_pos = piano_layout()['strike_pos']
    key_l = NOTE_TO_IDX['A2']
    key_r = NOTE_TO_IDX['D#5']
    offset = tensor([0., 0., 0.0075])

    act_l = solve_shadow_hand_ik(shadow_model, data_ik, 0, 3, strike_pos[key_l] - offset)
    act_r = solve_shadow_hand_ik(shadow_model, data_ik, 1, 3, strike_pos[key_r] - offset)

    hover_l = act_l.clone()
    hover_r = act_r.clone()
    for hover in (hover_l, hover_r):
        hover[10:14] = -0.22
        hover[2] += 0.010

    ctrl_press_np = to_numpy(synergy_2h_to_ctrl_40(cat((act_l, act_r))))
    data_c = mujoco.MjData(shadow_model)
    data_c.qpos[HAND_DOF_START:] = to_numpy(synergy_2h_to_ctrl_40(cat((hover_l, hover_r))))

    engine = BatchedEngine(shadow_model, nworld = 1)
    q_init = to_numpy(rearrange(to_tensor(data_c.qpos), 'd -> 1 d'))
    engine.set_state(q_init, to_numpy(zeros((1, shadow_model.nv))))

    for _ in range(10):
        data_c.ctrl[:] = ctrl_press_np
        mujoco.mj_step(shadow_model, data_c, nstep = SUBSTEPS)
        engine.step(ctrl = mx.array(ctrl_press_np[None]), substeps = SUBSTEPS)

    q_mlx, _ = engine.get_state()
    q_c = to_tensor(data_c.qpos)
    other_keys = [k for k in range(N_KEYS) if k not in (key_l, key_r)]

    assert q_c[key_l].item() >= KEY_PRESS_THRESH and q_c[key_r].item() >= KEY_PRESS_THRESH
    assert q_c[other_keys].max().item() < 0.01
    assert (q_c - to_tensor(q_mlx[0])).abs().max().item() < 3e-3

def test_bimanual_world_table_overrides_match_xml(shadow_model):
    modified = PhysicsParams(
        piano_dx = 0.005,
        piano_dy = -0.003,
        piano_dz = -0.002,
        piano_yaw = 0.012,
        key_stiffness_scale = 1.6,
        key_damping_scale = 1.4,
        wrist_kp_scale = 0.75,
        finger_kp_scale = 0.70,
        hand_damping_scale = 1.3
    )
    model_mod = build_shadow_model(params = modified)

    engine = BatchedEngine(shadow_model, nworld = 2)
    world_params = sample_world_params(modified, DomainRandRange.zero(), 2, gen = make_generator(0))
    apply_world_params_to_engine(engine, shadow_model, world_params, n_keys = N_KEYS)

    ctrl = zeros(N_HAND_DOFS)
    ctrl[0], ctrl[6] = 0.02, 0.40
    ctrl[20], ctrl[26] = -0.02, 0.40
    ctrl_batch = to_numpy(repeat(ctrl, 'u -> w u', w = 2))

    engine.set_state(to_numpy(zeros((2, shadow_model.nq))), to_numpy(zeros((2, shadow_model.nv))))
    data_mod = mujoco.MjData(model_mod)

    for _ in range(10):
        data_mod.ctrl[:] = to_numpy(ctrl)
        mujoco.mj_step(model_mod, data_mod, nstep = SUBSTEPS)
        engine.step(ctrl = mx.array(ctrl_batch), substeps = SUBSTEPS)

    q_mlx, _ = engine.get_state()
    assert (to_tensor(data_mod.qpos) - to_tensor(q_mlx[0])).abs().max().item() < 1e-3

# jinja templates & multimodal signals (non-audio)

def test_jinja_pick_and_place_scene_and_multimodal_signals():
    check = [sys.executable, '-c', 'import sys, humanhand2sim; assert "librosa" not in sys.modules']
    assert subprocess.run(check, check = True).returncode == 0

    for tpl in ('bimanual_shadow.xml.j2', 'bimanual_shadow_piano.xml.j2', 'bimanual_shadow_pick_place.xml.j2'):
        assert TEMPLATE_ENV.get_template(tpl) is not None
    custom_xml = ShadowHandSceneBuilder(cam_top = ((0.1, -0.2, 0.7), (0., 0., 0.02))).build_xml()
    assert 'pos="0.100 -0.200 0.700"' in custom_xml

    pick_model = build_shadow_model(template_name = 'bimanual_shadow_pick_place.xml.j2', model_name = 'shadow_pick_place')
    pick_data = mujoco.MjData(pick_model)
    pick_kin = ShadowKinematics(pick_model)
    hand_start = int(pick_model.jnt_qposadr[mujoco.mj_name2id(pick_model, mujoco.mjtObj.mjOBJ_JOINT, 'lh_tx')])

    q_hand = uniform((1, N_HAND_DOFS), -0.15, 0.45, generator = make_generator(11))
    pick_data.qpos[hand_start : hand_start + N_HAND_DOFS] = to_numpy(q_hand[0])
    mujoco.mj_fwdPosition(pick_model, pick_data)
    tip_pos = to_tensor(pick_data.geom_xpos[to_numpy(pick_kin.tip_geom_ids)])
    assert (tip_pos - pick_kin(q_hand)[0]).abs().max().item() < 1e-5

    t_frac = rearrange(linspace(0., 1., 20), 't -> t 1')
    ref_poses = stack((
        torch.lerp(tensor([[-0.05, 0.03, 0.04]]), tensor([[-0.16, 0.04, 0.04]]), t_frac),
        torch.lerp(tensor([[0.05, 0.03, 0.04]]), tensor([[0.16, 0.04, 0.04]]), t_frac)
    ), dim = 1)
    extracted = ObjectPoseExtractor(object_names = ('cube_left', 'cube_right'))(None, None, None, object_poses = ref_poses)
    assert len(extracted['events']) == 2

    pred_poses = ref_poses.clone()
    pred_poses[-1, 1] += tensor([0.08, 0., 0.])
    ref_forces = ones((20, 4)) * 2.5
    pred_forces = ref_forces.clone()
    pred_forces[8, 0] = 11.5
    ref_vis = ones((20, 8))

    report = RealTestReport(
        test_name = 'PickPlace-T01',
        actions_sent = zeros((20, N_ACT)),
        qpos_obs = zeros((20, N_KEYS + N_HAND_DOFS)),
        qvel_obs = zeros((20, N_KEYS + N_HAND_DOFS)),
        key_angles = zeros((20, N_KEYS)),
        score_eval = ScoreEval(2, 1, 1, 0, 1, 0.6667, [1], []),
        signals = dict(object_pos = pred_poses, contact_force = pred_forces, vision_feat = ref_vis.clone())
    )

    composite = CompositeSignalJudge(
        StateEventJudge(),
        ObjectPoseJudge(ref_poses),
        TactileForceJudge(ref_forces, max_safe_force = 8.),
        VisionFeatureJudge(ref_vis)
    )
    evals = composite.evaluate_all(report)
    assert [ev.modality for ev in evals] == ['state', 'pose', 'tactile', 'vision']
    assert [ev.error_count for ev in evals[1:]] == [1, 1, 0]
    assert composite(report).error_count == 3

    digest = build_failure_digest(
        1, report, evals, extracted['events'], ref_poses[0], PhysicsParams(),
        dict(hand_rmse = 0.03, key_rmse = 0.004), target_names = ('cube_left', 'cube_right')
    )
    proposal = RealToSimAgent('mock:qwen2.5-72b').propose(digest)
    assert any('signal_mismatch:pose' in cause for cause in proposal.root_causes)
    assert any('signal_mismatch:tactile' in cause for cause in proposal.root_causes)

# human2sim, audio judge, SysID & Real-to-Sim agent

def test_bimanual_real_video_human2sim_and_audio_extension(piano_capture):
    audio_sig = piano_capture.signals['audio']
    assert audio_sig['kb'].ncc_score > 0.55
    assert piano_capture.lh_det_rate > 0.95 and piano_capture.rh_det_rate > 0.95
    assert piano_capture.n_lh_notes >= 30 and piano_capture.n_rh_notes >= 60

    env = ShadowRealRobotEnv(piano_capture.extracted_events, piano_capture.total_steps, seed = 123)
    assert not hasattr(env, 'true_params') and not hasattr(env, '_true_params')

    judge = PianoAudioJudge(
        audio_sig['cqt_real_37'], audio_sig['audio_wav'], piano_capture.extracted_events, sr = audio_sig['sr']
    )
    assert isinstance(judge, SignalJudge) and judge.modality == 'audio'

    ideal_angles = zeros((piano_capture.total_steps, N_KEYS))
    for ev in piano_capture.extracted_events:
        ideal_angles[ev.start_step : min(piano_capture.total_steps, ev.start_step + ev.hold_steps), ev.note_idx] = 0.095

    audio_ideal = synthesize_piano_audio(ideal_angles, sample_rate = audio_sig['sr'])
    ideal_eval = judge.evaluate_audio(audio_ideal)
    assert ideal_eval.error_count == 0 and ideal_eval.similarity > 0.85

    grazed = ideal_angles.clone()
    for ev in piano_capture.extracted_events[:5]:
        grazed[ev.start_step : ev.start_step + 6, max(0, ev.note_idx - 1)] = 0.085
    grazed_eval = judge.evaluate_audio(synthesize_piano_audio(grazed, sample_rate = audio_sig['sr']))
    assert grazed_eval.metrics['extra_notes'] == 5 and grazed_eval.error_count == 5

    silent_eval = judge.evaluate_audio(torch.zeros_like(audio_ideal))
    assert silent_eval.similarity == 0. and silent_eval.error_count == len(piano_capture.extracted_events)

def test_piano_anti_cheat_hammer_escapement_and_hover_silence(shadow_model):
    # 1. Hovering fingers above the keyboard produces zero key presses and exact silence
    data = mujoco.MjData(shadow_model)
    ctrl_hover = zeros(N_HAND_DOFS)
    ctrl_hover[2] = 0.045
    ctrl_hover[22] = 0.045
    data.qpos[HAND_DOF_START:] = to_numpy(ctrl_hover)
    mujoco.mj_forward(shadow_model, data)
    angles_hover = []
    for _ in range(30):
        data.ctrl[:] = to_numpy(ctrl_hover)
        mujoco.mj_step(shadow_model, data, nstep = SUBSTEPS)
        angles_hover.append(to_tensor(data.qpos[:N_KEYS]))
    angles_hover_t = stack(angles_hover)
    assert angles_hover_t.max().item() < KEY_PRESS_THRESH
    assert synthesize_piano_audio(angles_hover_t).abs().max().item() == 0.

    # 2. Ultra-slow silent key creep (0 -> 0.08 rad over 1.0 s) fails hammer escapement -> ZERO sound & ZERO detected onsets
    from humanhand2sim.humanhand2sim import extract_key_presses
    angles_creep = zeros((80, N_KEYS))
    angles_creep[5:55, 20] = linspace(0., 0.08, 50)
    angles_creep[55:65, 20] = 0.08
    assert len(extract_key_presses(angles_creep)) == 0
    assert synthesize_piano_audio(angles_creep).abs().max().item() == 0.

    # 3. Same peak_ang (0.075 rad) struck softly vs briskly -> brisk strike is louder strictly from strike velocity dq_key
    angles_dyn = zeros((120, N_KEYS))
    angles_dyn[5:10, 20] = linspace(0., 0.075, 5)
    angles_dyn[10:30, 20] = 0.075
    angles_dyn[60:85, 20] = 0.075
    wav_dyn = synthesize_piano_audio(angles_dyn)
    half = len(wav_dyn) // 2
    rms_soft = wav_dyn[:half].square().mean().sqrt().item()
    rms_brisk = wav_dyn[half:].square().mean().sqrt().item()
    assert rms_brisk > rms_soft * 1.4

def test_shadow_sysid_exact_timestamp_alignment(piano_capture):
    env = ShadowRealRobotEnv(piano_capture.extracted_events, total_steps = 160, seed = 42)
    report = env.evaluate(open_loop(piano_capture.a_retarget), piano_capture.a_retarget[0], 'Align')

    gap_true = measure_sim_vs_real_gap(piano_capture.recon_body_pos, DEFAULT_REAL_PARAMS, report)
    assert gap_true['hand_rmse'] < 1e-4 and gap_true['key_rmse'] < 1e-4
    assert measure_sim_vs_real_gap(piano_capture.recon_body_pos, PhysicsParams(), report)['hand_rmse'] > 0.02

@pytest.mark.parametrize('preset', ('qwen2.5-72b', 'llama-3.3-70b', 'deepseek-r1', 'ollama-qwen'))
def test_pydantic_ai_realsim_agent_presets(piano_capture, realsim_digest, preset):
    assert preset in PUBLIC_MODEL_PRESETS
    _, label, mocked = resolve_model(preset)
    assert not mocked and len(label) > 0

    agent = RealToSimAgent(f'mock:{preset}')
    proposal = agent.propose(realsim_digest)
    assert agent.is_mocked
    assert proposal.physics_prior.identify_finger_bias and proposal.physics_prior.prioritize_gravity_sag
    assert len(proposal.sim_edits) > 0

    edits = SimEditConfig(len(piano_capture.extracted_events))
    applied = apply_proposal_to_edits(edits, proposal, verbose = False)
    assert applied['events_edited'] > 0 and edits.event_sample_weight.max().item() > 1.

def test_pydantic_ai_realsim_test_model_schema(realsim_digest):
    assert RealToSimAgent('test').propose(realsim_digest).physics_prior is not None

# supermimic world model & PCGrad BPTT

def test_supermimic_world_model_and_pcgrad_bptt(shadow_model, piano_capture):
    kin = ShadowKinematics(shadow_model)
    sched = BimanualSchedule(
        piano_capture.extracted_events, piano_capture.recon_strike_pos, piano_capture.a_retarget,
        piano_capture.total_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(hidden = 128)
    cotrainer = SuperMimicCoTrainer(
        num_members = 2,
        wm_hiddens = (128, 128),
        wm_horizon = 4,
        wm_updates = 2,
        wm_warmup_updates = 2,
        wm_batch_size = 16,
        wm_loss_gate = 10.,
        bptt_horizon = 4,
        bptt_updates = 2,
        bptt_batch_size = 16,
        warmup_iters = 0,
        stop_frac = 1.
    )

    gen = make_generator(0)
    batch, horizon = 16, 12
    states = torch.randn((batch, horizon, DIM_STATE), generator = gen) * 0.05
    next_states = states + torch.randn((batch, horizon, DIM_STATE), generator = gen) * 0.01
    a_del = repeat(piano_capture.a_retarget[:horizon], 'h a -> b h a', b = batch)

    cotrainer.add_rollout(WorldModelRollout(
        states = states,
        next_states = next_states,
        a_del = a_del,
        prev_act = a_del,
        t_steps = repeat(arange(120, 120 + horizon, dtype = torch.long), 'h -> b h', b = batch),
        sim_ctx = zeros((batch, DIM_SIM_CONTEXT)),
        world_strike = repeat(piano_capture.recon_strike_pos, 'k c -> b k c', b = batch),
        latency = ones(batch, dtype = torch.long)
    ))

    weights_before = [p.detach().clone() for p in policy.actor_net.parameters()]
    ref_step = [torch.randn_like(p) * 1e-3 for p in policy.actor_net.parameters()]
    edit_tensors = SimEditConfig(sched.n_events).as_tensors(cotrainer.device)

    stats = cotrainer.step_cotrain(policy, sched, kin, edit_tensors, ref_step, gen, it = 0, total_iters = 10)
    assert stats.bptt_active
    assert torch.isfinite(tensor(stats.wm_loss)) and torch.isfinite(tensor(stats.bptt_loss))
    delta = sum((p.detach() - prev).abs().sum().item() for p, prev in zip(policy.actor_net.parameters(), weights_before))
    assert delta > 0.
