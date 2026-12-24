import math
import pytest
import torch
from torch import zeros

from humanhand2sim import (
    PIANO_CONTACT_SPEC,
    PIANO_CRITIC_OBS_DIM,
    BimanualShadowActorCritic,
    BipartiteContactHead,
    BipartiteContactSpec,
    BipartiteContactStats,
    DomainRandRange,
    PhysicsParams,
    PPOTrainer,
    ShadowRealRobotEnv,
    build_bipartite_contact_targets
)
from humanhand2sim.humanhand2sim import (
    BimanualSchedule,
    N_ACT,
    N_KEYS,
    OBS_DIM,
    evaluate_in_sim,
    train_bc
)
from humanhand2sim.audio import run_piano_human2sim
from humanhand2sim.violin import (
    N_VIOLIN_DOFS,
    VIOLIN_CONTACT_SPEC,
    VIOLIN_CRITIC_OBS_DIM,
    VIOLIN_OBS_DIM,
    VIOLIN_VISION_FOVY,
    ViolinDomainRandRange,
    ViolinPhysicsParams,
    ViolinPPOTrainer,
    ViolinRealRobotEnv,
    ViolinSchedule,
    evaluate_violin_in_sim,
    run_violin_human2sim,
    train_violin_bc
)


def test_actor_critic_latents_match_forward_and_preserve_state_dict():
    torch.manual_seed(0)
    policy = BimanualShadowActorCritic(obs_dim = 64, act_dim = 12, hidden = 48)
    obs = torch.randn(10, 64)
    act = torch.randn(10, 12)

    lp1, val1, ent1 = policy.evaluate(obs, act)
    lp2, val2, ent2, ah, ch = policy.evaluate(obs, act, return_latents = True)

    assert ah.shape == (10, 48) and ch.shape == (10, 48)
    assert torch.allclose(lp1, lp2, atol = 1e-6)
    assert torch.allclose(val1, val2, atol = 1e-6)
    assert torch.allclose(ent1, ent2, atol = 1e-6)
    assert torch.allclose(policy.actor_mean(obs), torch.tanh(policy.actor_net.layers[-1](ah)), atol = 1e-6)
    expected_val = policy.popart(ch) if policy.popart is not None else policy.critic_net.layers[-1](ch).squeeze(-1)
    assert torch.allclose(policy.value(obs), expected_val, atol = 1e-6)

    # verify supermimic_pytorch.PopArt output preservation & legacy checkpoint migration
    val_before = policy.value(obs).clone()
    policy.popart.update_stats(torch.randn(64) * 500. + 1500.)
    assert torch.allclose(policy.value(obs), val_before, rtol = 1e-4, atol = 1e-3)

    legacy = BimanualShadowActorCritic(obs_dim = 64, act_dim = 12, hidden = 48, use_popart = False)
    migrated = BimanualShadowActorCritic(obs_dim = 64, act_dim = 12, hidden = 48, use_popart = True)
    migrated.load_state_dict(legacy.state_dict())
    assert torch.allclose(migrated.value(obs), legacy.value(obs), atol = 1e-6)


def test_bipartite_contact_targets_right_censoring_done_and_onset():
    spec = BipartiteContactSpec(num_emb = 2, num_env = 3, env_dim = 4, competitive_groups = ((0, 1, 2),))
    head = BipartiteContactHead(ctx_dim = 16, spec = spec, num_bins = 4, bin_width = 4, onset_only = True)

    # (B=2, H=16)
    emb_c = zeros(2, 16, 2)
    env_c = zeros(2, 16, 3)
    pair_c = zeros(2, 16, 2, 3)
    dones = zeros(2, 16)
    dones[:, -1] = 1.

    # World 0: emb 0 already in contact from init_emb -> ongoing t=0..2 ignored; fresh onset at t=9 on env 2 (bin 2)
    emb_c[0, 0:3, 0] = 1.
    emb_c[0, 9, 0] = 1.; env_c[0, 9, 2] = 1.; pair_c[0, 9, 0, 2] = 1.

    # World 1: episode ends early at t=5; post-done contact at t=10 must be masked out
    dones[1, 5] = 1.
    emb_c[1, 5, 1] = 1.; env_c[1, 5, 1] = 1.; pair_c[1, 5, 1, 1] = 1.
    emb_c[1, 10, 0] = 1.; env_c[1, 10, 0] = 1.; pair_c[1, 10, 0, 0] = 1.

    init_emb = torch.tensor([[1., 0.], [0., 0.]])
    init_env = zeros(2, 3)
    tgts = build_bipartite_contact_targets(head, emb_c, env_c, pair_c, dones, init_emb = init_emb, init_env = init_env)

    # World 0, t=0 (flat 0): emb 0 skips ongoing contact, hits bin 2 on env 2; emb 1 no contact (full window -> valid)
    assert tgts['emb_reach'][0, 0].item() == 2 and tgts['emb_cutoff'][0, 0].item() == 4
    assert tgts['where_pairs'][0, 0, 2].item() == 1. and tgts['where_mask'][0, 0].item()
    assert tgts['emb_reach'][0, 1].item() == -1 and tgts['where_mask'][0, 1].item()

    # World 1, t=0 (flat 16): emb 0 post-done contact masked -> censored (cutoff=1), where_mask=False
    assert tgts['emb_reach'][16, 0].item() == -1 and tgts['emb_cutoff'][16, 0].item() == 1
    assert not tgts['where_mask'][16, 0].item()
    # World 1, t=0: emb 1 hits at terminal step 5 (bin 1) on env 1 -> valid
    assert tgts['emb_reach'][16, 1].item() == 1 and tgts['where_pairs'][16, 1, 1].item() == 1.
    assert tgts['where_mask'][16, 1].item()


@pytest.mark.parametrize('env_competitive', (False, True))
def test_bipartite_head_forward_loss_and_plan_vec(env_competitive):
    torch.manual_seed(5)
    spec = BipartiteContactSpec(num_emb = 4, num_env = 6, env_dim = 8, competitive_groups = ((0, 1, 2), (3, 4, 5)))
    head = BipartiteContactHead(
        ctx_dim = 32, spec = spec, dim = 32, heads = 4,
        num_bins = 4, bin_width = 3, onset_only = True, env_competitive = env_competitive, dim_action = 6
    )
    b, h = 4, 14
    emb_c = (torch.rand(b, h, 4) > 0.8).float()
    env_c = (torch.rand(b, h, 6) > 0.8).float()
    pair_c = (emb_c[:, :, :, None] * env_c[:, :, None, :])
    dones = zeros(b, h); dones[:, -1] = 1.

    tgts = build_bipartite_contact_targets(head, emb_c, env_c, pair_c, dones)
    ctx = torch.randn(b * h, 32, requires_grad = True)
    env_raw = torch.randn(b * h, 6, 8)
    act = torch.randn(b * h, 6)

    out = head(ctx, env_raw, action = act)
    plan = head.make_plan_vec(out)
    assert plan.shape == (b * h, head.plan_dim)
    assert (plan >= 0.).all() and (plan <= 1.).all()

    loss, stats = head.compute_loss(out, tgts)
    assert isinstance(stats, BipartiteContactStats) and math.isfinite(loss.item())
    loss.backward()
    assert ctx.grad is not None and ctx.grad.abs().sum().item() > 0.


@pytest.mark.parametrize('use_contact_aux,use_contact_plan', ((True, False), (False, True)))
def test_piano_vision_asym_bipartite_and_deploy_rollout(use_contact_aux, use_contact_plan):
    cap = run_piano_human2sim(data_dir = 'data', use_cache = True)
    short_steps = 30
    short_events = [ev for ev in cap.extracted_events if ev.start_step < short_steps - 4][:3]
    sched = BimanualSchedule(
        short_events, cap.recon_strike_pos, cap.a_retarget[:short_steps], short_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(
        obs_dim = OBS_DIM, critic_obs_dim = PIANO_CRITIC_OBS_DIM, act_dim = N_ACT, hidden = 48,
        use_vision = True, vision_image_size = (16, 24), vision_dim = 16,
        vision_depth = 1, vision_dim_proj = 8, vision_dim_out = 32,
        contact_plan_spec = PIANO_CONTACT_SPEC if use_contact_plan else None,
        plan_dim_hidden = 32, plan_num_bins = 3, plan_bin_width = 3
    )
    bc_res = train_bc(policy, sched, cap.recon_body_pos, epochs = 2, planner_epochs = 2, num_worlds = 2, batch_size = 32, seed = 2)
    assert math.isfinite(bc_res['bc_mse'])

    trainer = PPOTrainer(
        policy, sched, cap.recon_body_pos, PhysicsParams(), DomainRandRange(piano_dx = 0.003, piano_dy = 0.003),
        nworld = 4, horizon = 12, ppo_epochs = 1, minibatch = 24,
        use_contact_aux = use_contact_aux, contact_num_bins = 3, contact_bin_width = 3,
        contact_warmup_iters = 1, verbose = False, seed = 21
    )
    res = trainer.train(iters = 2)
    assert trainer.asymmetric_critic and trainer.vis_rig is not None
    assert all(math.isfinite(row['contact_loss']) for row in res['history'])

    sim_eval = evaluate_in_sim(policy, sched, cap.recon_body_pos, PhysicsParams())
    assert sim_eval.qpos.shape[0] == short_steps
    real_env = ShadowRealRobotEnv(short_events, short_steps, seed = 99)
    report = real_env.evaluate(policy.make_deploy_fn(sched), sched.event_init_a[0], 'piano_bip_smoke')
    assert report.key_angles.shape == (short_steps, N_KEYS)


@pytest.mark.parametrize('use_contact_aux,use_contact_plan', ((True, False), (False, True)))
def test_violin_vision_asym_bipartite_and_deploy_rollout(use_contact_aux, use_contact_plan):
    cap = run_violin_human2sim(data_dir = 'data', start_sec = 15.5, duration_sec = 28.4, use_cache = True)
    short_steps = 30
    short_events = [ev for ev in cap.extracted_events if ev.start_step < short_steps - 4][:3]
    sched = ViolinSchedule(
        short_events, cap.note_stop_pos, cap.bow_pos_world, cap.a_retarget[:short_steps], short_steps, use_human_prior = True
    )
    policy = BimanualShadowActorCritic(
        obs_dim = VIOLIN_OBS_DIM, critic_obs_dim = VIOLIN_CRITIC_OBS_DIM, act_dim = N_ACT, hidden = 48,
        use_vision = True, vision_image_size = (16, 24), vision_fovy = VIOLIN_VISION_FOVY,
        vision_dim = 16, vision_depth = 1, vision_dim_proj = 8, vision_dim_out = 32,
        contact_plan_spec = VIOLIN_CONTACT_SPEC if use_contact_plan else None,
        plan_dim_hidden = 32, plan_num_bins = 3, plan_bin_width = 3
    )
    bc_res = train_violin_bc(policy, sched, epochs = 2, planner_epochs = 2, num_worlds = 2, batch_size = 32, seed = 3)
    assert math.isfinite(bc_res['bc_mse'])

    trainer = ViolinPPOTrainer(
        policy, sched, ViolinPhysicsParams(), ViolinDomainRandRange(violin_dx = 0.003, violin_dy = 0.003),
        nworld = 4, horizon = 12, ppo_epochs = 1, minibatch = 24,
        use_contact_aux = use_contact_aux, contact_num_bins = 3, contact_bin_width = 3,
        contact_warmup_iters = 1, verbose = False, seed = 23
    )
    res = trainer.train(iters = 2)
    assert trainer.asymmetric_critic and trainer.vis_rig is not None
    assert all(math.isfinite(row['contact_loss']) for row in res['history'])

    sim_eval = evaluate_violin_in_sim(policy, sched, ViolinPhysicsParams())
    assert sim_eval.qpos.shape[0] == short_steps
    real_env = ViolinRealRobotEnv(short_events, short_steps, seed = 99)
    report = real_env.evaluate(policy.make_deploy_fn(sched), sched.event_init_a[0], 'violin_bip_smoke')
    assert report.violin_q.shape == (short_steps, N_VIOLIN_DOFS)
