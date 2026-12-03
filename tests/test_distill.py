import json
from pathlib import Path

import managym
import pytest
import torch

from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.eval.deals import build_deals
from jace.policy import encode_observations, load_policy, save_policy
from jace.studio.replay import load_recorded_games
from jace.studio.runs import discover_runs
from jace.train.distill import (
    DistillConfig,
    DistillExample,
    distill_policy,
    distillation_loss,
    evaluate_dataset_stats,
    run_distillation,
    soft_q_targets,
    wdl_target,
)


def test_soft_q_targets_and_wdl_target() -> None:
    soft = soft_q_targets((0.7, 0.5, 0.3), temperature=0.1)
    sharp = soft_q_targets((0.7, 0.5, 0.3), temperature=0.02)
    assert len(soft) == 3
    assert sum(soft) == pytest.approx(1.0, abs=1e-6)
    assert soft[0] > soft[1] > soft[2] > 0.0
    assert sharp[0] > soft[0]

    with pytest.raises(ValueError, match="non-empty"):
        soft_q_targets((), temperature=0.1)
    with pytest.raises(ValueError, match="positive"):
        soft_q_targets((0.5, 0.5), temperature=0.0)

    assert wdl_target(0.8) == pytest.approx((0.2, 0.0, 0.8), abs=1e-6)
    assert wdl_target(None, outcome=1.0) == (0.0, 0.0, 1.0)
    assert wdl_target(None, outcome=0.0) == (1.0, 0.0, 0.0)
    assert wdl_target(None, outcome=0.5) == (0.0, 1.0, 0.0)
    blended = wdl_target(0.6, outcome=1.0)
    assert blended == pytest.approx((0.2, 0.0, 0.8), abs=1e-6)
    assert sum(blended) == pytest.approx(1.0, abs=1e-6)


def test_distillation_loss_terms_and_z_loss_gradient() -> None:
    legal_mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    target_probs = torch.tensor([[0.7, 0.2, 0.1, 0.0], [0.25, 0.75, 0.0, 0.0]])
    value_targets = torch.tensor([[0.2, 0.0, 0.8], [0.7, 0.1, 0.2]])

    teacher_logits = torch.tensor([[2.0, 0.0, -1.0, -1e8], [1.0, 0.0, -1e8, -1e8]])
    teacher_logs = teacher_logits.masked_fill(~legal_mask, -torch.inf).log_softmax(dim=-1)

    base_logits = teacher_logits.clone()
    base_logits.requires_grad = True
    value_logits = torch.zeros((2, 3), requires_grad=True)
    bd_base = distillation_loss(
        base_logits,
        value_logits,
        target_probs=target_probs,
        teacher_logs=teacher_logs,
        value_targets=value_targets,
        legal_mask=legal_mask,
        kl_anchor=0.05,
        z_loss_coef=1e-3,
        value_coef=0.5,
    )
    assert bd_base.kl_loss == pytest.approx(0.0, abs=1e-5)
    assert bd_base.z_loss > 0.0
    assert bd_base.ce_loss > 0.0
    assert bd_base.value_loss > 0.0

    bd_base.total.backward()
    assert base_logits.grad is not None
    assert torch.isfinite(base_logits.grad).all()
    assert value_logits.grad is not None
    assert torch.isfinite(value_logits.grad).all()

    shifted_logits = (teacher_logits + 10.0).detach()
    shifted_logits.requires_grad = True
    bd_shifted = distillation_loss(
        shifted_logits,
        value_logits.detach(),
        target_probs=target_probs,
        teacher_logs=teacher_logs,
        value_targets=value_targets,
        legal_mask=legal_mask,
        kl_anchor=0.05,
        z_loss_coef=1e-3,
        value_coef=0.5,
    )
    # Shifting valid logits up preserves CE and KL but strictly increases z-loss.
    assert bd_shifted.ce_loss == pytest.approx(bd_base.ce_loss, abs=1e-4)
    assert bd_shifted.kl_loss == pytest.approx(bd_base.kl_loss, abs=1e-4)
    assert bd_shifted.z_loss > bd_base.z_loss * 5.0

    # Diverging student produces positive reverse-KL anchor loss.
    diverged_logits = torch.tensor([[-2.0, 3.0, 0.0, -1e8], [-1.0, 2.0, -1e8, -1e8]])
    bd_div = distillation_loss(
        diverged_logits,
        value_logits.detach(),
        target_probs=target_probs,
        teacher_logs=teacher_logs,
        value_targets=value_targets,
        legal_mask=legal_mask,
    )
    assert bd_div.kl_loss > 0.1


def test_run_distillation_two_game_end_to_end_and_studio_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    init_agent, obs_spec = build_agent(hidden_dim=32, attention_layers=1)
    init_ckpt = tmp_path / "init.safetensors"
    save_policy(init_agent, obs_spec, path=init_ckpt)

    runs_root = tmp_path / "runs"
    out_dir = runs_root / "exp1" / "smoke"
    cfg = DistillConfig(
        init_checkpoint=init_ckpt,
        out_dir=out_dir,
        collect_games=2,
        worlds=2,
        horizon=4,
        confidence_skip_prob=0.999,
        anchor_keep_prob=1.0,
        target_temperature=0.1,
        epochs=3,
        batch_size=8,
        lr=1e-3,
        kl_anchor=0.05,
        z_loss_coef=1e-3,
        value_coef=0.5,
        eval_deals=1,
        eval_workers=1,
        max_actions=80,
        collect_seed=17,
        seed=101,
        device="cpu",
    )
    summary = run_distillation(cfg)

    assert summary.collected_games == 2
    assert summary.collected_rows > 0
    assert summary.searched_rows > 0
    assert summary.eval_vs_heuristic is not None
    assert summary.eval_vs_init is not None

    ckpt_path = Path(summary.checkpoint)
    spec_path = Path(summary.policy_spec)
    assert ckpt_path.is_file()
    assert spec_path.is_file()
    reloaded, reloaded_obs = load_policy(ckpt_path)
    assert reloaded.policy_spec.hidden_dim == 32
    assert reloaded_obs.max_actions == obs_spec.max_actions

    metrics_lines = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    train_rows = [row for row in metrics_lines if row.get("kind") == "train"]
    eval_rows = [row for row in metrics_lines if row.get("kind") == "eval"]
    assert len(train_rows) == 3
    assert len(eval_rows) == 1
    assert train_rows[-1]["total_loss"] < train_rows[0]["total_loss"]
    assert train_rows[-1]["z_loss"] < train_rows[0]["z_loss"]
    assert "saturation_999_before" in eval_rows[0]
    assert "saturation_999_after" in eval_rows[0]
    assert "held_out_det_win_rate" in eval_rows[0]
    assert "held_out_det_vs_init_win_rate" in eval_rows[0]

    games_file = out_dir / "games" / "eval-iter-0003.jsonl"
    assert games_file.is_file()
    recorded = load_recorded_games(games_file, run_id="exp1/smoke", iteration=3)
    assert len(recorded) == 4  # 1 mirrored deal (2 legs) vs heuristic + 1 mirrored deal (2 legs) vs init

    discovered = discover_runs(runs_root)
    assert len(discovered) == 1
    assert discovered[0].status == "completed"
    assert discovered[0].checkpoints == (3,)


def test_distill_policy_reduces_loss_on_synthetic_q_targets(tmp_path: Path) -> None:
    torch.manual_seed(11)
    agent, obs_spec = build_agent(hidden_dim=32, attention_layers=1)
    deals = build_deals(elemental_decks()[:2], count=2, seed=5, decklists="closed")
    examples: list[DistillExample] = []
    for deal in deals:
        env = managym.Env(seed=deal.seed, skip_trivial=True)
        obs, _ = env.reset(deal.game_setup())
        for _ in range(30):
            if env.is_game_over() or len(examples) >= 16:
                break
            n_act = len(obs.action_space.actions)
            if 2 <= n_act <= obs_spec.max_actions:
                q_vals = [0.85] + [0.15] * (n_act - 1)
                examples.append(
                    DistillExample(
                        encoded_obs=encode_observations([obs], obs_spec),
                        num_actions=n_act,
                        target_probs=soft_q_targets(q_vals, temperature=0.1),
                        wdl_target=wdl_target(0.85, outcome=1.0),
                        was_searched=True,
                    )
                )
            obs, _, term, trunc, _ = env.step(0)
            if term or trunc:
                break
    assert len(examples) >= 6

    teacher_logs, _ = evaluate_dataset_stats(agent, examples, batch_size=8)
    cfg = DistillConfig(
        init_checkpoint=tmp_path / "unused.safetensors",
        out_dir=tmp_path / "out",
        epochs=4,
        batch_size=8,
        lr=3e-3,
        kl_anchor=0.05,
        z_loss_coef=1e-3,
        value_coef=0.5,
        seed=3,
        device="cpu",
    )
    history = distill_policy(agent, examples, teacher_logs=teacher_logs, cfg=cfg)
    assert len(history) == 4
    assert history[-1].total_loss < history[0].total_loss * 0.9
    assert history[-1].ce_loss < history[0].ce_loss
