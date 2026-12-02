# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU coverage for loss aggregation modes."""

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import PROMPT_LOSS_AGG_MODES, agg_loss, compute_row_loss_weights, compute_value_loss
from verl.utils import tensordict_utils as tu
from verl.utils.metric import Metric, reduce_metrics
from verl.utils.py_functional import append_to_dict
from verl.workers.config import ActorConfig, OptimizerConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import left_right_2_no_padding


def test_token_sum_masks_tokens_and_scales_for_dp():
    loss_mat = torch.tensor([[1.0, 2.0, 30.0], [4.0, 50.0, 6.0]])
    loss_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])

    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum", dp_size=4)

    assert loss.item() == pytest.approx((1.0 + 2.0 + 4.0 + 6.0) * 4)


@pytest.mark.parametrize("num_micro_batches", [1, 2, 4])
def test_token_sum_is_microbatch_invariant(num_micro_batches):
    loss_mat = torch.arange(1, 25, dtype=torch.float32).reshape(8, 3)
    loss_mask = torch.tensor([[1.0, 1.0, 0.0]] * 8)
    step = loss_mat.shape[0] // num_micro_batches

    accumulated = sum(
        agg_loss(loss_mat[i : i + step], loss_mask[i : i + step], loss_agg_mode="token-sum")
        for i in range(0, loss_mat.shape[0], step)
    )
    whole = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum")

    torch.testing.assert_close(accumulated, whole)


@pytest.mark.parametrize("dp_size", [2, 4])
def test_token_sum_matches_global_sum_after_fsdp_mean_reduction(dp_size):
    loss_mat = torch.arange(1, 25, dtype=torch.float32).reshape(8, 3)
    loss_mask = torch.tensor([[1.0, 1.0, 0.0]] * 8)
    rank_step = loss_mat.shape[0] // dp_size

    rank_losses = [
        agg_loss(
            loss_mat[i : i + rank_step],
            loss_mask[i : i + rank_step],
            loss_agg_mode="token-sum",
            dp_size=dp_size,
        )
        for i in range(0, loss_mat.shape[0], rank_step)
    ]
    fsdp_reduced = torch.stack(rank_losses).mean()
    global_sum = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-sum")

    torch.testing.assert_close(fsdp_reduced, global_sum)


def _agent_multi_trajectory_fixture():
    """Two active prompts + one synthetic padding prompt, with multi-session and multi-trajectory rows.

    Layout (8 rows, max_resp_len=6):
      - row 0: prompt_alpha_1, session 0, traj 0 -> 2 valid tokens (total session 0 = 5)
      - row 1: prompt_alpha_1, session 0, traj 1 -> 3 valid tokens (total session 0 = 5)
      - row 2: prompt_alpha_1, session 1, traj 0 -> 5 valid tokens (total prompt_alpha_1 = 10, S=2)
      - row 3: prompt_alpha_1, session 2, traj 0 -> 0 valid tokens (unfinished masked episode; excluded from S)
      - row 4: prompt_beta,    session 0, traj 0 -> 1 valid token  (total prompt_beta = 4, S=2)
      - row 5: prompt_beta,    session 1, traj 0 -> 3 valid tokens (total prompt_beta = 4, S=2)
      - row 6: pad_deadbeef,   session 0, traj 0 -> 0 valid tokens (synthetic padding; excluded from U)
      - row 7: pad_deadbeef,   session 1, traj 0 -> 0 valid tokens (synthetic padding; excluded from U)
    """
    batch_keys = [
        "prompt_alpha_1_0_0",
        "prompt_alpha_1_0_1",
        "prompt_alpha_1_1_0",
        "prompt_alpha_1_2_0",
        "prompt_beta_0_0",
        "prompt_beta_1_0",
        "pad_deadbeef_0_0",
        "pad_deadbeef_1_0",
    ]
    lengths = [2, 3, 5, 0, 1, 3, 0, 0]
    loss_mask = torch.zeros((8, 6), dtype=torch.float32)
    for row_idx, length in enumerate(lengths):
        loss_mask[row_idx, :length] = 1.0
    g = torch.Generator().manual_seed(42)
    loss_mat = torch.randn((8, 6), generator=g, dtype=torch.float32)
    return batch_keys, loss_mat, loss_mask


def test_prompt_mean_and_prompt_mean_session_mean_exact_formulas():
    batch_keys, loss_mat, loss_mask = _agent_multi_trajectory_fixture()

    # 1. prompt-mean: U=2 active prompts; T_alpha=10, T_beta=4
    pm_weights = compute_row_loss_weights(loss_mask, "prompt-mean", batch_keys=batch_keys)
    expected_pm_weights = torch.tensor(
        [1 / 20, 1 / 20, 1 / 20, 0.0, 1 / 8, 1 / 8, 0.0, 0.0],
        dtype=torch.float32,
    )
    torch.testing.assert_close(pm_weights, expected_pm_weights)
    torch.testing.assert_close((pm_weights * loss_mask.sum(dim=-1)).sum(), torch.tensor(1.0))

    alpha_sum = (loss_mat[:3] * loss_mask[:3]).sum()
    beta_sum = (loss_mat[4:6] * loss_mask[4:6]).sum()
    expected_pm_loss = 0.5 * (alpha_sum / 10.0 + beta_sum / 4.0)
    actual_pm_loss = agg_loss(loss_mat, loss_mask, loss_agg_mode="prompt-mean", row_loss_weights=pm_weights)
    torch.testing.assert_close(actual_pm_loss, expected_pm_loss)

    # 2. prompt-mean-session-mean: U=2; S_alpha=2 (T_{a,0}=5, T_{a,1}=5), S_beta=2 (T_{b,0}=1, T_{b,1}=3)
    pmsm_weights = compute_row_loss_weights(loss_mask, "prompt-mean-session-mean", batch_keys=batch_keys)
    expected_pmsm_weights = torch.tensor(
        [1 / 20, 1 / 20, 1 / 20, 0.0, 1 / 4, 1 / 12, 0.0, 0.0],
        dtype=torch.float32,
    )
    torch.testing.assert_close(pmsm_weights, expected_pmsm_weights)
    torch.testing.assert_close((pmsm_weights * loss_mask.sum(dim=-1)).sum(), torch.tensor(1.0))

    alpha_s0_mean = (loss_mat[:2] * loss_mask[:2]).sum() / 5.0
    alpha_s1_mean = (loss_mat[2] * loss_mask[2]).sum() / 5.0
    beta_s0_mean = (loss_mat[4] * loss_mask[4]).sum() / 1.0
    beta_s1_mean = (loss_mat[5] * loss_mask[5]).sum() / 3.0
    expected_pmsm_loss = 0.5 * (0.5 * (alpha_s0_mean + alpha_s1_mean) + 0.5 * (beta_s0_mean + beta_s1_mean))
    actual_pmsm_loss = agg_loss(
        loss_mat, loss_mask, loss_agg_mode="prompt-mean-session-mean", row_loss_weights=pmsm_weights
    )
    torch.testing.assert_close(actual_pmsm_loss, expected_pmsm_loss)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_prompt_modes_are_invariant_to_session_trajectory_splitting(mode):
    """Splitting a single session's generated tokens across multiple trajectories preserves exact loss and grads."""
    base_tokens = torch.tensor([1.5, -0.5, 2.0, 0.25, -1.25], requires_grad=True)
    sibling_tokens = torch.tensor([0.8, -0.4], requires_grad=True)

    # Unsplit session 0 (5 tokens in 1 row) + session 1 (2 tokens in 1 row)
    unsplit_mat = torch.zeros((2, 5))
    unsplit_mat[0, :5] = base_tokens
    unsplit_mat[1, :2] = sibling_tokens
    unsplit_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.float32)
    unsplit_keys = ["uidA_0_0", "uidB_0_0"]
    unsplit_w = compute_row_loss_weights(unsplit_mask, mode, batch_keys=unsplit_keys)
    unsplit_loss = agg_loss(unsplit_mat, unsplit_mask, loss_agg_mode=mode, row_loss_weights=unsplit_w)
    unsplit_grads = torch.autograd.grad(unsplit_loss, (base_tokens, sibling_tokens))

    # Split session 0 into 3 trajectories ([2 tokens], [3 tokens], [0 tokens])
    split_mat = torch.zeros((4, 5))
    split_mat[0, :2] = base_tokens[:2]
    split_mat[1, :3] = base_tokens[2:]
    split_mat[3, :2] = sibling_tokens
    split_mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.float32)
    split_keys = ["uidA_0_0", "uidA_0_1", "uidA_0_2", "uidB_0_0"]
    split_w = compute_row_loss_weights(split_mask, mode, batch_keys=split_keys)
    split_loss = agg_loss(split_mat, split_mask, loss_agg_mode=mode, row_loss_weights=split_w)
    split_grads = torch.autograd.grad(split_loss, (base_tokens, sibling_tokens))

    torch.testing.assert_close(split_loss, unsplit_loss)
    torch.testing.assert_close(split_grads[0], unsplit_grads[0])
    torch.testing.assert_close(split_grads[1], unsplit_grads[1])


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("num_micro_batches", [1, 2])
def test_prompt_modes_microbatch_and_dp_reduction_invariance(mode, dp_size, num_micro_batches):
    """Sharding across DP ranks and accumulating across micro-batches recovers the exact global loss and gradient."""
    batch_keys, base_mat, loss_mask = _agent_multi_trajectory_fixture()
    weights = compute_row_loss_weights(loss_mask, mode, batch_keys=batch_keys)

    whole_mat = base_mat.clone().requires_grad_(True)
    whole_loss = agg_loss(whole_mat, loss_mask, loss_agg_mode=mode, row_loss_weights=weights)
    whole_loss.backward()

    sharded_mat = base_mat.clone().requires_grad_(True)
    rows_per_rank = base_mat.shape[0] // dp_size
    rows_per_mb = rows_per_rank // num_micro_batches
    rank_losses = []
    for r in range(dp_size):
        r_start = r * rows_per_rank
        mb_sum = sum(
            agg_loss(
                sharded_mat[r_start + m * rows_per_mb : r_start + (m + 1) * rows_per_mb],
                loss_mask[r_start + m * rows_per_mb : r_start + (m + 1) * rows_per_mb],
                loss_agg_mode=mode,
                dp_size=dp_size,
                row_loss_weights=weights[r_start + m * rows_per_mb : r_start + (m + 1) * rows_per_mb],
            )
            for m in range(num_micro_batches)
        )
        rank_losses.append(mb_sum)

    fsdp_reduced_loss = torch.stack(rank_losses).mean()
    fsdp_reduced_loss.backward()

    torch.testing.assert_close(fsdp_reduced_loss, whole_loss)
    torch.testing.assert_close(sharded_mat.grad, whole_mat.grad)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_ppo_loss_and_value_loss_plumb_row_loss_weights_and_multi_minibatch_scaling(mode):
    """End-to-end check on ppo_loss (PG + entropy + KL) and compute_value_loss across K=2 mini-batches."""
    prompt_len, resp_len = 2, 4
    seq_len = prompt_len + resp_len
    batch_keys = ["p0_0_0", "p0_1_0", "p1_0_0", "p1_1_0"]
    response_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.long)

    g = torch.Generator().manual_seed(7)
    old_lp = -torch.rand((4, resp_len), generator=g)
    cur_lp = old_lp + 0.05 * torch.randn((4, resp_len), generator=g)
    ref_lp = old_lp - 0.03 * torch.randn((4, resp_len), generator=g)
    entropy_resp = torch.rand((4, resp_len), generator=g)
    advantages = torch.tensor([[1.0] * 4, [-1.0] * 4, [0.5] * 4, [-0.5] * 4])

    base_weights = compute_row_loss_weights(response_mask, mode, batch_keys=batch_keys)

    def _run_ppo_slice(slc: slice, weight_scale: float, dp_size: int = 1):
        bs = len(range(*slc.indices(4)))
        td = TensorDict(
            {
                "prompts": torch.zeros((bs, prompt_len), dtype=torch.long),
                "responses": torch.zeros((bs, resp_len), dtype=torch.long),
                "input_ids": torch.zeros((bs, seq_len), dtype=torch.long),
                "attention_mask": torch.ones((bs, seq_len), dtype=torch.long),
                "position_ids": torch.arange(seq_len).unsqueeze(0).expand(bs, -1).clone(),
                "response_mask": response_mask[slc].clone(),
                "old_log_probs": old_lp[slc].clone(),
                "ref_log_prob": ref_lp[slc].clone(),
                "advantages": advantages[slc].clone(),
                "row_loss_weights": base_weights[slc] * weight_scale,
            },
            batch_size=[bs],
        )
        tu.assign_non_tensor(
            td,
            dp_size=dp_size,
            batch_num_tokens=int(response_mask[slc].sum()),
            global_batch_size=bs,
        )
        td = left_right_2_no_padding(td)
        lp_rows, ent_rows = [], []
        for idx in range(*slc.indices(4)):
            lp_row = torch.zeros(seq_len)
            ent_row = torch.zeros(seq_len)
            lp_row[prompt_len - 1 : prompt_len - 1 + resp_len] = cur_lp[idx]
            ent_row[prompt_len - 1 : prompt_len - 1 + resp_len] = entropy_resp[idx]
            lp_rows.append(lp_row)
            ent_rows.append(ent_row)
        model_out = {
            "log_probs": torch.nested.as_nested_tensor(lp_rows, layout=torch.jagged),
            "entropy": torch.nested.as_nested_tensor(ent_rows, layout=torch.jagged),
        }
        cfg = ActorConfig(
            strategy="fsdp",
            rollout_n=2,
            ppo_micro_batch_size_per_gpu=1,
            loss_agg_mode=mode,
            entropy_coeff=0.01,
            use_kl_loss=True,
            kl_loss_coef=0.02,
            optim=OptimizerConfig(lr=1e-6),
        )
        return ppo_loss(cfg, model_out, td)

    full_loss, full_metrics = _run_ppo_slice(slice(0, 4), weight_scale=1.0)

    # Simulate K=2 mini-batches where TrainingWorker.train_mini_batch scales row_loss_weights by K=2
    mb_losses = []
    agg_metrics: dict = {}
    for mb_slice in (slice(0, 2), slice(2, 4)):
        mb_loss, mb_metrics = _run_ppo_slice(mb_slice, weight_scale=2.0)
        mb_losses.append(mb_loss)
        resolved = {k: Metric.aggregate_dp([v]) if isinstance(v, Metric) else v for k, v in mb_metrics.items()}
        append_to_dict(agg_metrics, resolved)
    reduced = reduce_metrics(agg_metrics)

    torch.testing.assert_close(torch.stack(mb_losses).mean(), full_loss)
    assert reduced["actor/pg_loss"] == pytest.approx(full_metrics["actor/pg_loss"].aggregate(), rel=1e-5)
    assert reduced["actor/entropy_loss"] == pytest.approx(full_metrics["actor/entropy_loss"].aggregate(), rel=1e-5)
    assert reduced["kl_loss"] == pytest.approx(full_metrics["kl_loss"].aggregate(), rel=1e-5)

    # Value loss also honors row_loss_weights
    vpreds = torch.randn((4, resp_len), generator=g)
    values = torch.randn((4, resp_len), generator=g)
    returns = torch.randn((4, resp_len), generator=g)
    vf_whole, _ = compute_value_loss(
        vpreds,
        returns,
        values,
        response_mask.float(),
        cliprange_value=0.5,
        loss_agg_mode=mode,
        row_loss_weights=base_weights,
    )
    vf_accum = sum(
        compute_value_loss(
            vpreds[i : i + 2],
            returns[i : i + 2],
            values[i : i + 2],
            response_mask[i : i + 2].float(),
            cliprange_value=0.5,
            loss_agg_mode=mode,
            row_loss_weights=base_weights[i : i + 2],
        )[0]
        for i in (0, 2)
    )
    torch.testing.assert_close(vf_accum, vf_whole)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_prompt_modes_all_zero_mask_and_validation_errors(mode):
    zero_mask = torch.zeros((3, 4))
    loss_mat = torch.ones((3, 4), requires_grad=True)
    keys = ["u0_0_0", "u0_1_0", "u1_0_0"]
    zero_w = compute_row_loss_weights(zero_mask, mode, batch_keys=keys)
    assert torch.equal(zero_w, torch.zeros(3))

    loss = agg_loss(loss_mat, zero_mask, loss_agg_mode=mode, row_loss_weights=zero_w)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(loss_mat.grad, torch.zeros_like(loss_mat))

    # uids + session_ids fallback without batch_keys
    uid_weights = compute_row_loss_weights(
        torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
        mode,
        uids=["u0", "u0"],
        session_ids=[0, 1],
    )
    assert uid_weights.shape == (2,)
    torch.testing.assert_close((uid_weights * torch.tensor([2.0, 1.0])).sum(), torch.tensor(1.0))

    with pytest.raises(ValueError, match="requires row_loss_weights"):
        agg_loss(loss_mat, zero_mask, loss_agg_mode=mode)
