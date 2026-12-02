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

from verl.trainer.ppo.core_algos import PROMPT_LOSS_AGG_MODES, agg_loss, compute_prompt_loss_weights
from verl.utils import tensordict_utils as tu
from verl.utils.metric import Metric, reduce_metrics
from verl.utils.py_functional import append_to_dict
from verl.workers.config import ActorConfig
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


def test_prompt_mean_token_mean_exact_value_and_padding_exclusion():
    # Prompt A (uid with underscores): 2 sessions, session 0 has 2 trajectories (2 + 1 = 3 tokens),
    # session 1 has 1 trajectory (1 token) -> T_A = 4 tokens.
    # Prompt B: 1 session, 1 trajectory (2 tokens) -> T_B = 2 tokens.
    # Prompt pad_uid: synthetic zero-mask padding row -> excluded from active prompt count U=2.
    keys = [
        "prompt_a_0_0",
        "prompt_a_0_1",
        "prompt_a_1_0",
        "prompt_b_0_0",
        "pad123_0_0",
    ]
    loss_mat = torch.tensor(
        [
            [2.0, 6.0, 99.0],
            [4.0, 99.0, 99.0],
            [8.0, 99.0, 99.0],
            [10.0, 20.0, 99.0],
            [500.0, 500.0, 500.0],
        ],
        dtype=torch.float32,
    )
    loss_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    weights = compute_prompt_loss_weights(loss_mask, keys, "prompt-mean-token-mean")
    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode="prompt-mean-token-mean", row_loss_weights=weights)

    prompt_a_mean = (2.0 + 6.0 + 4.0 + 8.0) / 4.0  # 5.0
    prompt_b_mean = (10.0 + 20.0) / 2.0  # 15.0
    expected = 0.5 * (prompt_a_mean + prompt_b_mean)  # 10.0
    assert loss.item() == pytest.approx(expected)


def test_prompt_mean_session_mean_token_mean_partition_invariance_and_masked_sessions():
    # Prompt A has 3 sessions (N_A = 3):
    # - session 0 splits into 2 unequal trajectories (len 1 and len 3 -> T_{A,0} = 4)
    # - session 1 has 1 trajectory (len 2 -> T_{A,1} = 2)
    # - session 2 is an unfinished masked episode (len 0 -> T_{A,2} = 0), still counted in N_A = 3
    # Prompt B has 1 session (N_B = 1) with 1 trajectory (len 2 -> T_{B,0} = 2)
    # Synthetic padding prompt pad0 has all-zero mask -> excluded from U = 2.
    keys_split = [
        "uid_a_0_0",
        "uid_a_0_1",
        "uid_a_1_0",
        "uid_a_2_0",
        "uid_b_0_0",
        "pad0_0_0",
    ]
    loss_mat_split = torch.tensor(
        [
            [4.0, 0.0, 0.0, 0.0],
            [8.0, 12.0, 16.0, 0.0],
            [30.0, 50.0, 0.0, 0.0],
            [999.0, 999.0, 0.0, 0.0],
            [6.0, 18.0, 0.0, 0.0],
            [777.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    loss_mask_split = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    weights_split = compute_prompt_loss_weights(loss_mask_split, keys_split, "prompt-mean-session-mean-token-mean")
    loss_split = agg_loss(
        loss_mat_split,
        loss_mask_split,
        loss_agg_mode="prompt-mean-session-mean-token-mean",
        row_loss_weights=weights_split,
    )

    sess_a0 = (4.0 + 8.0 + 12.0 + 16.0) / 4.0  # 10.0
    sess_a1 = (30.0 + 50.0) / 2.0  # 40.0
    sess_a2 = 0.0  # masked unfinished session contributes 0, denominator remains N_A = 3
    prompt_a = (sess_a0 + sess_a1 + sess_a2) / 3.0
    prompt_b = (6.0 + 18.0) / 2.0  # 12.0
    expected = 0.5 * (prompt_a + prompt_b)
    assert loss_split.item() == pytest.approx(expected)

    # Merging uid_a's session 0 into a single unsplit trajectory of length 4 must yield the exact same loss.
    keys_merged = ["uid_a_0_0", "uid_a_1_0", "uid_a_2_0", "uid_b_0_0", "pad0_0_0"]
    loss_mat_merged = torch.tensor(
        [
            [4.0, 8.0, 12.0, 16.0],
            [30.0, 50.0, 0.0, 0.0],
            [999.0, 999.0, 0.0, 0.0],
            [6.0, 18.0, 0.0, 0.0],
            [777.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    loss_mask_merged = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    weights_merged = compute_prompt_loss_weights(loss_mask_merged, keys_merged, "prompt-mean-session-mean-token-mean")
    loss_merged = agg_loss(
        loss_mat_merged,
        loss_mask_merged,
        loss_agg_mode="prompt-mean-session-mean-token-mean",
        row_loss_weights=weights_merged,
    )
    torch.testing.assert_close(loss_split, loss_merged)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_prompt_modes_match_token_and_seq_mean_on_uniform_batch(mode):
    loss_mat = torch.arange(1, 25, dtype=torch.float32).reshape(4, 6)
    loss_mask = torch.ones_like(loss_mat)
    keys = ["u0_0_0", "u0_1_0", "u1_0_0", "u1_1_0"]

    weights = compute_prompt_loss_weights(loss_mask, keys, mode)
    loss_prompt = agg_loss(loss_mat, loss_mask, loss_agg_mode=mode, row_loss_weights=weights)
    loss_token = agg_loss(loss_mat, loss_mask, loss_agg_mode="token-mean")
    loss_seq = agg_loss(loss_mat, loss_mask, loss_agg_mode="seq-mean-token-mean")

    torch.testing.assert_close(loss_prompt, loss_token)
    torch.testing.assert_close(loss_prompt, loss_seq)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_prompt_modes_all_zero_mask_returns_zero_with_grad(mode):
    loss_mat = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    loss_mask = torch.zeros_like(loss_mat)
    keys = ["u0_0_0", "u1_0_0"]

    weights = compute_prompt_loss_weights(loss_mask, keys, mode)
    loss = agg_loss(loss_mat, loss_mask, loss_agg_mode=mode, row_loss_weights=weights)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.equal(loss_mat.grad, torch.zeros_like(loss_mat))


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
@pytest.mark.parametrize("num_micro_batches", [2, 4])
@pytest.mark.parametrize("dp_size", [1, 2, 4])
def test_prompt_modes_gradient_invariant_to_microbatch_and_dp_splits(mode, num_micro_batches, dp_size):
    g = torch.Generator().manual_seed(42)
    base_loss_mat = torch.randn(8, 6, dtype=torch.float64, generator=g)
    loss_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float64,
    )
    keys = [
        "u0_0_0",
        "u0_0_1",
        "u0_1_0",
        "u0_2_0",
        "u1_0_0",
        "u1_1_0",
        "u1_1_1",
        "pad_0_0",
    ]
    weights = compute_prompt_loss_weights(loss_mask, keys, mode)

    whole_mat = base_loss_mat.clone().requires_grad_(True)
    whole_loss = agg_loss(whole_mat, loss_mask, loss_agg_mode=mode, row_loss_weights=weights)
    whole_loss.backward()

    if (8 // dp_size) % num_micro_batches != 0:
        return

    split_mat = base_loss_mat.clone().requires_grad_(True)
    rank_size = 8 // dp_size
    mb_size = rank_size // num_micro_batches
    rank_losses = []
    for r in range(dp_size):
        r_start = r * rank_size
        mb_sum = sum(
            agg_loss(
                split_mat[i : i + mb_size],
                loss_mask[i : i + mb_size],
                loss_agg_mode=mode,
                dp_size=dp_size,
                row_loss_weights=weights[i : i + mb_size],
            )
            for i in range(r_start, r_start + rank_size, mb_size)
        )
        rank_losses.append(mb_sum)

    fsdp_loss = torch.stack(rank_losses).mean()
    fsdp_loss.backward()

    torch.testing.assert_close(fsdp_loss, whole_loss)
    torch.testing.assert_close(split_mat.grad, whole_mat.grad)


@pytest.mark.parametrize("mode", PROMPT_LOSS_AGG_MODES)
def test_ppo_loss_prompt_modes_multi_minibatch_and_metric_reduction(mode):
    # End-to-end check through ppo_loss (policy + entropy + KL) across 2 mini-batches and 2 DP ranks.
    prompt_len, resp_len = 2, 3
    seq_len = prompt_len + resp_len
    keys = ["u0_0_0", "u0_1_0", "u1_0_0", "u1_0_1"]
    response_mask = torch.tensor(
        [[1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 0, 0]],
        dtype=torch.long,
    )
    old_log_probs = torch.tensor(
        [[-1.0, -1.2, -0.8], [-0.5, 0.0, 0.0], [-0.9, -1.1, 0.0], [-0.7, 0.0, 0.0]],
        dtype=torch.float32,
    )
    cur_log_probs = old_log_probs + 0.05
    ref_log_probs = old_log_probs - 0.03
    entropy_vals = torch.full_like(old_log_probs, 0.4)
    advantages = torch.tensor(
        [[1.0, 1.0, 1.0], [-1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.0]],
        dtype=torch.float32,
    )
    base_weights = compute_prompt_loss_weights(response_mask, keys, mode)

    def _run_slice(indices, dp_size, weight_scale):
        sub_n = len(indices)
        td = TensorDict(
            {
                "prompts": torch.zeros(sub_n, prompt_len, dtype=torch.long),
                "responses": torch.zeros(sub_n, resp_len, dtype=torch.long),
                "input_ids": torch.zeros(sub_n, seq_len, dtype=torch.long),
                "attention_mask": torch.ones(sub_n, seq_len, dtype=torch.long),
                "position_ids": torch.arange(seq_len).unsqueeze(0).expand(sub_n, -1).clone(),
                "response_mask": response_mask[indices],
                "old_log_probs": old_log_probs[indices],
                "ref_log_prob": ref_log_probs[indices],
                "advantages": advantages[indices],
                "row_loss_weights": base_weights[indices] * weight_scale,
            },
            batch_size=[sub_n],
        )
        tu.assign_non_tensor(
            td,
            dp_size=dp_size,
            batch_num_tokens=int(response_mask[indices].sum().item()) * dp_size,
            global_batch_size=sub_n * dp_size,
        )
        td = left_right_2_no_padding(td)
        lp_rows, ent_rows = [], []
        for idx in indices:
            lp_row = torch.zeros(seq_len)
            lp_row[prompt_len - 1 : prompt_len - 1 + resp_len] = cur_log_probs[idx]
            lp_rows.append(lp_row)
            ent_row = torch.zeros(seq_len)
            ent_row[prompt_len - 1 : prompt_len - 1 + resp_len] = entropy_vals[idx]
            ent_rows.append(ent_row)
        model_output = {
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
        )
        return ppo_loss(cfg, model_output, td)

    whole_loss, whole_metrics = _run_slice([0, 1, 2, 3], dp_size=1, weight_scale=1.0)

    # Simulate K=2 mini-batches across dp_size=2 (1 row per rank per mini-batch), with weight_scale=K=2
    num_mini_batches = 2
    dp_size = 2
    minibatch_metrics: dict = {}
    minibatch_losses = []
    for mb_indices in ([0, 1], [2, 3]):
        rank_outs = [_run_slice([idx], dp_size=dp_size, weight_scale=num_mini_batches) for idx in mb_indices]
        minibatch_losses.append(torch.stack([o[0] for o in rank_outs]).mean())
        for metric_key in ("actor/pg_loss", "actor/entropy_loss", "kl_loss"):
            dp_agg = Metric.aggregate_dp([o[1][metric_key] for o in rank_outs])
            append_to_dict(minibatch_metrics, {metric_key: dp_agg})

    reduced = reduce_metrics(minibatch_metrics)
    torch.testing.assert_close(torch.stack(minibatch_losses).mean(), whole_loss)
    assert reduced["actor/pg_loss"] == pytest.approx(whole_metrics["actor/pg_loss"].aggregate(), rel=1e-5)
    assert reduced["actor/entropy_loss"] == pytest.approx(whole_metrics["actor/entropy_loss"].aggregate(), rel=1e-5)
    assert reduced["kl_loss"] == pytest.approx(whole_metrics["kl_loss"].aggregate(), rel=1e-5)


def test_prompt_loss_weights_validation_errors():
    mask = torch.ones(2, 3)
    with pytest.raises(ValueError, match="Unsupported prompt loss_agg_mode"):
        compute_prompt_loss_weights(mask, ["u0_0_0", "u1_0_0"], "token-mean")
    with pytest.raises(ValueError, match="key format"):
        compute_prompt_loss_weights(mask, ["badkey", "u1_0_0"], "prompt-mean-token-mean")
    with pytest.raises(ValueError, match="requires row_loss_weights"):
        agg_loss(mask, mask, loss_agg_mode="prompt-mean-token-mean")
