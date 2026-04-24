import argparse
import gc
import os
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from amp_criterion import (measure_amp_heads_importance,
                           measure_amp_mlps_importance)


ARCHITECTURE_SETTINGS = {
    "llama": {
        "head_dim": 128,
        "attn_proj": "o_proj",
        "mlp": {
            "proj": "gate_proj",
            "up_proj": "up_proj",
            "down_proj": "down_proj"
        }
    }
}


def select_indices(importance_array, num_to_select, criterion):
    """
    Selects indices based on the chosen criterion.

    - "standard": selects indices with the smallest values.
    - "reversed": selects indices with the largest values.
    - "random": selects indices randomly.
    """
    if criterion == "standard":
        indices = np.argsort(importance_array)
        return indices[:num_to_select]
    elif criterion == "reversed":
        indices = np.argsort(importance_array)[::-1]
        return indices[:num_to_select]
    elif criterion == "random":
        indices = np.arange(len(importance_array))
        return np.random.choice(indices, size=num_to_select, replace=False)
    else:
        raise ValueError("Invalid pruning criterion specified.")


def aggregate_kv_group_importances(head_importances, num_kv_heads, num_queries_per_kv):
    """
    Aggregates per-Q-head importance scores into per-KV-group importance scores.

    WHY THIS EXISTS — THE GQA CONSISTENCY PROBLEM:
    ================================================
    In Grouped Query Attention (GQA), Q heads are partitioned into groups, and each
    group shares a single K and V head. For Llama 3.1 8B: 32 Q heads / 8 KV heads =
    4 Q heads per KV group.

    The original approach measured importance per Q-head and then derived which KV heads
    to drop AFTER the fact: a KV head was only dropped if ALL of its Q heads were pruned.
    This caused a critical bug — the number of KV heads remaining varied per layer,
    because each layer prunes a different SET of Q heads based on its importance scores.
    Layer 0 might prune Q heads {0,1,2,3} (wiping out KV group 0 → 7 KV heads remain),
    while layer 2 might prune Q heads {0,1,2,3,4,5,6,7} (wiping out KV groups 0 and 1
    → 6 KV heads remain). This inconsistency makes the model impossible to reload, since
    HuggingFace config stores num_key_value_heads as a single global value for all layers.

    THE FIX — OPTION B (KV-GROUP LEVEL PRUNING):
    =============================================
    Instead of pruning Q heads individually and deriving KV heads as a side effect, we
    flip the order:
      1. Aggregate Q head importance scores up to the KV group level (this function).
      2. Decide globally how many KV groups to drop — the SAME number for every layer.
      3. For each layer, drop the N least-important KV groups.
      4. All Q heads belonging to a dropped KV group are also removed.

    This guarantees all layers end up with identical num_kv_heads, making config.json
    consistent with every layer's actual weight shapes.

    WHY MEAN AND NOT SUM:
    =====================
    We use the mean of the Q head importances within a group rather than the sum.
    A group with 4 low-importance heads and a group with 4 high-importance heads should
    be compared fairly regardless of group size (relevant if we ever support models with
    unequal group sizes). Mean preserves the "average importance per head" semantics.

    Args:
        head_importances: numpy array of shape [num_heads] — per-Q-head importance scores.
        num_kv_heads:     number of KV heads (= number of groups).
        num_queries_per_kv: number of Q heads per KV group.

    Returns:
        numpy array of shape [num_kv_heads] — one score per KV group.
    """
    group_importances = np.zeros(num_kv_heads)
    for kv_idx in range(num_kv_heads):
        q_start = kv_idx * num_queries_per_kv
        q_end = (kv_idx + 1) * num_queries_per_kv
        group_importances[kv_idx] = np.mean(head_importances[q_start:q_end])
    return group_importances


# Updated to support newer transformers versions (4.44+) where LlamaAttention
# no longer exposes num_heads as a direct instance attribute; falls back to config.
def get_num_heads(layer, arch):
    """
    Returns the number of attention heads in the given layer.
    For llama, the layer stores its num_heads.
    """
    if arch == "llama":
        if hasattr(layer.self_attn, 'num_heads'):
            return layer.self_attn.num_heads
        if hasattr(layer.self_attn, 'config'):
            return layer.self_attn.config.num_attention_heads
        # Derive from q_proj weight shape and head_dim
        return layer.self_attn.q_proj.weight.shape[0] // layer.self_attn.head_dim
    else:
        raise ValueError("Unsupported architecture: " + arch)


def get_intermediate_size(layer, arch):
    """
    Returns the intermediate (MLP) size for the given layer.
    For llama, uses mlp.gate_proj.out_features.
    """
    if arch == "llama":
        return layer.mlp.gate_proj.out_features
    else:
        raise ValueError("Unsupported architecture: " + arch)


def print_model_parameters(model, message):
    """
    Prints and returns the total number of parameters in the model.
    """
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{message}: {total_params} parameters")
    return total_params


def compute_final_pruning_ratio(model, iteration):
    """
    Computes the pruning ratio based on the model and iteration.
    """
    total_params = sum(p.numel() for p in model.parameters())
    params_by_layer = sum(p.numel() for p in model.model.layers[0].parameters())
    params_to_prune = iteration * params_by_layer
    computed_ratio = params_to_prune / total_params
    print(f"Computed pruning ratio: {computed_ratio:.4f}")
    return computed_ratio


# Pruning Functions for Attention & MLP
def prune_attention_heads(attn_layer, heads_to_prune, arch):
    """
    Prunes specified attention heads from the attention layer.
    The implementation differs by architecture.

    For llama:
      - Uses the layer's num_heads and head_dim.
      - Prunes weights in q_proj, k_proj, v_proj and columns in o_proj.
      - Bias updates (for q_proj, k_proj, v_proj) are omitted per your original code.
    """
    if arch == "llama":
        # Given that this is our llama arch then we can assume
        # that this is the way to access the different configs
        num_heads = attn_layer.config.num_attention_heads
        head_dim = attn_layer.head_dim

        # Becuase GQA models do not have equally as many Qs as KVs then we need to
        # keep track of the index for them seperatly
        num_kv_heads = attn_layer.config.num_key_value_heads
        num_queries_per_kv = num_heads // num_kv_heads

        heads_to_keep = sorted(set(range(num_heads)) - set(heads_to_prune))

        # Indices for q_proj (rows) and o_proj (columns) — one slot per Q head.
        q_idxs = sorted(i for h in heads_to_keep for i in range(h * head_dim, (h + 1) * head_dim))

        # Indices for k_proj / v_proj — one slot per KV head.
        # Keep a KV head whenever at least one of its Q heads is kept.
        kv_heads_to_keep = sorted({h // num_queries_per_kv for h in heads_to_keep})
        kv_idxs = sorted(i for kv in kv_heads_to_keep for i in range(kv * head_dim, (kv + 1) * head_dim))


        # OLD way using the same amount of Q and KVs
        # idxs_to_keep = []
        # for head in heads_to_keep:
        #     idxs = list(range(head * head_dim, (head + 1) * head_dim))
        #     idxs_to_keep.extend(idxs)

        # idxs_to_keep = sorted(idxs_to_keep)

        # Updated to make use of the seperate Q and KV indexes
        attn_layer.q_proj.weight = torch.nn.Parameter(attn_layer.q_proj.weight.data[q_idxs, :])
        attn_layer.k_proj.weight = torch.nn.Parameter(attn_layer.k_proj.weight.data[kv_idxs, :])
        attn_layer.v_proj.weight = torch.nn.Parameter(attn_layer.v_proj.weight.data[kv_idxs, :])
        attn_layer.o_proj.weight = torch.nn.Parameter(attn_layer.o_proj.weight.data[:, q_idxs])

        new_num_heads = len(heads_to_keep)
        new_num_kv_heads = len(kv_heads_to_keep)

        # Updated to set the config num heads
        # This will be handled in the prune_groups instead else when 
        # layer 0 gets pruned and you update config.num_attention_heads,
        # layer 1 then reads that already-modified value on line 112 (num_heads = attn_layer.config.num_attention_heads), giving it the wrong starting num_heads for its own pruning calculation. This is a real bug.

        # attn_layer.config.num_attention_heads = new_num_heads

        #Updated to set the config kv heads attn_layer.config.num_key_value_heads
        # attn_layer.config.num_key_value_heads = new_num_kv_heads

        attn_layer.hidden_size = new_num_heads * head_dim

        attn_layer.num_key_value_groups = new_num_heads // new_num_kv_heads

        # Now we need to scale the out features and in featrues
        attn_layer.q_proj.out_features = attn_layer.hidden_size
        attn_layer.k_proj.out_features = new_num_kv_heads * head_dim
        attn_layer.v_proj.out_features = new_num_kv_heads * head_dim
        attn_layer.o_proj.in_features = attn_layer.hidden_size
    else:
        raise ValueError("Unsupported architecture in prune_attention_heads")


def prune_mlp_units(mlp_layer, units_to_prune, arch):
    """
    Prunes specified units in the MLP layer.

    For llama:
      - Uses mlp.gate_proj, mlp.up_proj, and mlp.down_proj.
    """
    if arch == "llama":
        intermediate_size = mlp_layer.gate_proj.out_features
        keep_idxs = sorted(set(range(intermediate_size)) - set(units_to_prune))
        mlp_layer.gate_proj.out_features = len(keep_idxs)
        mlp_layer.gate_proj.weight = torch.nn.Parameter(mlp_layer.gate_proj.weight.data[keep_idxs, :])
        mlp_layer.up_proj.out_features = len(keep_idxs)
        mlp_layer.up_proj.weight = torch.nn.Parameter(mlp_layer.up_proj.weight.data[keep_idxs, :])
        mlp_layer.down_proj.in_features = len(keep_idxs)
        mlp_layer.down_proj.weight = torch.nn.Parameter(mlp_layer.down_proj.weight.data[:, keep_idxs])
    else:
        raise ValueError("Unsupported architecture in prune_mlp_units")


# Main Pruning Routine Functions

def prune_model(model, tokenizer, final_pruning_ratio, arch, criterion="standard",  max_prompts=50):
    """
    Prunes the model's attention heads and MLP units using KV-group level pruning (Option B).

    PRUNING STRATEGY — WHY KV-GROUP LEVEL:
    =======================================
    For GQA models (like Llama 3.1), attention heads are not all independent: K and V
    matrices are shared across groups of Q heads. Pruning Q heads one-by-one and then
    deriving which KV heads to drop as a side effect leads to a different number of KV
    heads surviving in different layers (because each layer prunes a different SET of Q
    heads based on importance). The HuggingFace config only holds one global
    num_key_value_heads, so any per-layer variation makes the saved model unloadable.

    The solution is to make the pruning decision at the KV GROUP level:
      1. Aggregate per-Q-head importances into per-KV-group importances (mean of group).
      2. Globally decide how many KV groups to drop (same count for every layer).
      3. Per layer, drop the N least-important KV groups — where N is globally fixed.
      4. Drop all Q heads that belong to the pruned KV groups.
    This guarantees consistent num_kv_heads across all layers after pruning.

    For non-GQA models (num_kv_heads == num_heads, e.g. Llama 2), num_queries_per_kv=1
    so each Q head IS its own KV group and the behaviour is identical to the old approach.

    Steps:
      1. Calculate total parameters in attention and MLP layers.
      2. Compute the per-layer pruning ratio.
      3. Derive global KV group pruning count (same for every layer).
      4. Use AMP to measure per-Q-head and per-neuron importance scores.
      5. For each layer: aggregate importances to group level, select least-important
         groups, derive Q heads to remove, prune attention and MLP.
    """
    # Calculate total parameters in attention and MLP layers.
    total_attention_params = 0
    total_mlp_params = 0
    for layer in model.model.layers:
        total_attention_params += sum(p.numel() for p in layer.self_attn.parameters())
        total_mlp_params += sum(p.numel() for p in layer.mlp.parameters())
    total_params = total_attention_params + total_mlp_params
    actual_total_params = sum(p.numel() for p in model.parameters())

    # Compute the ratio for pruning attention + MLP relative to their combined size.
    pruning_ratio = (actual_total_params * final_pruning_ratio) / total_params

    # --- Global KV-group pruning setup (arch-specific) ---
    # We compute num_kv_groups_to_prune ONCE and reuse it for every layer.
    # This is the key to ensuring that the same number of KV groups is dropped in all layers,
    # guaranteeing that every layer ends up with the same num_kv_heads after pruning.
    if arch == "llama":
        num_heads = model.config.num_attention_heads        # e.g. 32 for Llama 3.1 8B
        num_kv_heads = model.config.num_key_value_heads     # e.g.  8 for Llama 3.1 8B
        num_queries_per_kv = num_heads // num_kv_heads      # e.g.  4 for Llama 3.1 8B
        # How many KV groups to drop? Proportional to the overall pruning ratio, but
        # operating at the KV-head granularity rather than the Q-head granularity.
        # For Llama 2 (num_queries_per_kv==1) this equals num_heads * pruning_ratio,
        # identical to the original per-Q-head calculation.
        num_kv_groups_to_prune = round(pruning_ratio * num_kv_heads)
        if num_kv_groups_to_prune >= num_kv_heads:
            num_kv_groups_to_prune = num_kv_heads - 1
        # Derive the effective Q head count that will be pruned per layer.
        # This is consistent across ALL layers — same N groups * same group size.
        num_prune_heads = num_kv_groups_to_prune * num_queries_per_kv
    else:
        raise ValueError(f"Unsupported architecture for KV-group pruning: {arch}")

    # Get importance scores using AMP functions.
    amp_head_importances = measure_amp_heads_importance(
        model,
        tokenizer,
        arch,
        dataset_name="yahma/alpaca-cleaned",
        split="train",
        max_prompts=max_prompts,
        random_subset=False
    )

    amp_mlps_importance = measure_amp_mlps_importance(
        model,
        tokenizer,
        arch,
        dataset_name="yahma/alpaca-cleaned",
        split="train",
        max_prompts=max_prompts,
        random_subset=False
    )

    # Iterate over each transformer layer.
    for layer_num, layer in enumerate(model.model.layers):

        # --- Attention Heads Pruning (Option B: KV-group level) ---
        head_importance_layer = amp_head_importances[layer_num]

        # Step 1: aggregate the 32 per-Q-head scores into 8 per-KV-group scores.
        # Each group's score = mean importance of the Q heads that share its K/V.
        kv_group_importances = aggregate_kv_group_importances(
            head_importance_layer, num_kv_heads, num_queries_per_kv
        )

        # Step 2: select the num_kv_groups_to_prune least-important KV groups.
        # This is the SAME count for every layer — the core guarantee of Option B.
        kv_groups_to_prune = select_indices(kv_group_importances, num_kv_groups_to_prune, criterion)

        # Step 3: derive exactly which Q heads to remove.
        # Every Q head that belongs to a pruned KV group is removed; no others are.
        # Because we always remove whole groups, kv_heads_to_keep inside
        # prune_attention_heads will always be consistent with num_kv_groups_to_prune.
        heads_to_prune = sorted(
            q_idx
            for kv in kv_groups_to_prune
            for q_idx in range(kv * num_queries_per_kv, (kv + 1) * num_queries_per_kv)
        )

        prune_attention_heads(layer.self_attn, heads_to_prune, arch)

        # --- MLP Units Pruning ---
        # num_prune_heads is now the same for every layer (derived from global KV-group
        # decision above), so the MLP budget calculation is also consistent.
        intermediate_size = get_intermediate_size(layer, arch)
        num_prune_mlp_units = round(
            intermediate_size * ((num_heads / intermediate_size) * (pruning_ratio - (num_prune_heads / num_heads)) + pruning_ratio)
        )
        if num_prune_mlp_units >= intermediate_size:
            num_prune_mlp_units = intermediate_size - 1

        mlp_importance_layer = amp_mlps_importance[layer_num]
        mlp_units_to_prune = select_indices(mlp_importance_layer, num_prune_mlp_units, criterion)
        prune_mlp_units(layer.mlp, mlp_units_to_prune, arch)

    return model


def prune_groups(args, base_dir, arch, criterion):
    """
    Main function to load the model, perform pruning, update configuration, and save the pruned model.
    """
    iteration = args.iteration
    # Load model and tokenizer.
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype="auto", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token  # Set pad token.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    print_model_parameters(model, "Total parameters before pruning")

    # Compute and override the final pruning ratio.
    final_pruning_ratio = compute_final_pruning_ratio(model, iteration)
    print("Iteration pruning ratio:", final_pruning_ratio)

    model = prune_model(model, tokenizer, final_pruning_ratio, arch, criterion)
    print_model_parameters(model, "Total parameters after pruning")

    # Update model configuration based on architecture.
    if arch == "llama":
        # Updated: derive head counts from the actual pruned weight shapes rather than
        # from config, because config was never updated during per-layer pruning.
        # Weight shapes are the ground truth: q_proj rows = new_num_heads * head_dim.
        head_dim = model.model.layers[0].self_attn.head_dim
        new_num_heads = model.model.layers[0].self_attn.q_proj.weight.shape[0] // head_dim
        # Updated: k_proj rows = new_num_kv_heads * head_dim (correct for GQA).
        new_num_kv_heads = model.model.layers[0].self_attn.k_proj.weight.shape[0] // head_dim
        model.config.num_attention_heads = new_num_heads
        model.config.num_key_value_heads = new_num_kv_heads
        new_intermediate_size = get_intermediate_size(model.model.layers[0], arch)
        model.config.intermediate_size = new_intermediate_size

    # Save the pruned model.
    prune_model_dir = os.path.join(base_dir, f'prune_iter_{iteration}')
    os.makedirs(prune_model_dir, exist_ok=True)
    model.save_pretrained(prune_model_dir)
    tokenizer.save_pretrained(prune_model_dir)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pruning for LLaMA Models using AMP')
    parser.add_argument('--model_path', type=str, required=True, help='Model path')
    parser.add_argument('--save_dir', type=str, required=True, help='Save directory')
    parser.add_argument('--arch', type=str, choices=["llama"], required=True, help='Model architecture')
    parser.add_argument('--criterion', type=str, choices=["standard", "reversed", "random"],
                        default="standard", help='Pruning criterion to use')
    parser.add_argument('--device', type=str, default="cuda", help='Device')
    parser.add_argument('--seed', type=int, default=42, help='Seed')
    parser.add_argument('--iteration', type=int, default=1)
    args = parser.parse_args()
    base_dir = args.save_dir
    prune_groups(args, base_dir, args.arch, args.criterion)
