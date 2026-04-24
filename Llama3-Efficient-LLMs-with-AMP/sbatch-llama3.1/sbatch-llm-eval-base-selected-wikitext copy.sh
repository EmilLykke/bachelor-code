#!/usr/bin/env bash

#SBATCH --job-name=llama2-bench-llama31-wt
#SBATCH --output=result_llm-eval-base-selected-wikitext_%j.out
#SBATCH --error=error_llm-eval-base-selected-wikitext_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# (1) Llama 2 7B base only: same five tasks as sbatch-llm-eval-all.sh minus humaneval.
# (2-4) WikiText on Llama 3.1 checkpoints: tuned_iter_20, 8B-Instruct base, 8B base.
# (No HumanEval on the Llama 2 bench / no HF_ALLOW_CODE_EVAL.)

container_image="/ceph/container/pytorch/pytorch_25.08.sif"

# Llama 2 7B — only model used for the non–HumanEval benchmark run (matches Efficient-LLMs-with-AMP paths).
llama2_base="/ceph/home/student.aau.dk/rj77nt/llama-2-7b-hf"

base_model="/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b"
base_instruct="/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b-instruct"

TASKS_BENCH="piqa,hellaswag,winogrande,arc_easy,arc_challenge"
TASKS_WT="wikitext"

# 1) Llama 2 7B — benchmarks only (no humaneval).
llama2Bench="lm_eval --model hf \
     --model_args pretrained=${llama2_base},dtype=bfloat16 \
     --tasks ${TASKS_BENCH} \
     --batch_size 1 \
     --output_path output/eval-llama2-7b-no-humaneval \
     --trust_remote_code"

# 2) Llama3.1 20-iter tuned checkpoint — WikiText only.
tuned20Wikitext="lm_eval --model hf \
     --model_args pretrained=output/tuned_iter_20,dtype=bfloat16 \
     --tasks ${TASKS_WT} \
     --batch_size 1 \
     --output_path output/eval-llama3.1-20iter-wikitext \
     --trust_remote_code"

# 3) Llama3.1-8B-Instruct (base instruct) — WikiText only.
baseInstructWikitext="lm_eval --model hf \
     --model_args pretrained=${base_instruct},dtype=bfloat16 \
     --tasks ${TASKS_WT} \
     --batch_size 1 \
     --output_path output/eval-llama3.1-8b-instruct-wikitext \
     --trust_remote_code"

# 4) Llama3.1-8B base — WikiText only.
baseWikitext="lm_eval --model hf \
     --model_args pretrained=${base_model},dtype=bfloat16 \
     --tasks ${TASKS_WT} \
     --batch_size 1 \
     --output_path output/eval-llama3.1-8b-base-wikitext \
     --trust_remote_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
     CUDA_VISIBLE_DEVICES=7 $llama2Bench && \
     CUDA_VISIBLE_DEVICES=7 $tuned20Wikitext && \
     CUDA_VISIBLE_DEVICES=7 $baseInstructWikitext && \
     CUDA_VISIBLE_DEVICES=7 $baseWikitext"
