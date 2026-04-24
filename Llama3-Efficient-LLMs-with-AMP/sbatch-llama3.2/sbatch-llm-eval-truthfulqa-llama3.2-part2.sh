#!/usr/bin/env bash

#SBATCH --job-name=llm-eval-tqa-all-p2
#SBATCH --output=result-llm-eval-truthfulqa-all-p2_%j.out
#SBATCH --error=error-llm-eval-truthfulqa-all-p2_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# Part 2 of 2 - TruthfulQA (mc1, mc2, gen), 6 models:
#   truthfulqa_gen is generate_until; pass --gen_kwargs like other generative tasks (e.g. humaneval).
#   Llama 3.1 8B (instruct track): AMP tuned_10 + AMP tuned_20
#   HF base models: llama-3.1-8b, llama-3.1-8b-instruct, llama-3.2-3b, llama-3.2-3b-instruct

# Assumes submitted from ~/EVAL (one level up is home).
H="$(cd .. && pwd)"
OUT="$(pwd)/output"
container_image="/ceph/container/pytorch/pytorch_25.08.sif"
TASKS="truthfulqa_mc1,truthfulqa_mc2,truthfulqa_gen"
GEN_KWARGS="--gen_kwargs max_new_tokens=512,do_sample=False"

eval1="lm_eval --model hf --model_args pretrained=${H}/Llama3-Efficient-LLMs-with-AMP/output-instruct/tuned_iter_10,dtype=bfloat16 --tasks ${TASKS} --batch_size 1 ${GEN_KWARGS} --output_path ${OUT}/eval-tqa-llama3.1-instruct-tuned-iter10 --log_samples --trust_remote_code --confirm_run_unsafe_code"

eval2="lm_eval --model hf --model_args pretrained=${H}/Llama3-Efficient-LLMs-with-AMP/output-instruct/tuned_iter_20,dtype=bfloat16 --tasks ${TASKS} --batch_size 1 ${GEN_KWARGS} --output_path ${OUT}/eval-tqa-llama3.1-instruct-tuned-iter20 --log_samples --trust_remote_code --confirm_run_unsafe_code"

eval3="lm_eval --model hf --model_args pretrained=${H}/llama-3.1-8b,dtype=bfloat16 --tasks ${TASKS} --batch_size 1 ${GEN_KWARGS} --output_path ${OUT}/eval-tqa-llama3.1-8b-base --log_samples --trust_remote_code --confirm_run_unsafe_code"

eval4="lm_eval --model hf --model_args pretrained=${H}/llama-3.1-8b-instruct,dtype=bfloat16 --tasks ${TASKS} --batch_size 1 ${GEN_KWARGS} --output_path ${OUT}/eval-tqa-llama3.1-8b-instruct-base --log_samples --trust_remote_code --confirm_run_unsafe_code"

eval5="lm_eval --model hf --model_args pretrained=${H}/llama-3.2-3b,dtype=bfloat16 --tasks ${TASKS} --batch_size 1 ${GEN_KWARGS} --output_path ${OUT}/eval-tqa-llama3.2-3b-base --log_samples --trust_remote_code --confirm_run_unsafe_code"

eval6="lm_eval --model hf --model_args pretrained=${H}/llama-3.2-3b-instruct,dtype=bfloat16 --tasks ${TASKS} --batch_size 1 ${GEN_KWARGS} --output_path ${OUT}/eval-tqa-llama3.2-3b-instruct-base --log_samples --trust_remote_code --confirm_run_unsafe_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     "${container_image}" \
     /bin/bash -c "set -euo pipefail && source /scratch/bachelor_env/bin/activate && \
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
     mkdir -p ${OUT} && \
     CUDA_VISIBLE_DEVICES=4 HF_ALLOW_CODE_EVAL=1 ${eval1} && \
     CUDA_VISIBLE_DEVICES=4 HF_ALLOW_CODE_EVAL=1 ${eval2} && \
     CUDA_VISIBLE_DEVICES=4 HF_ALLOW_CODE_EVAL=1 ${eval3} && \
     CUDA_VISIBLE_DEVICES=4 HF_ALLOW_CODE_EVAL=1 ${eval4} && \
     CUDA_VISIBLE_DEVICES=4 HF_ALLOW_CODE_EVAL=1 ${eval5} && \
     CUDA_VISIBLE_DEVICES=4 HF_ALLOW_CODE_EVAL=1 ${eval6}"
