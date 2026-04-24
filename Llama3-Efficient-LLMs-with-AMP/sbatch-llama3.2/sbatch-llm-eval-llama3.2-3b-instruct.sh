#!/usr/bin/env bash

#SBATCH --job-name=llm-eval-llama3.2-3b-instruct
#SBATCH --output=result-llm-eval-llama3.2-3b-instruct_%j.out
#SBATCH --error=error-llm-eval-llama3.2-3b-instruct_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# lm_eval from repo root: ../llama3.2-3b-instruct (relative to Efficient-LLMs-with-AMP).

container_image="/ceph/container/pytorch/pytorch_25.08.sif"

TASKS="piqa,hellaswag,winogrande,arc_easy,arc_challenge,wikitext,humaneval"

lm_cmd="lm_eval --model hf \
     --model_args pretrained=../llama-3.2-3b-instruct,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval-llama3.2-3b-instruct \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
     CUDA_VISIBLE_DEVICES=4 HF_ALLOW_CODE_EVAL=1 ${lm_cmd}"
