#!/usr/bin/env bash

#SBATCH --job-name=llm-eval-all-code
#SBATCH --output=results/result-llm-eval-all-code_%j.out
#SBATCH --error=results/error-llm-eval-all-code_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# The container image we want to launch:
container_image="/ceph/container/pytorch/pytorch_25.08.sif"

# The file we want to process on the compute node:
file="main.py"

baseModel="lm_eval --model hf \
     --model_args pretrained=../llama-2-7b-hf,dtype=bfloat16 \
     --tasks humaneval \
     --batch_size 4 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval-base-code \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     CUDA_VISIBLE_DEVICES=5 HF_ALLOW_CODE_EVAL=1 $baseModel"