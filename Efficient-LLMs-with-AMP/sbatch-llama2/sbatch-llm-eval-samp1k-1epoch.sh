#!/usr/bin/env bash

#SBATCH --job-name=llm-eval
#SBATCH --output=result-llm-eval-sample1k-1epoch_%j.out
#SBATCH --error=error-llm-eval-sample1k-1epoch_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# The container image we want to launch:
container_image="/ceph/container/pytorch/pytorch_25.08.sif"

# The file we want to process on the compute node:
file="main.py"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     CUDA_VISIBLE_DEVICES=6 lm_eval --model hf \
     --model_args pretrained=output/tuned_iter_10-test \
     --tasks piqa,hellaswag,winogrande,arc_easy,arc_challenge,wikitext \
     --output_path output/eval_iter_10-test \
     --trust_remote_code"