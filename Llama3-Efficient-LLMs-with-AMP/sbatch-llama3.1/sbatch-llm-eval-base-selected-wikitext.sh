#!/usr/bin/env bash

#SBATCH --job-name=llama31-instruct-wt
#SBATCH --output=result_llm-eval-llama31-8b-instruct-wikitext_%j.out
#SBATCH --error=error_llm-eval-llama31-8b-instruct-wikitext_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# WikiText — Llama 3.1 8B Instruct. Pair: sbatch-llm-eval-base-selected-wikitext2.sh

container_image="/ceph/container/pytorch/pytorch_25.08.sif"

base_instruct="/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b-instruct"

lm_cmd="lm-eval run --model hf \
     --model_args pretrained=${base_instruct},load_in_4bit=True \
     --tasks wikitext \
     --batch_size 1 \
     --output_path output/eval-llama3.1-8b-instruct-wikitext \
     --trust_remote_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
     CUDA_VISIBLE_DEVICES=0 ${lm_cmd}"
