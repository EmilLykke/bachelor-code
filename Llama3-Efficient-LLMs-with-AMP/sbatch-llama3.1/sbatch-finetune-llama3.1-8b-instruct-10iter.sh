#!/usr/bin/env bash

#SBATCH --job-name=llama3.1_8b_instruct_finetune_10iter
#SBATCH --output=result_llama3.1_8b_instruct_finetune_10iter_%j.out
#SBATCH --error=error_llama3.1_8b_instruct_finetune_10iter_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# The container image we want to launch:
container_image="/ceph/container/pytorch/pytorch_25.08.sif"

# The file we want to process on the compute node:
file="fine_tune.py"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && CUDA_VISIBLE_DEVICES=3 python $file --pruned_model_dir output-instruct/prune_iter_10 --tuned_model_dir output-instruct/tuned_iter_10 --arch llama"
