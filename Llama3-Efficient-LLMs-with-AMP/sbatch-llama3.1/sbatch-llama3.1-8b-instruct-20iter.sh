#!/usr/bin/env bash

#SBATCH --job-name=llama3.1_8b_instruct_prune_20iter
#SBATCH --output=result_llama3.1_8b_instruct_20iter_%j.out
#SBATCH --error=error_llama3.1_8b_instruct_20iter_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# The container image we want to launch:
container_image="/ceph/container/pytorch/pytorch_25.08.sif"

# The file we want to process on the compute node:
file="main.py"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && CUDA_VISIBLE_DEVICES=3 python $file --model_path '/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b-instruct' --arch llama --criterion standard --iteration 20 --save_dir output --gpu 0"
