#!/usr/bin/env bash

#SBATCH --job-name=first_amp_job
#SBATCH --output=result_%j.out
#SBATCH --error=error_%j.err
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
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && python $file --model_path '/ceph/home/student.aau.dk/rj77nt/llama-2-7b-hf' --arch llama --criterion standard --iteration 10 --save_dir output --gpu 4"
