#!/usr/bin/env bash

#SBATCH --job-name=llama3.1-eval-wikitext
#SBATCH --output=result_llm-eval-wikitext_%j.out
#SBATCH --error=error_llm-eval-wikitext_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# WikiText only (rolling perplexity — memory-heavy). Run after or in parallel with
# sbatch-llm-eval-all.sh + sbatch-llm-eval-all-part2.sh. Outputs go to *-wikitext dirs.

container_image="/ceph/container/pytorch/pytorch_25.08.sif"

base_model="/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b"

TASKS="wikitext"

tunedIter10="lm_eval --model hf \
     --model_args pretrained=output/tuned_iter_10,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --output_path output/eval_tuned_iter_10-wikitext \
     --trust_remote_code"

tunedIter20="lm_eval --model hf \
     --model_args pretrained=output/tuned_iter_20,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --output_path output/eval_tuned_iter_20-wikitext \
     --trust_remote_code"

instructIter10="lm_eval --model hf \
     --model_args pretrained=output-instruct/tuned_iter_10,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --output_path output/eval_instruct_tuned_iter_10-wikitext \
     --trust_remote_code"

instructIter20="lm_eval --model hf \
     --model_args pretrained=output-instruct/tuned_iter_20,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --output_path output/eval_instruct_tuned_iter_20-wikitext \
     --trust_remote_code"

baseModelInstruct="lm_eval --model hf \
     --model_args pretrained=/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b-instruct,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --output_path output/eval-base-instruct-wikitext \
     --trust_remote_code"

baseModel="lm_eval --model hf \
     --model_args pretrained=${base_model},dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --output_path output/eval-base-wikitext \
     --trust_remote_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
     CUDA_VISIBLE_DEVICES=3 $tunedIter10 && \
     CUDA_VISIBLE_DEVICES=3 $tunedIter20 && \
     CUDA_VISIBLE_DEVICES=3 $instructIter10 && \
     CUDA_VISIBLE_DEVICES=3 $instructIter20 && \
     CUDA_VISIBLE_DEVICES=3 $baseModelInstruct && \
     CUDA_VISIBLE_DEVICES=3 $baseModel"
