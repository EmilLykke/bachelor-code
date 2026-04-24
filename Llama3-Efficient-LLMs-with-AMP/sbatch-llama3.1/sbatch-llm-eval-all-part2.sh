#!/usr/bin/env bash

#SBATCH --job-name=llama3.1-eval-p2
#SBATCH --output=result_llm-eval-all-part2_%j.out
#SBATCH --error=error_llm-eval-all-part2_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# Part 2 of 2: same task list as part 1 (no WikiText — see sbatch-llm-eval-wikitext.sh).
# Models: instruct_iter_20, base 8B, base 8B instruct.

container_image="/ceph/container/pytorch/pytorch_25.08.sif"

base_model="/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b"

TASKS="piqa,hellaswag,winogrande,arc_easy,arc_challenge,humaneval"

instructIter20="lm_eval --model hf \
     --model_args pretrained=output-instruct/tuned_iter_20,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval_instruct_tuned_iter_20 \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

baseModel="lm_eval --model hf \
     --model_args pretrained=${base_model},dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval-base \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

baseModelInstruct="lm_eval --model hf \
     --model_args pretrained=/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b-instruct,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval-base-instruct \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
     CUDA_VISIBLE_DEVICES=3 HF_ALLOW_CODE_EVAL=1 $instructIter20 && \
     CUDA_VISIBLE_DEVICES=3 HF_ALLOW_CODE_EVAL=1 $baseModelInstruct && \
     CUDA_VISIBLE_DEVICES=3 HF_ALLOW_CODE_EVAL=1 $baseModel"
