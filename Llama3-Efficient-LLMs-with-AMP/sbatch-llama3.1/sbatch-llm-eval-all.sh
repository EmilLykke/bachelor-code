#!/usr/bin/env bash

#SBATCH --job-name=llama3.1-eval-p1
#SBATCH --output=result_llm-eval-all-part1_%j.out
#SBATCH --error=error_llm-eval-all-part1_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00

# Part 1 of 2: same task list as part 2 (no WikiText — see sbatch-llm-eval-wikitext.sh).
# Models: tuned_iter_10, tuned_iter_20, instruct_iter_10.
# See sbatch-llm-eval-all-part2.sh for the other three checkpoints.

container_image="/ceph/container/pytorch/pytorch_25.08.sif"

base_model="/ceph/home/student.aau.dk/rj77nt/llama-3.1-8b"

TASKS="piqa,hellaswag,winogrande,arc_easy,arc_challenge,humaneval"

tunedIter10="lm_eval --model hf \
     --model_args pretrained=output/tuned_iter_10,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval_tuned_iter_10 \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

tunedIter20="lm_eval --model hf \
     --model_args pretrained=output/tuned_iter_20,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval_tuned_iter_20 \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

instructIter10="lm_eval --model hf \
     --model_args pretrained=output-instruct/tuned_iter_10,dtype=bfloat16 \
     --tasks ${TASKS} \
     --batch_size 1 \
     --gen_kwargs max_new_tokens=512,do_sample=False \
     --output_path output/eval_instruct_tuned_iter_10 \
     --log_samples \
     --trust_remote_code --confirm_run_unsafe_code"

singularity exec --nv \
     -B ~/bachelor_env:/scratch/bachelor_env \
     $container_image \
     /bin/bash -c "source /scratch/bachelor_env/bin/activate && \
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
     CUDA_VISIBLE_DEVICES=3 HF_ALLOW_CODE_EVAL=1 $tunedIter10 && \
     CUDA_VISIBLE_DEVICES=3 HF_ALLOW_CODE_EVAL=1 $tunedIter20 && \
     CUDA_VISIBLE_DEVICES=3 HF_ALLOW_CODE_EVAL=1 $instructIter10"
