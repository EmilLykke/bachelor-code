import argparse
import os

import torch
from datasets import load_dataset
# Updated: added prepare_model_for_kbit_training to handle mixed-device gradient flow with quantization.
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# Updated: added BitsAndBytesConfig to enable 4-bit quantization for low-VRAM GPUs (e.g. RTX 3070 8GB).
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, Trainer, TrainingArguments, default_data_collator)


def fine_tune_model(
    pruned_model_dir: str,
    tuned_model_dir: str,
    arch: str,
    num_train_epochs: float = 2,
    save_steps: int = 200,
    logging_steps: int = 10,
    num_samples: int = None,
    target_modules: list = None,
    report_to: str = None
):
    """
    Fine-tune a model using LoRA.
    Parameters:
      - pruned_model_dir (str): Directory containing the pruned model and tokenizer.
      - tuned_model_dir (str): Directory where the fine-tuned model will be saved.
      - arch (str): Model architecture, currently only "llama" is supported.
      - num_train_epochs (float): Number of training epochs.
      - save_steps (int): Frequency (in steps) at which checkpoints are saved.
      - logging_steps (int): Frequency (in steps) for logging training progress.
      - num_samples (int): If provided, limits the training dataset to the first num_samples examples.
      - target_modules (list): Optional list of target modules for LoRA. If not provided, defaults based on `arch`.

    Returns:
      - The fine-tuned model.
    """

    if target_modules is None:
        if arch == "llama":
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj", "up_proj"]
        else:
            raise ValueError(f"Unsupported architecture: {arch}")

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(pruned_model_dir, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    # Load configuration and pruned model.
    config = AutoConfig.from_pretrained(pruned_model_dir)

    # Updated: 4-bit quantization config to reduce VRAM usage from ~9.5GB (fp16) to ~3GB,
    # allowing fine-tuning on GPUs with 8GB VRAM such as the RTX 3070.
    # Maybe not needed
    # bnb_config = BitsAndBytesConfig(
    #     load_in_4bit=True,
    #     bnb_4bit_use_double_quant=True,
    #     bnb_4bit_quant_type="nf4",
    #     bnb_4bit_compute_dtype=torch.float16
    # )

    try:
        # Updated: replaced torch_dtype with quantization_config for 4-bit loading.
        model = AutoModelForCausalLM.from_pretrained(
            pruned_model_dir,
            config=config,
            # Removed for now because we have plenty of memory on school hardware
            # quantization_config=bnb_config,
            torch_dtype=torch.float16,
            # Removed to prevent gpu spread
            # device_map="auto"
            device_map={"": 0}
        )
    except Exception as e:
        print(f"Warning during model loading: {e}")
        # Updated: replaced torch_dtype with quantization_config for 4-bit loading.
        model = AutoModelForCausalLM.from_pretrained(
            pruned_model_dir,
            config=config,
            torch_dtype=torch.float16,
            # quantization_config=bnb_config,
            # device_map="auto",
            device_map={"": 0},
            ignore_mismatched_sizes=True
        )

    # Updated: prepares quantized model for training by casting layer norms and
    # enabling gradient checkpointing, fixing the mixed-device gradient error.
    # Removed becuase we are not kbit_traning
    # model = prepare_model_for_kbit_training(model)

    # LoRA Configuration
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Apply LoRA to the model.
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load the Alpaca Cleaned Dataset.
    dataset = load_dataset("yahma/alpaca-cleaned")["train"]
    print(f"Total number of samples in the dataset: {len(dataset)}")

    # If a sample limit is provided, select only the first num_samples examples.
    if num_samples is not None:
        dataset = dataset.select(range(num_samples))

    # Preprocess the dataset using the tokenizer.
    tokenized_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer),
        batched=False,
        remove_columns=dataset.column_names
    )

    # Training Arguments.
    training_args = TrainingArguments(
        output_dir=tuned_model_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=num_train_epochs,
        learning_rate=3e-4,
        fp16=True,
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=2,
        # Changed from evaluation_strategy to eval_strategy to fix the error
        eval_strategy="no",
        report_to=report_to
    )

    # Initialize Trainer and start training.
    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset,
        args=training_args,
        data_collator=default_data_collator
    )

    # If the output directory already contains saved checkpoints from a previous run
    # (e.g. the job was killed or hit a time limit), automatically resume from the
    # latest one rather than starting over from step 0.
    # The Trainer saves checkpoints as checkpoint-<step> folders inside output_dir.
    # We find the one with the highest step number and pass it to train().
    # This works on PyTorch 2.5.1+ — no version upgrade needed.
    resume_checkpoint = None
    if os.path.isdir(tuned_model_dir):
        checkpoints = [
            d for d in os.listdir(tuned_model_dir)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(tuned_model_dir, d))
        ]
        if checkpoints:
            latest = max(checkpoints, key=lambda x: int(x.split("-")[-1]))
            resume_checkpoint = os.path.join(tuned_model_dir, latest)
            print(f"Resuming training from checkpoint: {resume_checkpoint}")

    trainer.train(resume_from_checkpoint=resume_checkpoint)

    # Merge LoRA weights and unload adapters.
    model = model.merge_and_unload()

    # Save the fine-tuned model and tokenizer.
    os.makedirs(tuned_model_dir, exist_ok=True)
    model.save_pretrained(tuned_model_dir)
    tokenizer.save_pretrained(tuned_model_dir)

    return model


def preprocess_function(examples, tokenizer):
    """
    Preprocess a single example from the dataset.
    It creates a prompt from the instruction and input, tokenizes both prompt and output,
    and constructs the corresponding labels.

    Parameters:
      - examples (dict): A single example containing "instruction", "input", and "output".
      - tokenizer: The tokenizer instance used for tokenization.

    Returns:
      - A dictionary with tokenized "input_ids", "attention_mask", and "labels".
    """
    instruction = examples["instruction"]
    input_text = examples["input"]
    response = examples["output"]

    if input_text.strip() != "":
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
    else:
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""

    prompt_ids = tokenizer(prompt, truncation=True, max_length=512)
    response_ids = tokenizer(response, truncation=True, max_length=512)

    input_ids = prompt_ids["input_ids"] + response_ids["input_ids"] + [tokenizer.eos_token_id]
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids["input_ids"]) + response_ids["input_ids"] + [tokenizer.eos_token_id]

    max_length = 512
    input_ids = input_ids[:max_length]
    attention_mask = attention_mask[:max_length]
    labels = labels[:max_length]

    # Updated: pad sequences to max_length so default_data_collator can stack
    # them into uniform batch tensors. Labels use -100 to ignore padding in loss.
    pad_length = max_length - len(input_ids)
    input_ids = input_ids + [tokenizer.pad_token_id] * pad_length
    attention_mask = attention_mask + [0] * pad_length
    labels = labels + [-100] * pad_length

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune a model using LoRA with configurable training epochs, sample size, and step frequency."
    )
    parser.add_argument("--pruned_model_dir", type=str, required=True, help="Directory of the pruned model.")
    parser.add_argument("--tuned_model_dir", type=str, required=True, help="Directory to save the tuned model.")
    parser.add_argument("--arch", type=str, choices=["llama"], required=True, help="Model architecture: currently only 'llama' is supported.")
    parser.add_argument("--num_train_epochs", type=float, default=2, help="Number of training epochs for fine-tuning.")
    parser.add_argument("--save_steps", type=int, default=200, help="Number of steps between saving model checkpoints.")
    parser.add_argument("--logging_steps", type=int, default=10, help="Number of steps between logging training progress.")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of samples to use from the dataset per epoch.")
    parser.add_argument("--target_modules", type=str, default=None, help="Comma-separated list of target modules.")
    # also had to change the default to 'none' because it was complaining about the default being None
    parser.add_argument("--report_to", type=str, default="none", help="Reporting service to use (e.g. wandb, tensorboard). Defaults to 'none'.")
    args = parser.parse_args()

    # If a custom target modules list is provided, split it into a list.
    if args.target_modules:
        modules = [x.strip() for x in args.target_modules.split(",")]
    else:
        modules = None

    fine_tune_model(
        pruned_model_dir=args.pruned_model_dir,
        tuned_model_dir=args.tuned_model_dir,
        arch=args.arch,
        num_train_epochs=args.num_train_epochs,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        num_samples=args.num_samples,
        target_modules=modules,
        report_to=args.report_to
    )
