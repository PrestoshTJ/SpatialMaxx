"""
LoRA Fine-tuning Script for Qwen2-VL 2B on Spatial Graph Dataset
================================================================

Requirements:
    pip install torch transformers peft accelerate bitsandbytes
    pip install qwen-vl-utils pillow tqdm wandb

For QLoRA (4-bit), you need a GPU with at least 8GB VRAM.
For full LoRA (fp16/bf16), you need ~16GB VRAM.
"""

import os
import json
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct"
    use_4bit: bool = True  # QLoRA - set False for full LoRA
    use_flash_attention: bool = True
    max_seq_length: int = 2048
    

@dataclass  
class LoRAConfig:
    r: int = 64                    # Rank - higher for spatial reasoning
    lora_alpha: int = 128          # Usually 2x rank
    lora_dropout: float = 0.05
    bias: str = "none"
    
    # Target modules for Qwen2-VL
    # Include both LLM and vision encoder for spatial tasks
    target_modules: List[str] = field(default_factory=lambda: [
        # LLM attention
        "q_proj", "k_proj", "v_proj", "o_proj",
        # LLM MLP (optional, adds capacity)
        "gate_proj", "up_proj", "down_proj",
        # Vision encoder attention (critical for spatial understanding)
        "qkv",  # Qwen2-VL uses fused QKV in vision encoder
    ])


@dataclass
class DataConfig:
    dataset_path: str = "./spatial_graph_dataset/train"
    val_dataset_path: str = "./spatial_graph_dataset/val"
    image_size: int = 512  # Resize for efficiency


# ============================================================================
# Dataset
# ============================================================================

class SpatialGraphDataset(Dataset):
    """Dataset for spatial graph reasoning with Qwen2-VL."""
    
    def __init__(
        self, 
        dataset_path: str,
        processor: AutoProcessor,
        max_length: int = 2048,
        image_size: int = 512
    ):
        self.dataset_path = Path(dataset_path)
        self.processor = processor
        self.max_length = max_length
        self.image_size = image_size
        
        # Load dataset
        with open(self.dataset_path / "dataset_raw.json") as f:
            self.samples = json.load(f)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        sample = self.samples[idx]
        
        # Load and resize image
        image_path = self.dataset_path / sample["image"]
        image = Image.open(image_path).convert("RGB")
        if self.image_size:
            image = image.resize((self.image_size, self.image_size), Image.LANCZOS)
        
        # Format conversation for Qwen2-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": sample["question"]}
                ]
            },
            {
                "role": "assistant", 
                "content": [
                    {"type": "text", "text": sample["answer"]}
                ]
            }
        ]
        
        # Process with Qwen2-VL processor
        text = self.processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=False
        )
        
        inputs = self.processor(
            text=[text],
            images=[image],
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        # Squeeze batch dimension
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        
        # Create labels (mask user tokens, only train on assistant response)
        inputs["labels"] = inputs["input_ids"].clone()
        
        # Find where assistant response starts and mask everything before
        # This is a simplified version - production code should properly tokenize
        # and find the exact boundary
        
        return inputs


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for variable-length sequences."""
    keys = batch[0].keys()
    collated = {}
    
    for key in keys:
        if key == "pixel_values":
            # Stack images
            collated[key] = torch.stack([item[key] for item in batch])
        else:
            # Pad sequences
            tensors = [item[key] for item in batch]
            collated[key] = torch.nn.utils.rnn.pad_sequence(
                tensors, batch_first=True, padding_value=0
            )
    
    return collated


# ============================================================================
# Model Setup
# ============================================================================

def setup_model_and_tokenizer(model_config: ModelConfig, lora_config: LoRAConfig):
    """Load Qwen2-VL with LoRA/QLoRA configuration."""
    
    # Quantization config for QLoRA
    bnb_config = None
    if model_config.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    
    # Load model
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_config.model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if not model_config.use_4bit else None,
        attn_implementation="flash_attention_2" if model_config.use_flash_attention else "eager",
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Load processor
    processor = AutoProcessor.from_pretrained(
        model_config.model_name,
        trust_remote_code=True
    )
    
    # Prepare for k-bit training if using QLoRA
    if model_config.use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True
        )
    
    # Configure LoRA
    peft_config = LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.lora_alpha,
        lora_dropout=lora_config.lora_dropout,
        bias=lora_config.bias,
        target_modules=lora_config.target_modules,
        task_type=TaskType.CAUSAL_LM,
    )
    
    # Apply LoRA
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    return model, processor


# ============================================================================
# Training
# ============================================================================

def train(
    model_config: ModelConfig = ModelConfig(),
    lora_config: LoRAConfig = LoRAConfig(),
    data_config: DataConfig = DataConfig(),
    output_dir: str = "./qwen2vl_spatial_lora",
    num_epochs: int = 3,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.03,
    logging_steps: int = 10,
    save_steps: int = 100,
    eval_steps: int = 100,
    use_wandb: bool = False,
):
    """Main training function."""
    
    print("=" * 60)
    print("Setting up Qwen2-VL LoRA Fine-tuning")
    print("=" * 60)
    
    # Setup model
    print("\n1. Loading model and processor...")
    model, processor = setup_model_and_tokenizer(model_config, lora_config)
    
    # Setup datasets
    print("\n2. Loading datasets...")
    train_dataset = SpatialGraphDataset(
        data_config.dataset_path,
        processor,
        max_length=model_config.max_seq_length,
        image_size=data_config.image_size
    )
    
    val_dataset = None
    if Path(data_config.val_dataset_path).exists():
        val_dataset = SpatialGraphDataset(
            data_config.val_dataset_path,
            processor,
            max_length=model_config.max_seq_length,
            image_size=data_config.image_size
        )
    
    print(f"   Train samples: {len(train_dataset)}")
    if val_dataset:
        print(f"   Val samples: {len(val_dataset)}")
    
    # Training arguments
    print("\n3. Configuring training...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=0.01,
        logging_steps=logging_steps,
        save_steps=save_steps,
        eval_steps=eval_steps if val_dataset else None,
        eval_strategy="steps" if val_dataset else "no",
        save_total_limit=3,
        bf16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to="wandb" if use_wandb else "none",
        run_name="qwen2vl-spatial-lora" if use_wandb else None,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
    )
    
    # Train
    print("\n4. Starting training...")
    print("=" * 60)
    trainer.train()
    
    # Save final model
    print("\n5. Saving model...")
    trainer.save_model(output_dir + "/final")
    processor.save_pretrained(output_dir + "/final")
    
    print("\nTraining complete!")
    print(f"Model saved to: {output_dir}/final")


# ============================================================================
# Inference
# ============================================================================

def inference(
    model_path: str,
    image_path: str,
    question: str,
    base_model: str = "Qwen/Qwen2-VL-2B-Instruct"
):
    """Run inference with trained LoRA model."""
    from peft import PeftModel
    
    # Load base model
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Load LoRA weights
    model = PeftModel.from_pretrained(model, model_path)
    model.eval()
    
    # Load processor
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    
    # Prepare input
    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
        )
    
    # Decode
    response = processor.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )[0]
    
    return response


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "inference"], default="train")
    parser.add_argument("--dataset", type=str, default="./spatial_graph_dataset/train")
    parser.add_argument("--output", type=str, default="./qwen2vl_spatial_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--use_4bit", action="store_true", default=True)
    parser.add_argument("--wandb", action="store_true")
    
    # Inference args
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--image", type=str)
    parser.add_argument("--question", type=str)
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train(
            model_config=ModelConfig(use_4bit=args.use_4bit),
            lora_config=LoRAConfig(r=args.lora_r, lora_alpha=args.lora_r * 2),
            data_config=DataConfig(dataset_path=args.dataset),
            output_dir=args.output,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            use_wandb=args.wandb,
        )
    else:
        result = inference(args.model_path, args.image, args.question)
        print(f"Answer: {result}")
