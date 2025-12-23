"""
Benchmark Pipeline for Qwen2-VL on Spatial Graph Reasoning
==========================================================

Tests the base model (or LoRA-finetuned model) on the spatial graph dataset
and produces detailed accuracy metrics by question type.

Usage:
    # Benchmark base model
    python benchmark_qwen2vl.py --dataset ./spatial_graph_dataset_test
    
    # Benchmark LoRA model
    python benchmark_qwen2vl.py --dataset ./spatial_graph_dataset_test --lora_path ./qwen2vl_spatial_lora/final
    
    # Use smaller model for testing
    python benchmark_qwen2vl.py --model Qwen/Qwen2-VL-2B-Instruct --dataset ./spatial_graph_dataset_test
"""

import os
import json
import torch
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from collections import defaultdict
import re
import time

from PIL import Image
from tqdm import tqdm


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class BenchmarkConfig:
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct"
    lora_path: Optional[str] = None
    dataset_path: str = "./spatial_graph_dataset_test"
    output_file: str = "benchmark_results.json"
    batch_size: int = 1  # VLMs typically need batch=1 for variable image sizes
    use_flash_attention: bool = True
    max_new_tokens: int = 20
    temperature: float = 0.0  # Greedy decoding for reproducibility
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    image_size: Optional[int] = 512  # Resize images, None to keep original


# ============================================================================
# Model Loading
# ============================================================================

def load_model(config: BenchmarkConfig):
    """Load Qwen2-VL model (optionally with LoRA weights)."""
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    
    print(f"Loading model: {config.model_name}")
    
    # Determine dtype and attention implementation
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    attn_impl = "flash_attention_2" if config.use_flash_attention and torch.cuda.is_available() else "eager"
    
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            config.model_name,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"Flash attention failed, falling back to eager: {e}")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            config.model_name,
            torch_dtype=dtype,
            attn_implementation="eager",
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
    
    # Load LoRA weights if provided
    if config.lora_path:
        from peft import PeftModel
        print(f"Loading LoRA weights from: {config.lora_path}")
        model = PeftModel.from_pretrained(model, config.lora_path)
    
    model.eval()
    
    # Load processor
    processor = AutoProcessor.from_pretrained(
        config.model_name,
        trust_remote_code=True
    )
    
    return model, processor


# ============================================================================
# Answer Extraction & Matching
# ============================================================================

def extract_answer(response: str, question_type: str) -> str:
    """
    Extract the answer from model response.
    Handles various response formats the model might produce.
    """
    response = response.strip()
    
    # Looking for a number (forward or backward questions)
    # Try to extract first number from response
    numbers = re.findall(r'\b(\d+)\b', response)
    if numbers:
        return numbers[0]
    return response  # Return as-is if no number found


def check_answer(predicted: str, expected: str, question_type: str) -> bool:
    """Check if predicted answer matches expected."""
    pred_clean = extract_answer(predicted, question_type)
    exp_clean = str(expected).strip()
    
    return pred_clean == exp_clean


# ============================================================================
# Benchmarking
# ============================================================================

def run_inference(
    model,
    processor,
    image: Image.Image,
    question: str,
    config: BenchmarkConfig
) -> Tuple[str, float]:
    """Run inference on a single sample. Returns (response, latency_seconds)."""
    
    # Prepare messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question}
            ]
        }
    ]
    
    # Apply chat template
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Process inputs
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    )
    
    # Move to device
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # Generate
    start_time = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=config.temperature > 0,
            temperature=config.temperature if config.temperature > 0 else None,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    latency = time.time() - start_time
    
    # Decode only the new tokens
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]
    
    return response.strip(), latency


def benchmark(config: BenchmarkConfig) -> Dict[str, Any]:
    """Run full benchmark and return results."""
    
    # Load model
    model, processor = load_model(config)
    
    # Load dataset
    dataset_path = Path(config.dataset_path)
    with open(dataset_path / "dataset_raw.json") as f:
        samples = json.load(f)
    
    print(f"\nBenchmarking on {len(samples)} samples...")
    print("=" * 60)
    
    # Results storage
    results = {
        "config": {
            "model": config.model_name,
            "lora_path": config.lora_path,
            "dataset": config.dataset_path,
            "num_samples": len(samples),
        },
        "by_question_type": defaultdict(lambda: {"correct": 0, "total": 0, "samples": []}),
        "overall": {"correct": 0, "total": 0},
        "latencies": [],
        "detailed_results": []
    }
    
    # Run inference on each sample
    for sample in tqdm(samples, desc="Evaluating"):
        # Load image
        image_path = dataset_path / sample["image"]
        image = Image.open(image_path).convert("RGB")
        
        if config.image_size:
            image = image.resize(
                (config.image_size, config.image_size),
                Image.LANCZOS
            )
        
        question = sample["question"]
        expected = sample["answer"]
        question_type = sample["question_type"]
        
        # Run inference
        response, latency = run_inference(model, processor, image, question, config)
        results["latencies"].append(latency)
        
        # Check correctness
        is_correct = check_answer(response, expected, question_type)
        
        # Update stats
        results["overall"]["total"] += 1
        results["by_question_type"][question_type]["total"] += 1
        
        if is_correct:
            results["overall"]["correct"] += 1
            results["by_question_type"][question_type]["correct"] += 1
        
        # Store detailed result
        detail = {
            "id": sample["id"],
            "question_type": question_type,
            "question": question,
            "expected": expected,
            "predicted": response,
            "extracted": extract_answer(response, question_type),
            "correct": is_correct,
            "latency": latency
        }
        results["detailed_results"].append(detail)
        results["by_question_type"][question_type]["samples"].append(detail)
    
    # Calculate final metrics
    results["overall"]["accuracy"] = (
        results["overall"]["correct"] / results["overall"]["total"]
        if results["overall"]["total"] > 0 else 0
    )
    
    for qtype in results["by_question_type"]:
        stats = results["by_question_type"][qtype]
        stats["accuracy"] = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
    
    results["avg_latency"] = sum(results["latencies"]) / len(results["latencies"])
    
    # Convert defaultdict to regular dict for JSON serialization
    results["by_question_type"] = dict(results["by_question_type"])
    
    return results


def print_results(results: Dict[str, Any]):
    """Print formatted benchmark results."""
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    
    print(f"\nModel: {results['config']['model']}")
    if results['config']['lora_path']:
        print(f"LoRA:  {results['config']['lora_path']}")
    print(f"Dataset: {results['config']['dataset']}")
    print(f"Samples: {results['config']['num_samples']}")
    
    print("\n" + "-" * 60)
    print("ACCURACY BY QUESTION TYPE")
    print("-" * 60)
    
    for qtype, stats in results["by_question_type"].items():
        acc = stats["accuracy"] * 100
        print(f"  {qtype:12s}: {stats['correct']:3d}/{stats['total']:3d} = {acc:5.1f}%")
    
    print("-" * 60)
    overall_acc = results["overall"]["accuracy"] * 100
    print(f"  {'OVERALL':12s}: {results['overall']['correct']:3d}/{results['overall']['total']:3d} = {overall_acc:5.1f}%")
    
    print(f"\nAverage latency: {results['avg_latency']:.2f}s per sample")
    
    # Show some example failures
    failures = [r for r in results["detailed_results"] if not r["correct"]]
    if failures:
        print("\n" + "-" * 60)
        print("SAMPLE FAILURES (first 5)")
        print("-" * 60)
        for fail in failures[:5]:
            print(f"\n  Type: {fail['question_type']}")
            print(f"  Q: {fail['question']}")
            print(f"  Expected: {fail['expected']}")
            print(f"  Got: {fail['predicted']}")
            print(f"  Extracted: {fail['extracted']}")


def save_results(results: Dict[str, Any], output_file: str):
    """Save results to JSON file."""
    # Remove detailed samples from by_question_type to reduce file size
    results_to_save = results.copy()
    for qtype in results_to_save["by_question_type"]:
        results_to_save["by_question_type"][qtype] = {
            k: v for k, v in results_to_save["by_question_type"][qtype].items()
            if k != "samples"
        }
    
    with open(output_file, "w") as f:
        json.dump(results_to_save, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Benchmark Qwen2-VL on spatial graph reasoning")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-VL-2B-Instruct",
                        help="Model name or path")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="Path to LoRA weights (optional)")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to dataset directory")
    parser.add_argument("--output", type=str, default="benchmark_results.json",
                        help="Output file for results")
    parser.add_argument("--image_size", type=int, default=512,
                        help="Resize images to this size (0 for no resize)")
    parser.add_argument("--max_tokens", type=int, default=20,
                        help="Maximum tokens to generate")
    parser.add_argument("--no_flash_attn", action="store_true",
                        help="Disable flash attention")
    
    args = parser.parse_args()
    
    config = BenchmarkConfig(
        model_name=args.model,
        lora_path=args.lora_path,
        dataset_path=args.dataset,
        output_file=args.output,
        image_size=args.image_size if args.image_size > 0 else None,
        max_new_tokens=args.max_tokens,
        use_flash_attention=not args.no_flash_attn,
    )
    
    results = benchmark(config)
    print_results(results)
    save_results(results, config.output_file)


if __name__ == "__main__":
    main()
