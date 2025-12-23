import networkx as nx
import matplotlib.pyplot as plt
import random
import numpy as np
import json
import os
from pathlib import Path
from tqdm import tqdm

def prevent_overlap(pos, min_dist=0.15, iterations=100):
    keys = list(pos.keys())
    coords = np.array([pos[k] for k in keys])
    
    for _ in range(iterations):
        moved = False
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                delta = coords[i] - coords[j]
                dist = np.linalg.norm(delta)
                if dist < min_dist:
                    moved = True
                    if dist == 0:
                        delta = np.random.rand(2) - 0.5
                        dist = np.linalg.norm(delta)
                    correction = (delta / dist) * (min_dist - dist) * 0.55
                    coords[i] += correction
                    coords[j] -= correction
        if not moved:
            break
            
    for idx, k in enumerate(keys):
        pos[k] = coords[idx]
    return pos


def generate_single_sample(
    sample_id: int,
    output_dir: Path,
    num_nodes: int = 20,
    question_type: str = "forward"  # "forward", "backward", "exists"
):
    """
    Generate a single graph image and corresponding QA pair.
    
    question_type:
        - "forward": What node does X point to?
        - "backward": What node points to X?
        - "exists": Does an arrow from X to Y exist?
    """
    G = nx.DiGraph()
    nodes = list(range(num_nodes))
    G.add_nodes_from(nodes)
    
    # Derangement for edges
    targets = list(nodes)
    while True:
        random.shuffle(targets)
        if not any(n == t for n, t in zip(nodes, targets)):
            break
    
    all_edges = [(n, t) for n, t in zip(nodes, targets)]
    G.add_edges_from(all_edges)
    
    # Build lookup dicts
    forward_map = {s: t for s, t in all_edges}  # node -> target
    backward_map = {t: s for s, t in all_edges}  # target -> source
    
    # Select query node
    q = random.choice(nodes)
    
    # Generate question and answer based on type
    if question_type == "forward":
        answer = forward_map[q]
        question = f"In this directed graph, what node does node {q} point to? Answer with just the number."
        answer_str = str(answer)
        
    elif question_type == "backward":
        answer = backward_map[q]
        question = f"In this directed graph, what node has an arrow pointing to node {q}? Answer with just the number."
        answer_str = str(answer)
        
    elif question_type == "exists":
        # 50% chance of asking about a real edge vs fake edge
        if random.random() < 0.5:
            # Real edge
            target = forward_map[q]
            answer_str = "Yes"
        else:
            # Fake edge - pick a node that q does NOT point to
            fake_targets = [n for n in nodes if n != forward_map[q] and n != q]
            target = random.choice(fake_targets)
            answer_str = "No"
        question = f"In this directed graph, is there an arrow pointing from node {q} to node {target}? Answer Yes or No."
    
    # --- Visualization (no highlighting) ---
    LARGER_NODE_SIZE = 2500
    FONT_SIZE = 16
    ARROW_SIZE = 40
    LINE_WIDTH = 3.0
    
    fig, ax = plt.subplots(figsize=(12, 12))
    
    pos = nx.random_layout(G, seed=sample_id)  # Seed for reproducibility if needed
    pos = prevent_overlap(pos, min_dist=0.18)
    
    # Draw all nodes
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color='white',
        edgecolors='#5A6978',
        node_size=LARGER_NODE_SIZE,
        linewidths=3.0
    )
    
    # Draw labels
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_color='#5A6978',
        font_size=FONT_SIZE,
        font_weight='bold',
        font_family='sans-serif'
    )
    
    # Draw all edges uniformly
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edgelist=all_edges,
        edge_color='#5A6978',
        width=LINE_WIDTH,
        arrowstyle='-|>',
        arrowsize=ARROW_SIZE,
        connectionstyle='arc3,rad=0.2',
        node_size=LARGER_NODE_SIZE
    )
    
    ax.axis('off')
    plt.tight_layout()
    
    # Save image
    image_filename = f"graph_{sample_id:05d}.png"
    image_path = output_dir / "images" / image_filename
    plt.savefig(image_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close(fig)
    
    return {
        "id": sample_id,
        "image": f"images/{image_filename}",
        "question_type": question_type,
        "question": question,
        "answer": answer_str,
        "metadata": {
            "query_node": q,
            "num_nodes": num_nodes,
            "edges": all_edges
        }
    }


def generate_dataset(
    num_samples: int = 100,
    output_dir: str = "./spatial_graph_dataset",
    num_nodes: int = 20,
    question_distribution: dict = None
):
    """
    Generate a complete dataset for VLM fine-tuning.
    """
    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    
    if question_distribution is None:
        question_distribution = {
            "forward": 0.5,
            "backward": 0.3,
            "exists": 0.2
        }
    
    question_types = list(question_distribution.keys())
    question_weights = list(question_distribution.values())
    
    samples = []
    
    for i in tqdm(range(num_samples), desc="Generating samples"):
        qtype = random.choices(question_types, weights=question_weights, k=1)[0]
        sample = generate_single_sample(
            sample_id=i,
            output_dir=output_dir,
            num_nodes=num_nodes,
            question_type=qtype
        )
        samples.append(sample)
    
    # Save in multiple formats
    
    # 1. Raw JSON (full metadata)
    with open(output_dir / "dataset_raw.json", "w") as f:
        json.dump(samples, f, indent=2)
    
    # 2. Qwen2-VL conversation format
    qwen_format = []
    for s in samples:
        qwen_format.append({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": s["image"]},
                        {"type": "text", "text": s["question"]}
                    ]
                },
                {
                    "role": "assistant",
                    "content": s["answer"]
                }
            ]
        })
    
    with open(output_dir / "dataset_qwen.json", "w") as f:
        json.dump(qwen_format, f, indent=2)
    
    # 3. LLaMA-Factory compatible format
    llama_factory_format = []
    for s in samples:
        llama_factory_format.append({
            "images": [s["image"]],
            "conversations": [
                {"from": "human", "value": f"<image>\n{s['question']}"},
                {"from": "gpt", "value": s["answer"]}
            ]
        })
    
    with open(output_dir / "dataset_llamafactory.json", "w") as f:
        json.dump(llama_factory_format, f, indent=2)
    
    print(f"\nDataset generated: {num_samples} samples")
    print(f"Output directory: {output_dir}")
    print(f"Files created:")
    print(f"  - dataset_raw.json (full metadata)")
    print(f"  - dataset_qwen.json (Qwen2-VL format)")
    print(f"  - dataset_llamafactory.json (LLaMA-Factory format)")
    
    return samples


def generate_train_val_split(
    num_train: int = 0,
    num_val: int = 100,
    output_dir: str = "./spatial_graph_dataset"
):
    """Generate train/val splits with different random seeds."""
    output_dir = Path(output_dir)
    
    # Training set
    random.seed(42)
    np.random.seed(42)
    print("Generating training set...")
    generate_dataset(num_train, output_dir / "train")
    
    # Validation set (different seed for different graphs)
    random.seed(123)
    np.random.seed(123)
    print("\nGenerating validation set...")
    generate_dataset(num_val, output_dir / "val")


if __name__ == "__main__":
    # Generate a small test batch
    generate_dataset(
        num_samples=100,
        output_dir="./spatial_graph_dataset_test",
        num_nodes=20
    )
