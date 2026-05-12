from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import tempfile
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import verifiers as vf
from datasets import Dataset


DEFAULT_SYSTEM_PROMPT = (
    "You are solving visual directed-graph reasoning tasks. "
    "Inspect the graph image carefully and answer the user's question. "
    "Return only the requested node number or Yes/No, with no explanation."
)

QUESTION_DISTRIBUTION = {
    "forward": 0.5,
    "backward": 0.3,
    "exists": 0.2,
}


@dataclass(frozen=True)
class SpatialSample:
    prompt: list[dict[str, Any]]
    answer: str
    info: str


def prevent_overlap(
    pos: dict[int, np.ndarray],
    min_dist: float = 0.15,
    iterations: int = 100,
    rng: np.random.Generator | None = None,
) -> dict[int, np.ndarray]:
    rng = rng or np.random.default_rng()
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
                        delta = rng.random(2) - 0.5
                        dist = np.linalg.norm(delta)
                    correction = (delta / dist) * (min_dist - dist) * 0.55
                    coords[i] += correction
                    coords[j] -= correction
        if not moved:
            break

    for idx, key in enumerate(keys):
        pos[key] = coords[idx]
    return pos


def graph_png_data_url(
    edges: list[tuple[int, int]],
    num_nodes: int,
    layout_seed: int,
    image_dpi: int = 100,
) -> str:
    graph = nx.DiGraph()
    nodes = list(range(num_nodes))
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    fig, ax = plt.subplots(figsize=(8, 8))
    rng = np.random.default_rng(layout_seed)
    pos = nx.random_layout(graph, seed=layout_seed)
    pos = prevent_overlap(pos, min_dist=0.18, rng=rng)

    node_size = 1600 if num_nodes <= 20 else max(700, int(32000 / num_nodes))
    font_size = 13 if num_nodes <= 20 else max(8, int(240 / num_nodes))

    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_color="white",
        edgecolors="#5A6978",
        node_size=node_size,
        linewidths=2.4,
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        ax=ax,
        font_color="#5A6978",
        font_size=font_size,
        font_weight="bold",
        font_family="sans-serif",
    )
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        edgelist=edges,
        edge_color="#5A6978",
        width=2.4,
        arrowstyle="-|>",
        arrowsize=30,
        connectionstyle="arc3,rad=0.2",
        node_size=node_size,
    )

    ax.axis("off")
    plt.tight_layout(pad=0.1)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=image_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def generate_derangement(nodes: list[int], rng: random.Random) -> list[int]:
    targets = nodes[:]
    while True:
        rng.shuffle(targets)
        if not any(source == target for source, target in zip(nodes, targets)):
            return targets


def choose_question_type(question_distribution: dict[str, float], rng: random.Random) -> str:
    question_types = list(question_distribution.keys())
    weights = list(question_distribution.values())
    return rng.choices(question_types, weights=weights, k=1)[0]


def generate_sample(
    sample_id: int,
    num_nodes: int,
    question_distribution: dict[str, float],
    seed: int,
    image_dpi: int,
    system_prompt: str,
) -> SpatialSample:
    rng = random.Random(seed + sample_id)
    nodes = list(range(num_nodes))
    targets = generate_derangement(nodes, rng)
    edges = list(zip(nodes, targets))
    forward_map = {source: target for source, target in edges}
    backward_map = {target: source for source, target in edges}

    query_node = rng.choice(nodes)
    question_type = choose_question_type(question_distribution, rng)

    if question_type == "forward":
        answer = str(forward_map[query_node])
        question = (
            f"In this directed graph, what node does node {query_node} point to? "
            "Answer with just the number."
        )
    elif question_type == "backward":
        answer = str(backward_map[query_node])
        question = (
            f"In this directed graph, what node has an arrow pointing to node {query_node}? "
            "Answer with just the number."
        )
    elif question_type == "exists":
        if rng.random() < 0.5:
            target = forward_map[query_node]
            answer = "Yes"
        else:
            fake_targets = [node for node in nodes if node not in {forward_map[query_node], query_node}]
            target = rng.choice(fake_targets)
            answer = "No"
        question = (
            f"In this directed graph, is there an arrow pointing from node {query_node} "
            f"to node {target}? Answer Yes or No."
        )
    else:
        raise ValueError(f"Unsupported question_type: {question_type}")

    image_url = graph_png_data_url(edges, num_nodes, layout_seed=seed + sample_id, image_dpi=image_dpi)
    info = {
        "sample_id": sample_id,
        "num_nodes": num_nodes,
        "question_type": question_type,
        "query_node": query_node,
        "edges": edges,
    }

    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": question},
            ],
        }
    ]
    if system_prompt:
        prompt.insert(
            0,
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            },
        )

    return SpatialSample(
        prompt=prompt,
        answer=answer,
        info=json.dumps(info),
    )


def build_dataset(
    num_examples: int,
    num_nodes: int,
    question_distribution: dict[str, float],
    seed: int,
    image_dpi: int,
    system_prompt: str,
) -> Dataset:
    samples = [
        generate_sample(
            sample_id=i,
            num_nodes=num_nodes,
            question_distribution=question_distribution,
            seed=seed,
            image_dpi=image_dpi,
            system_prompt=system_prompt,
        )
        for i in range(num_examples)
    ]
    return Dataset.from_list(
        [
            {
                "prompt": sample.prompt,
                "answer": sample.answer,
                "info": sample.info,
            }
            for sample in samples
        ]
    )


def extract_answer(response: str) -> str:
    response = response.strip()
    yes_no = re.search(r"\b(yes|no)\b", response, flags=re.IGNORECASE)
    if yes_no:
        return yes_no.group(1).capitalize()

    number = re.search(r"\b\d+\b", response)
    if number:
        return number.group(0)

    return response


async def exact_match_reward(completion: vf.Messages, answer: str) -> float:
    if isinstance(completion, str):
        response = completion
    else:
        response = str(completion[-1].get("content", ""))
    return 1.0 if extract_answer(response) == str(answer).strip() else 0.0


def load_environment(
    num_train: int = 512,
    num_eval: int = 128,
    num_nodes: int = 20,
    seed: int = 42,
    eval_seed: int | None = None,
    image_dpi: int = 100,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    question_distribution: dict[str, float] | None = None,
) -> vf.Environment:
    """Load the SpatialMaxx procedural visual graph reasoning environment."""
    if num_nodes < 3:
        raise ValueError("num_nodes must be at least 3")
    if num_train < 1:
        raise ValueError("num_train must be at least 1")
    if num_eval < 1:
        raise ValueError("num_eval must be at least 1")

    distribution = question_distribution or QUESTION_DISTRIBUTION
    unknown_types = set(distribution) - {"forward", "backward", "exists"}
    if unknown_types:
        raise ValueError(f"Unknown question types: {sorted(unknown_types)}")

    train_dataset = build_dataset(
        num_examples=num_train,
        num_nodes=num_nodes,
        question_distribution=distribution,
        seed=seed,
        image_dpi=image_dpi,
        system_prompt=system_prompt,
    )
    eval_dataset = build_dataset(
        num_examples=num_eval,
        num_nodes=num_nodes,
        question_distribution=distribution,
        seed=eval_seed if eval_seed is not None else seed + 1_000_000,
        image_dpi=image_dpi,
        system_prompt=system_prompt,
    )

    rubric = vf.Rubric(funcs=[exact_match_reward])
    return vf.SingleTurnEnv(
        dataset=train_dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
    )
