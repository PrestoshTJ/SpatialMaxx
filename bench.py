import networkx as nx
import matplotlib.pyplot as plt
import random
import numpy as np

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

def generate_graph_with_selection():
    num_nodes = 20
    G = nx.DiGraph()
    nodes = list(range(num_nodes))
    G.add_nodes_from(nodes)

    # --- 1. Edge Generation (Derangement) ---
    targets = list(nodes)
    while True:
        random.shuffle(targets)
        if not any(n == t for n, t in zip(nodes, targets)):
            break
    
    # Create edge list
    all_edges = [(n, t) for n, t in zip(nodes, targets)]
    G.add_edges_from(all_edges)

    # --- 2. SELECTION LOGIC ---
    # Random variable q chosen from 0 to 19
    q = random.choice(nodes)
    
    # Find the node q points to (TARGET_VALUE)
    # Since it's a derangement, there is exactly one target for q
    TARGET_VALUE = [t for s, t in all_edges if s == q][0]

    print(f"Selected Node (q): {q}")
    print(f"Target Node (TARGET_VALUE): {TARGET_VALUE}")

    # --- 3. Configuration ---
    LARGER_NODE_SIZE = 2500  
    FONT_SIZE = 16
    ARROW_SIZE = 40       
    LINE_WIDTH = 3.0      
    
    plt.figure(figsize=(12, 12))

    # --- 4. Custom Layout ---
    pos = nx.random_layout(G)
    pos = prevent_overlap(pos, min_dist=0.18)

    # --- 5. Drawing ---
    
    # A. Draw ALL nodes first (default style)
    nx.draw_networkx_nodes(
        G, pos,
        node_color='white',
        edgecolors='#5A6978',
        node_size=LARGER_NODE_SIZE,
        linewidths=3.0 
    )
    
    # B. Draw the SELECTED node (q) - CHANGED TO MATCH DEFAULT
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=[q],
        node_color='white',       # Changed from #FFD700
        edgecolors='#5A6978',     # Changed from #FFD700
        node_size=LARGER_NODE_SIZE,
        linewidths=3.0
    )

    # C. Draw Labels
    nx.draw_networkx_labels(
        G, pos,
        font_color='#5A6978',
        font_size=FONT_SIZE,
        font_weight='bold',
        font_family='sans-serif'
    )

    # D. Draw ALL edges (default style)
    # We filter out the selected edge to draw it separately later so it's on top
    regular_edges = [e for e in all_edges if e[0] != q]
    nx.draw_networkx_edges(
        G, pos,
        edgelist=regular_edges,
        edge_color='#5A6978',
        width=LINE_WIDTH,
        arrowstyle='-|>',
        arrowsize=ARROW_SIZE,
        connectionstyle='arc3,rad=0.2',
        node_size=LARGER_NODE_SIZE
    )

    # E. Draw the SELECTED arrow (q -> TARGET_VALUE) - CHANGED TO MATCH DEFAULT
    nx.draw_networkx_edges(
        G, pos,
        edgelist=[(q, TARGET_VALUE)],
        edge_color='#5A6978',     # Changed from #FFD700
        width=LINE_WIDTH,         # Changed from LINE_WIDTH + 2
        arrowstyle='-|>',
        arrowsize=ARROW_SIZE,
        connectionstyle='arc3,rad=0.2',
        node_size=LARGER_NODE_SIZE
    )

    plt.title(f"Selected q={q}, pointing to TARGET_VALUE={TARGET_VALUE}", color='#5A6978', fontsize=15)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    generate_graph_with_selection()
