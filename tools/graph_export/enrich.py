import sys
import json
import random
import re
import argparse

def parse_and_enrich(dot_file, output_json, seed):
    
    random.seed(seed)
    
    nodes = {}  
    edges = []
    
    with open(dot_file, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        
        edge_match = re.search(r'"(.*?)"\s*->\s*"(.*?)"', line)
        if edge_match:
            source_raw = edge_match.group(1)
            target_raw = edge_match.group(2)
            
            # Map raw IDs to 0, 1, 2, ...
            if source_raw not in nodes:
                nodes[source_raw] = len(nodes)
            if target_raw not in nodes:
                nodes[target_raw] = len(nodes)
                
            
            weight = random.randint(1, 20)
            
            edges.append({
                "source": nodes[source_raw],
                "target": nodes[target_raw],
                "weight": weight
            })
            
    
    graph_data = {
        "metadata": {
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "seed_used": seed
        },
        "edges": edges
    }
    
    with open(output_json, 'w') as f:
        json.dump(graph_data, f, indent=2)
        
    print(f"Successfully enriched graph! Nodes: {len(nodes)}, Edges: {len(edges)}, Seed: {seed}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrich NetGameSim dot file.")
    parser.add_argument("--input", required=True, help="Input .dot file")
    parser.add_argument("--output", required=True, help="Output .json file")
    parser.add_argument("--seed", type=int, required=True, help="Random seed for weights")
    
    args = parser.parse_args()
    parse_and_enrich(args.input, args.output, args.seed)