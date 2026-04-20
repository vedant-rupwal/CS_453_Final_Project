import json
import argparse
import math

def partition_graph(input_json, output_json, num_ranks):
    with open(input_json, 'r') as f:
        graph = json.load(f)
        
    num_nodes = graph['metadata']['num_nodes']
    edges = graph['edges']
    
    
    chunk_size = math.ceil(num_nodes / num_ranks)
    ownership = {}
    for node_id in range(num_nodes):
        rank = min(node_id // chunk_size, num_ranks - 1)
        ownership[node_id] = rank
        
    
    ghost_nodes = {r: set() for r in range(num_ranks)}
    
    for edge in edges:
        u = edge['source']
        v = edge['target']
        owner_u = ownership[u]
        owner_v = ownership[v]
        
        
        if owner_u != owner_v:
            ghost_nodes[owner_u].add(v)
            ghost_nodes[owner_v].add(u) 
   
    ghost_nodes_serializable = {str(r): list(nodes) for r, nodes in ghost_nodes.items()}
    
   
    partition_data = {
        "metadata": {
            "num_ranks": num_ranks,
            "partition_strategy": "contiguous"
        },
        "ownership": ownership,
        "ghost_nodes": ghost_nodes_serializable
    }
    
    with open(output_json, 'w') as f:
        json.dump(partition_data, f, indent=2)
        
    print(f"Successfully partitioned {num_nodes} nodes across {num_ranks} ranks!")
    for r in range(num_ranks):
        owned_count = sum(1 for n, rank in ownership.items() if rank == r)
        ghost_count = len(ghost_nodes[r])
        print(f"  Rank {r}: {owned_count} nodes, {ghost_count} ghost nodes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ranks", type=int, required=True)
    
    args = parser.parse_args()
    partition_graph(args.input, args.output, args.ranks)
