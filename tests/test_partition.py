"""
Unit tests for tools/partition/partition.py.
Run with: pytest tests/test_partition.py -v
"""
import json
import math
import sys
import os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'partition'))
from partition import partition_graph


def _write_graph(edges, num_nodes, tmp_dir):
    path = os.path.join(tmp_dir, 'graph.json')
    data = {
        'metadata': {'num_nodes': num_nodes, 'num_edges': len(edges), 'seed_used': 1},
        'edges': edges
    }
    with open(path, 'w') as f:
        json.dump(data, f)
    return path


def _load_partition(tmp_dir):
    path = os.path.join(tmp_dir, 'part.json')
    with open(path) as f:
        return json.load(f)


# Test 1: Contiguous ownership assignment
def test_contiguous_ownership_4_nodes_2_ranks():
    with tempfile.TemporaryDirectory() as tmp:
        edges = [{'source': 0, 'target': 1, 'weight': 1},
                 {'source': 2, 'target': 3, 'weight': 1}]
        gpath = _write_graph(edges, 4, tmp)
        opath = os.path.join(tmp, 'part.json')
        partition_graph(gpath, opath, 2)
        part = _load_partition(tmp)

        ownership = {int(k): v for k, v in part['ownership'].items()}
        assert ownership[0] == 0
        assert ownership[1] == 0
        assert ownership[2] == 1
        assert ownership[3] == 1


# Test 2: Every node is assigned to exactly one rank
def test_every_node_has_exactly_one_owner():
    with tempfile.TemporaryDirectory() as tmp:
        edges = [{'source': i, 'target': i + 1, 'weight': 1} for i in range(9)]
        gpath = _write_graph(edges, 10, tmp)
        opath = os.path.join(tmp, 'part.json')
        partition_graph(gpath, opath, 4)
        part = _load_partition(tmp)

        ownership = part['ownership']
        assert len(ownership) == 10, "All 10 nodes must appear in ownership map"
        for node_id, rank in ownership.items():
            assert 0 <= rank < 4, f"Node {node_id} assigned to invalid rank {rank}"


# Test 3: Ghost-node detection for cross-rank edges
def test_ghost_nodes_detected_for_cross_rank_edges():
    with tempfile.TemporaryDirectory() as tmp:
        edges = [
            {'source': 0, 'target': 1, 'weight': 1},
            {'source': 1, 'target': 2, 'weight': 1},  # cross-rank
            {'source': 2, 'target': 3, 'weight': 1},
        ]
        gpath = _write_graph(edges, 4, tmp)
        opath = os.path.join(tmp, 'part.json')
        partition_graph(gpath, opath, 2)
        part = _load_partition(tmp)

        ghost_0 = part['ghost_nodes']['0']
        ghost_1 = part['ghost_nodes']['1']
        assert 2 in ghost_0, "Node 2 (owned by rank 1) must be a ghost for rank 0"
        assert 1 in ghost_1, "Node 1 (owned by rank 0) must be a ghost for rank 1"


# Test 4: No ghost nodes when all edges are intra-rank
def test_no_ghost_nodes_for_intra_rank_edges():
    with tempfile.TemporaryDirectory() as tmp:
        edges = [
            {'source': 0, 'target': 1, 'weight': 1},
            {'source': 2, 'target': 3, 'weight': 1},
        ]
        gpath = _write_graph(edges, 4, tmp)
        opath = os.path.join(tmp, 'part.json')
        partition_graph(gpath, opath, 2)
        part = _load_partition(tmp)

        for rank, ghosts in part['ghost_nodes'].items():
            assert ghosts == [], f"Rank {rank} should have no ghost nodes, got {ghosts}"


# Test 5: Partition is roughly balanced (no rank gets zero nodes)
def test_partition_is_balanced():
    with tempfile.TemporaryDirectory() as tmp:
        edges = [{'source': i, 'target': (i + 1) % 6, 'weight': 1} for i in range(6)]
        gpath = _write_graph(edges, 6, tmp)
        opath = os.path.join(tmp, 'part.json')
        partition_graph(gpath, opath, 3)
        part = _load_partition(tmp)

        ownership = part['ownership']
        counts = [0, 0, 0]
        for rank in ownership.values():
            counts[rank] += 1

        chunk_size = math.ceil(6 / 3)  # = 2
        for r, c in enumerate(counts):
            assert c > 0, f"Rank {r} has 0 nodes — every rank must own at least one node"
            assert c <= chunk_size, \
                f"Rank {r} has {c} nodes; expected at most chunk_size={chunk_size}"
