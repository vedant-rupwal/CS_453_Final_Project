"""
Unit tests for tools/graph_export/enrich.py.
Run with: pytest tests/test_enrich.py -v
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'graph_export'))
from enrich import parse_and_enrich


def _write_dot(lines, tmp_dir):
    path = os.path.join(tmp_dir, 'test.dot')
    with open(path, 'w') as f:
        f.write('digraph G {\n')
        for line in lines:
            f.write(line + '\n')
        f.write('}\n')
    return path


def _load_json(tmp_dir):
    path = os.path.join(tmp_dir, 'out.json')
    with open(path) as f:
        return json.load(f)


# Test 1: Node IDs are remapped to 0..N-1
def test_node_ids_remapped_to_sequential():
    with tempfile.TemporaryDirectory() as tmp:
        dot = _write_dot([
            '"A" -> "B"',
            '"B" -> "C"',
            '"A" -> "C"',
        ], tmp)
        out = os.path.join(tmp, 'out.json')
        parse_and_enrich(dot, out, seed=1)
        data = _load_json(tmp)

        all_node_ids = set()
        for edge in data['edges']:
            all_node_ids.add(edge['source'])
            all_node_ids.add(edge['target'])

        assert all_node_ids == {0, 1, 2}, f"Expected node IDs {{0,1,2}}, got {all_node_ids}"
        assert data['metadata']['num_nodes'] == 3


# Test 2: All edge weights are in the range [1, 20]
def test_edge_weights_in_valid_range():
    with tempfile.TemporaryDirectory() as tmp:
        lines = [f'"N{i}" -> "N{i+1}"' for i in range(10)]
        dot = _write_dot(lines, tmp)
        out = os.path.join(tmp, 'out.json')
        parse_and_enrich(dot, out, seed=99)
        data = _load_json(tmp)

        for edge in data['edges']:
            w = edge['weight']
            assert 1 <= w <= 20, f"Weight {w} is outside [1, 20]"


# Test 3: Same seed produces identical weights (determinism)
def test_same_seed_produces_same_weights():
    with tempfile.TemporaryDirectory() as tmp:
        lines = ['"X" -> "Y"', '"Y" -> "Z"', '"Z" -> "X"']
        dot = _write_dot(lines, tmp)

        out1 = os.path.join(tmp, 'out1.json')
        out2 = os.path.join(tmp, 'out2.json')
        parse_and_enrich(dot, out1, seed=42)
        parse_and_enrich(dot, out2, seed=42)

        with open(out1) as f1, open(out2) as f2:
            d1, d2 = json.load(f1), json.load(f2)

        assert d1['edges'] == d2['edges'], "Same seed must produce identical edge weights"


# Test 4: Different seeds produce different weights (non-trivial check)
def test_different_seeds_produce_different_weights():
    with tempfile.TemporaryDirectory() as tmp:
        lines = [f'"N{i}" -> "N{i+1}"' for i in range(10)]
        dot = _write_dot(lines, tmp)

        out1 = os.path.join(tmp, 'out1.json')
        out2 = os.path.join(tmp, 'out2.json')
        parse_and_enrich(dot, out1, seed=1)
        parse_and_enrich(dot, out2, seed=2)

        with open(out1) as f1, open(out2) as f2:
            d1, d2 = json.load(f1), json.load(f2)

        weights1 = [e['weight'] for e in d1['edges']]
        weights2 = [e['weight'] for e in d2['edges']]
        assert weights1 != weights2, "Different seeds should produce different weights"


# Test 5: Metadata num_edges matches actual edge count
def test_metadata_num_edges_matches_actual():
    with tempfile.TemporaryDirectory() as tmp:
        lines = ['"A" -> "B"', '"B" -> "C"', '"C" -> "D"', '"D" -> "A"']
        dot = _write_dot(lines, tmp)
        out = os.path.join(tmp, 'out.json')
        parse_and_enrich(dot, out, seed=7)
        data = _load_json(tmp)

        assert data['metadata']['num_edges'] == len(data['edges']), \
            "metadata.num_edges must match actual edge list length"
