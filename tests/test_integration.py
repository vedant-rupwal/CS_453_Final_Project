"""
Integration tests for the MPI binary (ngs_mpi).
These tests require the binary to be compiled first:
  cmake -S mpi_runtime -B mpi_runtime/build
  cmake --build mpi_runtime/build --config Release

Run with: pytest tests/test_integration.py -v
Tests are automatically skipped if the binary or mpiexec is not found.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

# Helpers: locate binary and MPI launcher
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

BINARY_CANDIDATES = [
    os.path.join(REPO_ROOT, 'mpi_runtime', 'build', 'Release', 'ngs_mpi.exe'),
    os.path.join(REPO_ROOT, 'mpi_runtime', 'build', 'Debug', 'ngs_mpi.exe'),
    os.path.join(REPO_ROOT, 'mpi_runtime', 'build', 'ngs_mpi'),
]

MPI_LAUNCHER_CANDIDATES = ['mpiexec', 'mpirun']


def _find_binary():
    for p in BINARY_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def _find_mpi_launcher():
    for name in MPI_LAUNCHER_CANDIDATES:
        if shutil.which(name):
            return name
    return None


BINARY = _find_binary()
MPI_LAUNCHER = _find_mpi_launcher()
SKIP_REASON = (
    f"MPI binary not found (checked {BINARY_CANDIDATES}) "
    f"or MPI launcher not found. Build the project first."
)
needs_binary = pytest.mark.skipif(
    BINARY is None or MPI_LAUNCHER is None,
    reason=SKIP_REASON,
)


def _run_mpi(tmp_dir, graph_data, part_data, n_ranks, algo, source=0, rounds=100):
    """Write temp files, run the binary, return (stdout, stderr, returncode)."""
    graph_path = os.path.join(tmp_dir, 'graph.json')
    part_path  = os.path.join(tmp_dir, 'part.json')
    with open(graph_path, 'w') as f:
        json.dump(graph_data, f)
    with open(part_path, 'w') as f:
        json.dump(part_data, f)

    cmd = [
        MPI_LAUNCHER, '-n', str(n_ranks),
        BINARY,
        '--graph', graph_path,
        '--part',  part_path,
        '--algo',  algo,
        '--source', str(source),
        '--rounds', str(rounds),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return result.stdout, result.stderr, result.returncode


# Fixtures

# Triangle: 0-1 (w=1), 1-2 (w=2), 0-2 (w=10)  (treated undirected by runtime)
# Expected leader: 2 (max node id)
# Expected Dijkstra from 0: {0:0, 1:1, 2:3}
TRIANGLE_GRAPH = {
    'metadata': {'num_nodes': 3, 'num_edges': 3, 'seed_used': 1},
    'edges': [
        {'source': 0, 'target': 1, 'weight': 1},
        {'source': 1, 'target': 2, 'weight': 2},
        {'source': 0, 'target': 2, 'weight': 10},
    ]
}

# 2-rank partition of 3 nodes: nodes 0,1 → rank 0; node 2 → rank 1
TRIANGLE_PART_2 = {
    'metadata': {'num_ranks': 2, 'partition_strategy': 'contiguous'},
    'ownership': {'0': 0, '1': 0, '2': 1},
    'ghost_nodes': {'0': [2], '1': [0, 1]}
}

# Line graph: 0-1 (w=5), 1-2 (w=3), 2-3 (w=2)  (treated undirected)
# Expected leader: 3 (max node id)
# Expected Dijkstra from 0: {0:0, 1:5, 2:8, 3:10}
LINE_GRAPH = {
    'metadata': {'num_nodes': 4, 'num_edges': 3, 'seed_used': 7},
    'edges': [
        {'source': 0, 'target': 1, 'weight': 5},
        {'source': 1, 'target': 2, 'weight': 3},
        {'source': 2, 'target': 3, 'weight': 2},
    ]
}

# 2-rank partition of 4 nodes: nodes 0,1 → rank 0; nodes 2,3 → rank 1
LINE_PART_2 = {
    'metadata': {'num_ranks': 2, 'partition_strategy': 'contiguous'},
    'ownership': {'0': 0, '1': 0, '2': 1, '3': 1},
    'ghost_nodes': {'0': [2], '1': [1]}
}


# Test 1: Leader election on triangle — leader must be 2, all nodes agree
@needs_binary
def test_leader_election_triangle():
    with tempfile.TemporaryDirectory() as tmp:
        stdout, stderr, rc = _run_mpi(tmp, TRIANGLE_GRAPH, TRIANGLE_PART_2, 2, 'leader')
        assert rc == 0, f"Binary exited with code {rc}.\nstderr:\n{stderr}"
        assert 'Leader ID: 2' in stdout, \
            f"Expected 'Leader ID: 2' in output.\nstdout:\n{stdout}"
        assert 'ALL NODES AGREE' in stdout, \
            f"Expected 'ALL NODES AGREE' in output.\nstdout:\n{stdout}"


# Test 2: Dijkstra on triangle — correct distances from node 0
@needs_binary
def test_dijkstra_distances_triangle():
    with tempfile.TemporaryDirectory() as tmp:
        stdout, stderr, rc = _run_mpi(tmp, TRIANGLE_GRAPH, TRIANGLE_PART_2, 2, 'dijkstra', source=0)
        assert rc == 0, f"Binary exited with code {rc}.\nstderr:\n{stderr}"

        expected = {0: 0, 1: 1, 2: 3}
        for node, dist in expected.items():
            pattern = rf'Node {node}: {dist}\b'
            assert re.search(pattern, stdout), \
                f"Expected 'Node {node}: {dist}' in output.\nstdout:\n{stdout}"


# Test 3: Leader election on line graph — leader must be 3, all nodes agree
@needs_binary
def test_leader_election_line_graph():
    with tempfile.TemporaryDirectory() as tmp:
        stdout, stderr, rc = _run_mpi(tmp, LINE_GRAPH, LINE_PART_2, 2, 'leader')
        assert rc == 0, f"Binary exited with code {rc}.\nstderr:\n{stderr}"
        assert 'Leader ID: 3' in stdout, \
            f"Expected 'Leader ID: 3' in output.\nstdout:\n{stdout}"
        assert 'ALL NODES AGREE' in stdout, \
            f"Expected 'ALL NODES AGREE' in output.\nstdout:\n{stdout}"


# Test 4: Dijkstra on line graph — correct distances from node 0
@needs_binary
def test_dijkstra_distances_line_graph():
    with tempfile.TemporaryDirectory() as tmp:
        stdout, stderr, rc = _run_mpi(tmp, LINE_GRAPH, LINE_PART_2, 2, 'dijkstra', source=0)
        assert rc == 0, f"Binary exited with code {rc}.\nstderr:\n{stderr}"

        expected = {0: 0, 1: 5, 2: 8, 3: 10}
        for node, dist in expected.items():
            pattern = rf'Node {node}: {dist}\b'
            assert re.search(pattern, stdout), \
                f"Expected 'Node {node}: {dist}' in output.\nstdout:\n{stdout}"


# Test 5: Rank/partition mismatch is rejected gracefully
@needs_binary
def test_rank_mismatch_exits_nonzero():
    with tempfile.TemporaryDirectory() as tmp:
        stdout, stderr, rc = _run_mpi(tmp, TRIANGLE_GRAPH, TRIANGLE_PART_2, 1, 'leader')
        assert rc != 0 or 'ERROR' in stderr, \
            "Binary should fail or report error when rank count mismatches partition"
