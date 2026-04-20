# CS 453 Final Project Report: Distributed Graph Algorithms with MPI

For build instructions, dependency installation, and step-by-step run commands see [README.md](README.md).

---

## 1. Project Overview

This project implements the full pipeline from graph generation to distributed algorithm execution:

1. **Graph generation** — NetGameSim (Scala) produces a `.dot` file representing a directed graph.
2. **Graph enrichment** — `tools/graph_export/enrich.py` converts the `.dot` file to a weighted JSON format with deterministic edge weights (seeded RNG).
3. **Graph partitioning** — `tools/partition/partition.py` assigns each node to exactly one MPI rank using contiguous block partitioning and records ghost nodes for cross-rank edges.
4. **MPI runtime** — A C++17 MPI program loads the graph and partition, then runs either FloodMax leader election or distributed Dijkstra shortest paths.
5. **Metrics** — Each algorithm reports total rounds/iterations, messages sent, bytes sent, and wall-clock runtime.

---

## 2. Graph Partitioning and Data Distribution

For optimal memory usage and distribution-based processing, no single process ever holds the full graph. The Python-based partitioner uses **contiguous block partitioning**: nodes 0 to ⌈N/P⌉−1 go to rank 0, the next block to rank 1, and so on.

### Ghost Nodes

When a rank owns node `u` that has an edge to node `v` on a different rank, `v` is recorded as a **ghost node** for rank `u`'s rank. Ghost nodes are not instantiated locally; their owner rank is looked up from the `ownership` map and all updates are sent via inter-rank messages.

### Message Format

Both algorithms exchange integer pairs `(node_id, value)` where `value` is either a leader candidate (FloodMax) or a tentative distance (Dijkstra). Messages are bundled per destination rank to avoid MPI buffer overflow and reduce the number of MPI calls.

### Partition Output Format

```json
{
  "metadata": { "num_ranks": 4, "partition_strategy": "contiguous" },
  "ownership": { "0": 0, "1": 0, ..., "22": 3 },
  "ghost_nodes": { "0": [8, 6], "1": [3, 5, 12, 19, 22], ... }
}
```

---

## 3. Algorithm Design

### 3.1 FloodMax Leader Election

FloodMax is a synchronous distributed algorithm that propagates the maximum node ID across the graph.

**Initialization:** Every node sets its `leader_candidate` to its own ID.

**Each round:**
1. Every local node sends its current `leader_candidate` to all neighbors.
   - Local neighbors: updated via an in-process map (`local_inbox`).
   - Remote neighbors: packed into per-rank send buffers; exchanged with `MPI_Irecv`/`MPI_Isend`/`MPI_Waitall`.
2. Each node updates its candidate to the maximum of all received values.
3. A global `MPI_Allreduce(MPI_MAX)` checks if any node changed. If no rank changed, the algorithm has converged.

**Termination:** After convergence (or `--rounds` maximum), all nodes hold the same `leader_candidate`, which equals the maximum node ID in the graph.

**Correctness guarantee:** On a connected graph, information travels at most `diameter` hops, so the algorithm converges in at most `diameter` rounds. The implementation verifies agreement by computing `MPI_Allreduce(MPI_MIN)` and `MPI_Allreduce(MPI_MAX)` on all final candidates; equality confirms full consensus.

**Correctness assumption:** Node IDs must be unique integers; the graph must be connected.

### 3.2 Distributed Dijkstra Shortest Paths

A parallel Dijkstra with **global minimum selection** per iteration.

**Initialization:** All distances are set to `INF = 999999`. The source node's distance is set to 0.

**Each iteration:**
1. Each rank finds its locally unsettled node with the smallest tentative distance.
2. `MPI_Allreduce(MPI_MINLOC)` selects the single globally best unsettled node.
3. If the global minimum is `INF`, all reachable nodes have been settled — early exit.
4. The owning rank marks the selected node settled and broadcasts its ID via `MPI_Bcast`.
5. The owner relaxes all outgoing edges:
   - Local neighbors: updated in place.
   - Remote neighbors: distance update `(node_id, new_dist)` sent to the owner rank.
6. Each rank applies received updates to its local nodes (only if the node is unsettled and the new distance is better).

**Termination:** After `total_nodes` iterations or when global minimum is `INF`.

**Correctness assumption:** All edge weights must be **positive**. The enrichment tool guarantees this by drawing weights uniformly from `[1, 20]`.

---

## 4. System Design and Code Quality

- **No global mutable state.** All graph topology and algorithm state is encapsulated in `Node` structs passed by reference.
- **Modern C++17 patterns.** Range-based `for` loops with structured bindings (`auto& [k, v]`) throughout; no manual index loops over containers.
- **Deadlock prevention via message bundling.** Per-rank send buffers aggregate all outbound messages before calling `MPI_Alltoall` (count exchange) followed by non-blocking `MPI_Irecv`/`MPI_Isend` pairs, synchronized with `MPI_Waitall`.
- **No hardcoded paths or values.** All inputs are passed via CLI flags; `--rounds` controls the FloodMax iteration cap; `--source` controls the Dijkstra source.
- **Input validation.** The runtime checks file existence, verifies that the partition's `num_ranks` matches `world_size`, and confirms the source node exists in the graph before any algorithm runs.

---

## 5. Experimental Results

### Setup

- Graph: 23 nodes, 24 edges, seed 42 (generated from `configs/base_graph.dot`)
- Treated as undirected by the runtime (both edge directions are added)

### Experiment 1: Baseline (4 MPI ranks)

```
python tools/partition/partition.py --input outputs/graph.json --output outputs/part.json --ranks 4
mpirun -n 4 ./mpi_runtime/build/ngs_mpi --graph outputs/graph.json --part outputs/part.json --algo leader
mpirun -n 4 ./mpi_runtime/build/ngs_mpi --graph outputs/graph.json --part outputs/part.json --algo dijkstra --source 0
```

| Algorithm | Rounds/Iters | Runtime (s) | Messages Sent | Bytes Sent |
|-----------|-------------|-------------|---------------|------------|
| FloodMax  | 12          | 0.0016      | 96            | 1152       |
| Dijkstra  | 23          | 0.0014      | 12            | 96         |

- Leader: node 22 (max ID), confirmed: ALL NODES AGREE
- Dijkstra source: node 0; all 23 nodes settled

### Experiment 2: Scaling (8 MPI ranks)

```
python tools/partition/partition.py --input outputs/graph.json --output outputs/part_8.json --ranks 8
mpirun -n 8 ./mpi_runtime/build/ngs_mpi --graph outputs/graph.json --part outputs/part_8.json --algo leader
mpirun -n 8 ./mpi_runtime/build/ngs_mpi --graph outputs/graph.json --part outputs/part_8.json --algo dijkstra --source 0
```

| Algorithm | Rounds/Iters | Runtime (s) | Messages Sent | Bytes Sent |
|-----------|-------------|-------------|---------------|------------|
| FloodMax  | 12          | 0.0025      | 224           | 2688       |
| Dijkstra  | 23          | 0.0052      | 25            | 200        |

- Leader: node 22, confirmed: ALL NODES AGREE
- Dijkstra distances identical to Experiment 1 (same graph, same source)

### Analysis

Doubling the rank count on this small 23-node graph produced **negative scaling**: Dijkstra runtime increased from 0.0014 s to 0.0052 s (3.7×), and FloodMax messages increased from 96 to 224. This is a textbook example of **communication overhead domination**. With only 2–3 nodes per rank, nearly every node becomes a boundary node, so the per-iteration `MPI_Allreduce` and `MPI_Bcast` latency dwarfs the trivial local computation. The algorithms are correct at both scales — only efficiency suffers. A larger graph (hundreds or thousands of nodes) would amortize the communication cost and yield positive scaling.
