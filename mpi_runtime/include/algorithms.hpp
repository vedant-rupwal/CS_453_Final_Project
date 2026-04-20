#pragma once
#include <vector>
#include <unordered_map>

static constexpr int INF = 999999;

struct Edge {
    int target;
    int weight;
};

struct Node {
    int id;
    int leader_candidate;
    int distance;
    bool settled;
    std::vector<Edge> neighbors;
};

void run_floodmax(int world_rank, int world_size, std::unordered_map<int, Node>& local_nodes,
                  std::unordered_map<int, int>& node_owner, int max_rounds);
void run_dijkstra(int world_rank, int world_size, std::unordered_map<int, Node>& local_nodes,
                  std::unordered_map<int, int>& node_owner, int source_node);
