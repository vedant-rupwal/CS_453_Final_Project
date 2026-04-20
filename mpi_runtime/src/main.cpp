#include <mpi.h>
#include <iostream>
#include <fstream>
#include <string>
#include "json.hpp"
#include "algorithms.hpp"

using json = nlohmann::json;

std::string get_arg(int argc, char** argv, const std::string& flag, const std::string& default_val = "") {
    for (int i = 1; i < argc - 1; i++) {
        if (std::string(argv[i]) == flag) return std::string(argv[i + 1]);
    }
    return default_val;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    std::string graph_file = get_arg(argc, argv, "--graph");
    std::string part_file  = get_arg(argc, argv, "--part");
    std::string algo       = get_arg(argc, argv, "--algo", "leader");
    int source_node        = std::stoi(get_arg(argc, argv, "--source", "0"));
    int max_rounds         = std::stoi(get_arg(argc, argv, "--rounds", "200"));

    if (graph_file.empty() || part_file.empty()) {
        if (world_rank == 0)
            std::cerr << "Usage: mpiexec -n <ranks> ngs_mpi "
                         "--graph <file> --part <file> "
                         "[--algo leader|dijkstra] [--source <node>] [--rounds <n>]\n";
        MPI_Finalize();
        return 1;
    }

    std::ifstream pf(part_file);
    if (!pf.is_open()) {
        if (world_rank == 0) std::cerr << "[ERROR] Cannot open partition file: " << part_file << "\n";
        MPI_Finalize();
        return 1;
    }
    std::ifstream gf(graph_file);
    if (!gf.is_open()) {
        if (world_rank == 0) std::cerr << "[ERROR] Cannot open graph file: " << graph_file << "\n";
        MPI_Finalize();
        return 1;
    }

    json part_json, graph_json;
    pf >> part_json;
    gf >> graph_json;

    int part_ranks = part_json["metadata"]["num_ranks"].get<int>();
    if (part_ranks != world_size) {
        if (world_rank == 0)
            std::cerr << "[ERROR] Partition has " << part_ranks
                      << " ranks but MPI launched with " << world_size << "\n";
        MPI_Finalize();
        return 1;
    }

    std::cerr << "[RANK " << world_rank << "] Loading graph: " << graph_file
              << " | partition: " << part_file << "\n";

    std::unordered_map<int, int> node_owner;
    std::unordered_map<int, Node> local_nodes;

    for (const auto& [node_id_str, owner_rank] : part_json["ownership"].items()) {
        int n_id = std::stoi(node_id_str);
        int owner = owner_rank.get<int>();
        node_owner[n_id] = owner;
        if (owner == world_rank) {
            local_nodes[n_id] = {n_id, n_id, INF, false, {}};
        }
    }

    if (node_owner.find(source_node) == node_owner.end()) {
        if (world_rank == 0)
            std::cerr << "[ERROR] Source node " << source_node << " not found in graph\n";
        MPI_Finalize();
        return 1;
    }

    for (const auto& edge : graph_json["edges"]) {
        int u = edge["source"].get<int>();
        int v = edge["target"].get<int>();
        int w = edge.contains("weight") ? edge["weight"].get<int>() : 1;
        if (local_nodes.find(u) != local_nodes.end()) local_nodes[u].neighbors.push_back({v, w});
        if (local_nodes.find(v) != local_nodes.end()) local_nodes[v].neighbors.push_back({u, w});
    }

    std::cerr << "[RANK " << world_rank << "] Loaded " << local_nodes.size()
              << " local nodes, running algorithm: " << algo << "\n";

    if (algo == "leader") {
        run_floodmax(world_rank, world_size, local_nodes, node_owner, max_rounds);
    } else if (algo == "dijkstra") {
        run_dijkstra(world_rank, world_size, local_nodes, node_owner, source_node);
    } else {
        if (world_rank == 0) std::cerr << "[ERROR] Unknown algorithm: " << algo << "\n";
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}
