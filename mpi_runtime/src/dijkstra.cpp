#include <mpi.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include "algorithms.hpp"

struct MinLoc {
    int dist;
    int rank;
};

void run_dijkstra(int world_rank, int world_size, std::unordered_map<int, Node>& local_nodes,
                  std::unordered_map<int, int>& node_owner, int source_node) {
    std::cerr << "[RANK " << world_rank << "] Dijkstra starting with "
              << local_nodes.size() << " owned nodes, source=" << source_node << "\n";

    double start_time = MPI_Wtime();
    int total_messages_sent = 0, total_bytes_sent = 0, iterations = 0;
    int total_nodes = static_cast<int>(node_owner.size());

    if (local_nodes.find(source_node) != local_nodes.end()) {
        local_nodes[source_node].distance = 0;
    }

    for (int i = 0; i < total_nodes; i++) {
        iterations++;

        int local_min_dist = INF;
        int local_min_node = -1;
        for (const auto& [u, node] : local_nodes) {
            if (!node.settled && node.distance < local_min_dist) {
                local_min_dist = node.distance;
                local_min_node = u;
            }
        }

        MinLoc local_min = {local_min_dist, world_rank};
        MinLoc global_min;
        MPI_Allreduce(&local_min, &global_min, 1, MPI_2INT, MPI_MINLOC, MPI_COMM_WORLD);

        if (global_min.dist == INF) break;

        int global_node_id = -1;
        if (world_rank == global_min.rank) {
            global_node_id = local_min_node;
            local_nodes[local_min_node].settled = true;
        }
        MPI_Bcast(&global_node_id, 1, MPI_INT, global_min.rank, MPI_COMM_WORLD);

        std::vector<std::vector<int>> send_buffers(static_cast<size_t>(world_size));
        if (world_rank == global_min.rank) {
            Node& u_node = local_nodes[global_node_id];
            for (const auto& edge : u_node.neighbors) {
                int v = edge.target;
                int new_dist = u_node.distance + edge.weight;
                int v_owner = node_owner[v];
                if (v_owner == world_rank) {
                    if (!local_nodes[v].settled && new_dist < local_nodes[v].distance)
                        local_nodes[v].distance = new_dist;
                } else {
                    send_buffers[static_cast<size_t>(v_owner)].push_back(v);
                    send_buffers[static_cast<size_t>(v_owner)].push_back(new_dist);
                }
            }
        }

        std::vector<int> send_counts(static_cast<size_t>(world_size), 0);
        std::vector<int> recv_counts(static_cast<size_t>(world_size), 0);
        for (int r = 0; r < world_size; r++) {
            send_counts[static_cast<size_t>(r)] = static_cast<int>(send_buffers[static_cast<size_t>(r)].size());
        }

        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

        std::vector<std::vector<int>> recv_buffers(static_cast<size_t>(world_size));
        std::vector<MPI_Request> requests;

        for (int r = 0; r < world_size; r++) {
            if (r == world_rank || recv_counts[static_cast<size_t>(r)] == 0) continue;
            recv_buffers[static_cast<size_t>(r)].resize(static_cast<size_t>(recv_counts[static_cast<size_t>(r)]));
            requests.push_back(MPI_Request{});
            MPI_Irecv(recv_buffers[static_cast<size_t>(r)].data(), recv_counts[static_cast<size_t>(r)],
                      MPI_INT, r, 0, MPI_COMM_WORLD, &requests.back());
        }

        for (int r = 0; r < world_size; r++) {
            if (r == world_rank || send_counts[static_cast<size_t>(r)] == 0) continue;
            requests.push_back(MPI_Request{});
            MPI_Isend(send_buffers[static_cast<size_t>(r)].data(), send_counts[static_cast<size_t>(r)],
                      MPI_INT, r, 0, MPI_COMM_WORLD, &requests.back());
            total_messages_sent++;
            total_bytes_sent += send_counts[static_cast<size_t>(r)] * static_cast<int>(sizeof(int));
        }

        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);

        for (int r = 0; r < world_size; r++) {
            for (size_t j = 0; j < recv_buffers[static_cast<size_t>(r)].size(); j += 2) {
                int target_node = recv_buffers[static_cast<size_t>(r)][j];
                int new_dist = recv_buffers[static_cast<size_t>(r)][j + 1];
                if (!local_nodes[target_node].settled && new_dist < local_nodes[target_node].distance)
                    local_nodes[target_node].distance = new_dist;
            }
        }
    }

    double end_time = MPI_Wtime();

    std::vector<int> local_dist_array(static_cast<size_t>(total_nodes), INF);
    for (const auto& [u, node] : local_nodes) {
        local_dist_array[static_cast<size_t>(u)] = node.distance;
    }
    std::vector<int> global_dist_array(static_cast<size_t>(total_nodes), INF);
    MPI_Reduce(local_dist_array.data(), global_dist_array.data(), total_nodes,
               MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);

    int total_msgs_global = 0, total_bytes_global = 0;
    MPI_Reduce(&total_messages_sent, &total_msgs_global, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_bytes_sent, &total_bytes_global, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    std::cerr << "[RANK " << world_rank << "] Dijkstra complete after " << iterations << " iterations\n";

    if (world_rank == 0) {
        std::cout << "\n=== DISTRIBUTED DIJKSTRA COMPLETE ===" << std::endl;
        std::cout << "Shortest distances from source node " << source_node << ":" << std::endl;
        for (int i = 0; i < total_nodes; i++) {
            if (global_dist_array[static_cast<size_t>(i)] == INF)
                std::cout << "  Node " << i << ": UNREACHABLE" << std::endl;
            else
                std::cout << "  Node " << i << ": " << global_dist_array[static_cast<size_t>(i)] << std::endl;
        }
        std::cout << "Total Nodes Settled: " << iterations
                  << " | Messages Sent: " << total_msgs_global
                  << " | Bytes Sent: " << total_bytes_global
                  << " | Runtime: " << (end_time - start_time) << "s" << std::endl;
    }
}
