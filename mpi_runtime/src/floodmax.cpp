#include <mpi.h>
#include <iostream>
#include <algorithm>
#include <climits>
#include "algorithms.hpp"

void run_floodmax(int world_rank, int world_size, std::unordered_map<int, Node>& local_nodes,
                  std::unordered_map<int, int>& node_owner, int max_rounds) {
    std::cerr << "[RANK " << world_rank << "] FloodMax starting with "
              << local_nodes.size() << " owned nodes, max_rounds=" << max_rounds << "\n";

    double start_time = MPI_Wtime();
    int total_messages_sent = 0, total_bytes_sent = 0, rounds = 0;
    bool global_changed = true;

    while (global_changed && rounds < max_rounds) {
        rounds++;
        int local_changed = 0;
        std::vector<std::vector<int>> send_buffers(static_cast<size_t>(world_size));
        std::unordered_map<int, int> local_inbox;

        for (auto& [u, node] : local_nodes) {
            for (const auto& edge : node.neighbors) {
                int v = edge.target;
                int v_owner = node_owner[v];
                if (v_owner == world_rank) {
                    local_inbox[v] = std::max(local_inbox[v], node.leader_candidate);
                } else {
                    send_buffers[static_cast<size_t>(v_owner)].push_back(v);
                    send_buffers[static_cast<size_t>(v_owner)].push_back(node.leader_candidate);
                }
            }
        }

        std::vector<int> send_counts(static_cast<size_t>(world_size), 0);
        std::vector<int> recv_counts(static_cast<size_t>(world_size), 0);
        for (int i = 0; i < world_size; i++) {
            send_counts[static_cast<size_t>(i)] = static_cast<int>(send_buffers[static_cast<size_t>(i)].size());
        }

        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

        std::vector<std::vector<int>> recv_buffers(static_cast<size_t>(world_size));
        std::vector<MPI_Request> requests;

        for (int i = 0; i < world_size; i++) {
            if (i == world_rank || recv_counts[static_cast<size_t>(i)] == 0) continue;
            recv_buffers[static_cast<size_t>(i)].resize(static_cast<size_t>(recv_counts[static_cast<size_t>(i)]));
            requests.push_back(MPI_Request{});
            MPI_Irecv(recv_buffers[static_cast<size_t>(i)].data(), recv_counts[static_cast<size_t>(i)],
                      MPI_INT, i, 0, MPI_COMM_WORLD, &requests.back());
        }

        for (int i = 0; i < world_size; i++) {
            if (i == world_rank || send_counts[static_cast<size_t>(i)] == 0) continue;
            requests.push_back(MPI_Request{});
            MPI_Isend(send_buffers[static_cast<size_t>(i)].data(), send_counts[static_cast<size_t>(i)],
                      MPI_INT, i, 0, MPI_COMM_WORLD, &requests.back());
            total_messages_sent++;
            total_bytes_sent += send_counts[static_cast<size_t>(i)] * static_cast<int>(sizeof(int));
        }

        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);

        for (int i = 0; i < world_size; i++) {
            for (size_t j = 0; j < recv_buffers[static_cast<size_t>(i)].size(); j += 2) {
                int target_node = recv_buffers[static_cast<size_t>(i)][j];
                int candidate = recv_buffers[static_cast<size_t>(i)][j + 1];
                if (candidate > local_nodes[target_node].leader_candidate) {
                    local_nodes[target_node].leader_candidate = candidate;
                    local_changed = 1;
                }
            }
        }
        for (const auto& [target, candidate] : local_inbox) {
            if (candidate > local_nodes[target].leader_candidate) {
                local_nodes[target].leader_candidate = candidate;
                local_changed = 1;
            }
        }

        int any_changed = 0;
        MPI_Allreduce(&local_changed, &any_changed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        global_changed = (any_changed == 1);
    }

    double end_time = MPI_Wtime();

    int local_min = INT_MAX, local_max = -1;
    for (const auto& [u, node] : local_nodes) {
        local_min = std::min(local_min, node.leader_candidate);
        local_max = std::max(local_max, node.leader_candidate);
    }

    int global_max = -1, global_min = INT_MAX;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&local_min, &global_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    int total_msgs_global = 0, total_bytes_global = 0;
    MPI_Reduce(&total_messages_sent, &total_msgs_global, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_bytes_sent, &total_bytes_global, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    std::cerr << "[RANK " << world_rank << "] FloodMax complete after " << rounds << " rounds\n";

    if (world_rank == 0) {
        bool agreement = (global_max == global_min);
        std::cout << "\n=== FLOODMAX ELECTION COMPLETE ===" << std::endl;
        std::cout << "Leader ID: " << global_max << std::endl;
        std::cout << "Agreement: " << (agreement ? "ALL NODES AGREE" : "DISAGREEMENT DETECTED") << std::endl;
        std::cout << "Total Rounds: " << rounds
                  << " | Messages Sent: " << total_msgs_global
                  << " | Bytes Sent: " << total_bytes_global
                  << " | Runtime: " << (end_time - start_time) << "s" << std::endl;
    }
}
