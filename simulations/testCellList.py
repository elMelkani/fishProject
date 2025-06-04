import numpy as np
from numba import njit, types
from numba.typed import List

# computes the shortest distance between two points in a periodic box of size L.
@njit
def minimum_image(dvec, L):
    for k in range(2):  # Loop over x and y
        if dvec[k] > 0.5 * L:
            dvec[k] -= L
        elif dvec[k] < -0.5 * L:
            dvec[k] += L
    return dvec

@njit
def build_cell_list(positions, L, r_cut):
    N = positions.shape[0]
    n_cells = int(L // r_cut)
    cell_size = L / n_cells

    cell_indices = np.floor(positions / cell_size).astype(np.int32) % n_cells

    max_particles_per_cell = 50
    cell_list = -np.ones((n_cells, n_cells, max_particles_per_cell), dtype=np.int32)
    cell_counts = np.zeros((n_cells, n_cells), dtype=np.int32)

    for idx in range(N):
        i, j = cell_indices[idx]
        count = cell_counts[i, j]
        if count < max_particles_per_cell:
            cell_list[i, j, count] = idx
            cell_counts[i, j] += 1

    return cell_list, cell_counts, cell_size, n_cells

def find_neighbors(positions, L, r_cut):
    return _find_neighbors_core(positions, L, r_cut)

@njit
def _find_neighbors_core(positions, L, r_cut):
    N = positions.shape[0]
    cell_list, cell_counts, cell_size, n_cells = build_cell_list(positions, L, r_cut)

    neighbors = List()
    for _ in range(N):
        neighbors.append(List.empty_list(types.int64))

    for i in range(n_cells):
        for j in range(n_cells):
            for a in range(cell_counts[i, j]):
                idx = cell_list[i, j, a]
                pos = positions[idx]

                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        ni = (i + di) % n_cells
                        nj = (j + dj) % n_cells

                        for b in range(cell_counts[ni, nj]):
                            jdx = cell_list[ni, nj, b]
                            if jdx == idx:
                                continue

                            dvec = pos - positions[jdx]
                            dvec = minimum_image(dvec, L)
                            dist2 = dvec[0]**2 + dvec[1]**2
                            if dist2 < r_cut**2:
                                neighbors[idx].append(jdx)

    return neighbors

# def cell_list_with_pbc(positions, L, r_cut):
#     N = len(positions)
    
#     # Step 1: Create grid
#     cell_size = r_cut
#     n_cells = int(L // cell_size)
#     if n_cells == 0:
#         raise ValueError("Box too small or cutoff too large.")
#     cell_size = L / n_cells  # Recalculate to match box

#     # Step 2: Assign particles to cells
#     cell_indices = (positions / cell_size).astype(int) % n_cells
#     cell_list = [[[] for _ in range(n_cells)] for _ in range(n_cells)]

#     for idx, (i, j) in enumerate(cell_indices):
#         cell_list[i][j].append(idx)

#     # Step 3: Neighbor search with PBC
#     neighbor_list = [[] for _ in range(N)]
    
#     for i in range(n_cells):
#         for j in range(n_cells):
#             # Loop through particles in this cell
#             for p_idx in cell_list[i][j]:
#                 p = positions[p_idx]

#                 # Check this cell and all adjacent cells (3x3 neighborhood)
#                 for di in [-1, 0, 1]:
#                     for dj in [-1, 0, 1]:
#                         ni = (i + di) % n_cells
#                         nj = (j + dj) % n_cells

#                         for q_idx in cell_list[ni][nj]:
#                             if q_idx == p_idx:
#                                 continue
#                             q = positions[q_idx]
                            
#                             # Apply minimum image convention
#                             delta = p - q
#                             delta -= L * np.round(delta / L)
#                             dist = np.linalg.norm(delta)
                            
#                             if dist < r_cut:
#                                 neighbor_list[p_idx].append(q_idx)
    
#     return neighbor_list

L = 1.0
r_cut = 0.05
N = 1000
positions = np.random.rand(N, 2) * L

neighbors = find_neighbors(positions, L, r_cut)
print(neighbors[0])  # List of neighbor indices for particle 0
