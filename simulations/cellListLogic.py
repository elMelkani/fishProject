import numpy as np
from numba import njit, types, float32
from numba.typed import List

@njit
def minimum_image(dvec, Lx, Ly):
     # computes the right pointer.
    dvec[0] -= Lx * np.round(dvec[0] / Lx)
    # dvec[1] -= Ly * np.round(dvec[1] / Ly) # don't see stuff thru x axis
    return dvec

@njit
def build_cell_list(positions, Lx, Ly, r_cut):
    N = positions.shape[0]
    cell_size = r_cut
    n_cells_x = int(Lx // cell_size)
    n_cells_y = int(Ly // cell_size)

    # Avoid zero cells
    n_cells_x = max(n_cells_x, 1)
    n_cells_y = max(n_cells_y, 1)

    ix = np.empty(N, dtype=np.int32)
    iy = np.empty(N, dtype=np.int32)
    for i in range(N):
        ix[i] = int(positions[i, 0] / Lx * n_cells_x) % n_cells_x
        iy[i] = int(positions[i, 1] / Ly * n_cells_y) % n_cells_y

    max_particles_per_cell = 200
    cell_list = np.full((n_cells_x, n_cells_y, max_particles_per_cell), -1, dtype=np.int32)
    cell_counts = np.zeros((n_cells_x, n_cells_y), dtype=np.int32)

    for idx in range(N):
        i = ix[idx]
        j = iy[idx]
        # i, j = cell_indices[idx]
        count = cell_counts[i, j]
        if count < max_particles_per_cell:
            cell_list[i, j, count] = idx
            cell_counts[i, j] += 1
    return cell_list, cell_counts, n_cells_x, n_cells_y

def findNeighbours(positions, orients, Lx, Ly, rr, ro, ra, alpha):
    return _findNeighboursCore(positions, orients, Lx, Ly, rr, ro, ra, alpha)

@njit
def _findNeighboursCore(positions, orients, Lx, Ly, rr, ro, ra, alpha):
    N = positions.shape[0]
    rCut = 1.01*ra
    cell_list, cell_counts, n_cells_x, n_cells_y = build_cell_list(positions, Lx, Ly, rCut)

    neighbours = List()
    pointers = List()
    newDirections = np.zeros((N, 2), dtype=np.float32)
    for _ in range(N):
        neighbours.append(List.empty_list(types.int64))
        pointers.append(List.empty_list(float32[::1]))  # 1D float array for dvec

    for i in range(n_cells_x):
        for j in range(n_cells_y):
            for a in range(cell_counts[i, j]): #looping over a fish
                idx = cell_list[i, j, a]
                pos = positions[idx]

                att = np.zeros((1, 2), dtype=np.float32)
                ori = np.zeros((1, 2), dtype=np.float32)
                rep = np.zeros((1, 2), dtype=np.float32)
                repulsedFlag = False
                gotSomething = False

                dvec = np.array([0, -pos[1]], dtype=np.float32) # points towards the projection on x axis
                dist2 = dvec[0]**2 + dvec[1]**2
                yDis = pos[1]
                if yDis < 2*rr:
                    rep = rep + 2*np.array([1, 1], dtype=np.float32) #point along x axis
                    repulsedFlag = True
                elif yDis < 10:
                    ori = ori + np.array([10-yDis, 0], dtype=np.float32) + np.array([0, -0.5*yDis], dtype=np.float32) #point along x axis #point along x axis
                    gotSomething = True

                # dvec = np.array([0, Ly - pos[1]], dtype=np.float32) # points towards the projection on x axis
                # dist2 = dvec[0]**2 + dvec[1]**2
                # if dist2 < rr**2:
                #     rep = rep - dvec/np.sqrt(dist2) # get repelled from y = Ly
                #     repulsedFlag = True

                # now go over nbrs
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        ni = (i + di) % n_cells_x
                        nj = (j + dj) % n_cells_y
                        for b in range(cell_counts[ni, nj]): # looping over its nbr
                            jdx = cell_list[ni, nj, b]
                            if jdx == idx:
                                continue

                            dvec = positions[jdx] - pos # points to nbr
                            dvec = minimum_image(dvec, Lx, Ly) #accounts for PBC
                            dist2 = dvec[0]**2 + dvec[1]**2
                            if dist2 < rr**2: #if have repelling nbr we dont check for others
                                # if np.abs(angleBetween(dvec[0], dvec[1], orients[idx])) < alpha/2: #we can see nbr
                                # if canSee(dvec, orients[idx], alpha):
                                if True:
                                    neighbours[idx].append(jdx)
                                    pointers[idx].append(dvec)
                                    rep = rep - dvec/np.sqrt(dist2)
                                    repulsedFlag = True
                            elif not repulsedFlag: #not repelled
                                if dist2 < ra**2: #nbr detected within cutoff
                                    # if np.abs(angleBetween(dvec[0], dvec[1], orients[idx])) < alpha/2: #we can see nbr
                                    if canSee(dvec, orients[idx], alpha):
                                        neighbours[idx].append(jdx)
                                        pointers[idx].append(dvec)
                                        gotSomething = True
                                        if dist2 < ro**2:
                                            cos = np.cos(orients[jdx])
                                            sin = np.sin(orients[jdx])
                                            ori = ori + np.array([cos, sin], dtype=np.float32)
                                        else:
                                            att = att + dvec/np.sqrt(dist2)
                if repulsedFlag:
                    newDirections[idx] = rep
                    # print(f'Index {idx} repelled')
                elif gotSomething:
                    newDirections[idx] = att + ori
                    #Cousin's paper says we should take half of att plus ori, but the half factor doesn't make a difference since its only the direction that matters
                    # print(f'Index {idx} in att/ori')
                else:
                    cos = np.cos(orients[idx])
                    sin = np.sin(orients[idx])
                    newDirections[idx] = np.array([cos, sin], dtype=np.float32)
                    # print(f'Index {idx} in inertia')
    return neighbours, pointers, newDirections

@njit
def canSee(pointer, orientation, alpha):
    delta = np.arctan2(pointer[1], pointer[0]) - orientation
    delta = np.arctan2(np.sin(delta), np.cos(delta))    # Wrap to [-π, π]
    canSeeBool = np.abs(delta) < alpha/2
    return canSeeBool

@njit
def angleBetween(vx, vy, theta):
    angle_v = np.arctan2(vy, vx)
    delta = angle_v - theta
    delta = np.arctan2(np.sin(delta), np.cos(delta))    # Wrap to [-π, π]
    return delta
