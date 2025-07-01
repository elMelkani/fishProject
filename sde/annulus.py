import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt

dtype = np.float64
dealias = 1
Nr = 64
Nphi = 128

# Parameters
rInner = 1.0
rOuter = 2.0

stop_sim_time = 0.05
timestep = 1e-3

# Bases and Domain
coords = d3.PolarCoordinates('phi', 'r')
dist = d3.Distributor(coords, dtype=dtype)
annulus = d3.AnnulusBasis(coords, shape = (Nphi, Nr), radii = (rInner, rOuter), dealias = dealias, dtype = dtype)
# edge = annulus.edge

T = dist.Field(name='T', bases = annulus)
Tder = dist.Field(name='Tder', bases = annulus)

# Problem setup
lap = lambda f: d3.operators.Laplacian(f, coords)
problem = d3.IVP([T, Tder])
problem.add_equation("dt(T) - Tder = 0")
problem.add_equation("dt(Tder) - lap(T) = 0")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = stop_sim_time

# Initial condition: Gaussian blob near inner boundary
theta, r = dist.local_grids(annulus)
T['g'] = np.exp(-((r - 1.2)**2 + (theta - np.pi)**2)/0.01)

t = 0
output_times = []

while solver.proceed:
    solver.step(timestep)
    t = solver.sim_time
    if solver.iteration % 10 == 0:
        print(f"Iteration {solver.iteration}, Time {t:.3f}")
    if t >= stop_sim_time:
        output_times.append(t)
        R, Theta = np.meshgrid(r[0], theta[:, 0], indexing='ij')  # Shape: (64, 128)
        fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(10, 10), constrained_layout=True)
        c = ax.pcolormesh(Theta, R, T['g'].T, shading='auto')
        plt.title(f"T at t={t:.2f}")
        plt.colorbar(c, ax=ax)
plt.show()
