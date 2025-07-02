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
timestep = 0.2e-3

# Bases and Domain
coords = d3.PolarCoordinates('phi', 'r')
dist = d3.Distributor(coords, dtype=dtype)
annulus = d3.AnnulusBasis(coords, shape = (Nphi, Nr), radii = (rInner, rOuter), dealias = dealias, dtype = dtype)
phi, r = dist.local_grids(annulus)

T = dist.Field(name='T', bases = annulus)
Tder = dist.Field(name='Tder', bases = annulus)
tau1 = dist.Field(name='tau1', bases = annulus.inner_edge)

# Problem setup
lap = lambda f: d3.Laplacian(f, coords)
liftBasis = annulus.derivative_basis(2)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

problem = d3.IVP([T, Tder, tau1], namespace=locals())
problem.add_equation("dt(T) - Tder = 0")
problem.add_equation("dt(Tder) - lap(T) + lift(tau1, -1) = 0")

problem.add_equation("T(r=rInner) = 1")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = stop_sim_time

# Initial condition: Gaussian blob near inner boundary

T['g'] = np.exp(-((r - 1.2)**2 + (phi - np.pi)**2)/0.01)

t = 0
output_times = []

while solver.proceed:
    solver.step(timestep)
    t = solver.sim_time
    if solver.iteration % 10 == 0:
        print(f"Iteration {solver.iteration}, Time {t:.3f}")
    if t >= stop_sim_time:
        output_times.append(t)
        R, Theta = np.meshgrid(r[0], phi[:, 0], indexing='ij')  # Shape: (64, 128)
        fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(10, 10), constrained_layout=True)
        c = ax.pcolormesh(Theta, R, T['g'].T, shading='auto')
        plt.title(f"T at t={t:.2f}")
        plt.colorbar(c, ax=ax)
plt.show()
