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

stop_sim_time = 0.01
timestep = 0.2e-3

# Bases and Domain
coords = d3.PolarCoordinates('phi', 'r')
dist = d3.Distributor(coords, dtype=dtype)
annulus = d3.DiskBasis(coords, shape = (Nphi, Nr), radius = rOuter, dealias = dealias, dtype = dtype)
rcoord = d3.Coordinate('r')

T = dist.Field(name='T', bases = annulus)
Tder = dist.Field(name='Tder', bases = annulus)
tau1 = dist.Field(name='tau1', bases = annulus.edge)

# Problem setup
lap = lambda f: d3.Laplacian(f, coords)
dr = lambda A: d3.Differentiate(A, coords['r']) # Define shorthands for operators
# dr = lambda A: d3.Differentiate(A, rcoord) # Define shorthands for operators
liftBasis = annulus.derivative_basis(2)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

print(coords)
print(coords['r'])
print(rcoord)

problem = d3.IVP([T, Tder, tau1], namespace=locals())
problem.add_equation("dt(T) - Tder = 0")
problem.add_equation("dt(Tder) - lap(T) + dr(T) + lift(tau1, -1) = 0")

problem.add_equation("T(r=rOuter) = 1")
# problem.add_equation("dr(T)(r=rInner) = 0")
# problem.add_equation("d3.Differentiate(T, coords['r'])(r=rInner) = 0")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = stop_sim_time

# Initial condition: Gaussian blob near inner boundary
phi, r = dist.local_grids(annulus)
T['g'] = 4*np.exp(-((r - 1.2)**2 + (phi - np.pi)**2)/0.01)
T['g'] = T['g'] + 0.5*np.random.randn(*T['g'].shape)  # Add some noise

t = 0
R, Theta = np.meshgrid(r[0], phi[:, 0], indexing='ij')  # Shape: (64, 128)

r = 3
c = 3
fig, axes = plt.subplots(r, c, figsize=(12, 12), subplot_kw={'projection': 'polar'}, constrained_layout=True)
nAxes = r*c
counter = 0
while solver.proceed:
    solver.step(timestep)
    t = solver.sim_time
    tCompare = stop_sim_time*counter/nAxes + timestep
    if t >= tCompare and t - timestep < tCompare:
        print(f"Iteration {solver.iteration}, Time {t:.4f}")

        ax = axes.flatten()[counter]
        c = ax.pcolormesh(Theta, R, T['g'].T, shading='auto')
        ax.set_xlabel(f"T at t={t:.2f}")
        plt.colorbar(c, ax=ax)
        counter +=1
plt.show()
