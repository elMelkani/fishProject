import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt

dtype = np.float64
dealias = 1
Nr = 64
Nphi = 128
rInner = 1.0
rOuter = 2.0
T = 4.0
tStep = 0.2e-2

lamda = 1.0  # Toner Tu coefficient
zeta = 0.1  # Compressibility coefficient
v0 = 1.0  # Mean speed

# Bases and Domain
coords = d3.PolarCoordinates('phi', 'r')
dist = d3.Distributor(coords, dtype=dtype)
annulus = d3.AnnulusBasis(coords, shape = (Nphi, Nr), radii = (rInner, rOuter), dealias = dealias, dtype = dtype)
rcoord = d3.Coordinate('r')
phi, r = dist.local_grids(annulus)

rHat = dist.VectorField(coords, bases = annulus.radial_basis)
rHat['g'][0] = 0
rHat['g'][1] = 1
thetaHat = dist.VectorField(coords, bases = annulus.radial_basis)
thetaHat['g'][0] = 1
thetaHat['g'][1] = 0

rho0 = dist.Field(name='rho0', bases = annulus)
delrho = dist.Field(name='delrho', bases = annulus)
vel0 = dist.VectorField(coords, name='vel0', bases = annulus)
delv = dist.VectorField(coords, name='delv', bases = annulus)
tau1 = dist.Field(name='tau1', bases = annulus.inner_edge)

rho0['g'] = lamda*np.log(r/rInner)/zeta
vel0 = v0*thetaHat
delv = 0*thetaHat
# Problem setup
lap = lambda f: d3.Laplacian(f, coords)
liftBasis = annulus.derivative_basis(2)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

problem = d3.IVP([delrho], namespace=locals())

problem.add_equation("dt(delrho) + div(delrho*vel0) = -div(rho0*vel0) - div(rho0*delv)")

# problem.add_equation("dt(delrho) + div(delrho*vel0) = 0")
# problem.add_equation("T(r=rOuter) = 1")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = T

# Initial condition: Gaussian blob near inner boundary
delrho['g'] = 0.4*np.exp(-((r - 1.2)**2 + (phi - np.pi)**2)/0.01) + 0.6*np.exp(-((r - 1.8)**2 + (phi - np.pi/2)**2)/0.01)
delrho['g'] = delrho['g'] + 0.05*np.random.randn(*delrho['g'].shape)  # Add some noise

row = 3
col = 3
nAxes = row*col
counter = 0
resultList = []
tList = []
while solver.proceed:
    solver.step(tStep)
    t = solver.sim_time
    tCompare = T*counter/nAxes + tStep
    if t >= tCompare and t - tStep < tCompare:
        print(f"Iteration {solver.iteration}, Time {t:.4f}")
        resultList.append((delrho['g'].T).copy())
        tList.append(t)
        counter +=1

print(resultList)
R, Theta = np.meshgrid(r[0], phi[:, 0], indexing='ij')  # Shape: (64, 128)
fig, axes = plt.subplots(row, col, figsize=(12, 12), subplot_kw={'projection': 'polar'}, constrained_layout=True)
fig.suptitle(f"Density perturbation $\\delta \\rho$ in annulus at different times (T={T:.2f})", fontsize=16)
vmin = min(np.min(f) for f in resultList)
vmax = max(np.max(f) for f in resultList)
pcm_list = []
for i, ax in enumerate(axes.flatten()):
    pcm = ax.pcolormesh(Theta, R, resultList[i], shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
    pcm_list.append(pcm)
    ax.set_xticklabels([]) # hide theta labels
    ax.set_yticklabels([]) # hide r labels
    ax.set_xlabel(f"$\\delta \\rho$ (t={tList[i]:.2f})")
fig.colorbar(pcm_list[0], ax=axes, orientation='vertical', shrink=0.6)
plt.show()