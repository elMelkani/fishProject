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
T = 1.0
tStep = 2e-3

lamda = 1.0  # Toner Tu coefficient
zeta = 0.1  # Compressibility coefficient
v0 = 1.0  # Mean speed
alpha = 2.0 # Self-propulsion coefficient
KK = 2.0 # Shear viscosity coefficient

# Bases and Domain
coords = d3.PolarCoordinates('phi', 'r')
dist = d3.Distributor(coords, dtype=dtype)
annulus = d3.AnnulusBasis(coords, shape = (Nphi, Nr), radii = (rInner, rOuter), dealias = dealias, dtype = dtype)
rcoord = d3.Coordinate('r')
phi, r = dist.local_grids(annulus)

rHat = dist.VectorField(coords, bases = annulus.radial_basis)
thetaHat = dist.VectorField(coords, bases = annulus.radial_basis)
rHat['g'][0] = 0
rHat['g'][1] = 1
thetaHat['g'][0] = 1
thetaHat['g'][1] = 0

rho0 = dist.Field(name='rho0', bases = annulus)
delrho = dist.Field(name='delrho', bases = annulus)
vel0 = dist.VectorField(coords, name='vel0', bases = annulus)
delv = dist.VectorField(coords, name='delv', bases = annulus)
# tau1 = dist.VectorField(coords, name='tau1', bases = annulus.outer_edge)
# tau2 = dist.VectorField(coords, name='tau2', bases = annulus.outer_edge)
stau1 = dist.Field(name='stau1', bases = annulus.outer_edge)
stau2 = dist.Field(name='stau2', bases = annulus.inner_edge)

rho0['g'] = lamda*np.log(r/rInner)/zeta
vel0 = v0*thetaHat

lap = lambda f: d3.Laplacian(f, coords)
liftBasis = annulus.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

problem = d3.IVP([delrho, delv], namespace=locals())

# problem.add_equation("dt(delrho) + div(delrho*vel0) + lift(stau2, -2) + lift(stau1, -1) = -div(rho0*vel0) - div(rho0*delv)")
# problem.add_equation("dt(delrho) + div(delrho*vel0) + lift(stau1, -1) = -div(rho0*vel0) - div(rho0*delv)")
problem.add_equation("dt(delrho) + div(delrho*vel0) = -div(rho0*vel0) - div(rho0*delv)")
problem.add_equation("dt(delv) + 0*grad(delrho) - KK*lap(delv) = -0*grad(rho0) + KK*lap(vel0)")

# problem.add_equation("dt(delrho) + div(delrho*vel0) = 0")
# problem.add_equation("radial(delv(r=rInner)) = 0")
# problem.add_equation("radial(delv(r=rInner)) = 0")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = T

# Initial condition: Gaussian blob near inner boundary
delrho['g'] = 0.4*np.exp(-((r - 1.2)**2 + (phi - np.pi)**2)/0.01) + 0.6*np.exp(-((r - 1.8)**2 + (phi - np.pi/2)**2)/0.01)
delrho['g'] = delrho['g'] + 0.05*np.random.randn(*delrho['g'].shape)  # Add some noise
delv['g'] = 0.0*np.random.randn(*delv['g'].shape)

row = 3
col = 3
nAxes = row*col
counter = 0
delrhoList = []
delvList = []
tList = []
while solver.proceed:
    solver.step(tStep)
    t = solver.sim_time
    tCompare = T*counter/nAxes + tStep
    if t >= tCompare and t - tStep < tCompare:
        print(f"Iteration {solver.iteration}, Time {t:.4f}")
        delrhoList.append((delrho['g'].T).copy())
        delvList.append((delv['g'].T).copy())
        tList.append(t)
        counter +=1

R, Theta = np.meshgrid(r[0], phi[:, 0], indexing='ij')  # Shape: (64, 128)
fig, axes = plt.subplots(row, col, figsize=(12, 12), subplot_kw={'projection': 'polar'}, constrained_layout=True)
fig.suptitle(f"Density perturbation $\\delta \\rho$ in annulus at different times (T={T:.2f})", fontsize=16)
vmin = min(np.min(f) for f in delrhoList)
vmax = max(np.max(f) for f in delrhoList)
pcm_list = []
for i, ax in enumerate(axes.flatten()):
    pcm = ax.pcolormesh(Theta, R, delrhoList[i], shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
    pcm_list.append(pcm)
    ax.set_xticklabels([]) # hide theta labels
    ax.set_yticklabels([]) # hide r labels
    ax.set_xlabel(f"$\\delta \\rho$ (t={tList[i]:.2f})")

    delv_r, delv_phi = (delvList[i])[:,:,0], (delvList[i])[:,:,1]
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)

    U = delv_r * np.cos(Theta) - delv_phi * np.sin(Theta)  # x-component
    V = delv_r * np.sin(Theta) + delv_phi * np.cos(Theta)  # y-component

    # Plot vector field (use slicing if too dense)
    stride = (slice(None, None, 4), slice(None, None, 4))  # adjust to reduce arrow count

    q = ax.quiver(X[stride], Y[stride], U[stride], V[stride], scale=5000, color='black')

fig.colorbar(pcm_list[0], ax=axes, orientation='vertical', shrink=0.6)
plt.show()

# fig, axes = plt.subplots(row, col, figsize=(12, 12), subplot_kw={'projection': 'polar'}, constrained_layout=True)
# fig.suptitle(f"Density perturbation $\\delta \\rho$ in annulus at different times (T={T:.2f})", fontsize=16)
# vmin = min(np.min(f) for f in delrhoList)
# vmax = max(np.max(f) for f in delrhoList)
# pcm_list = []
# for i, ax in enumerate(axes.flatten()):
#     pcm = ax.pcolormesh(Theta, R, delrhoList[i], shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
#     pcm_list.append(pcm)
#     ax.set_xticklabels([]) # hide theta labels
#     ax.set_yticklabels([]) # hide r labels
#     ax.set_xlabel(f"$\\delta \\rho$ (t={tList[i]:.2f})")
# fig.colorbar(pcm_list[0], ax=axes, orientation='vertical', shrink=0.6)
# plt.show()