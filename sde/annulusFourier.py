import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt

dtype = np.complex128
dealias = 1
Nr = 512
rInner = 1.0
rOuter = 2.0
T = 8.0
tStep = 2e-3

lamda = 1.0  # Toner Tu coefficient
v1 = 1.1  # Compressibility coefficient
v0 = 1.0  # Mean speed
alpha = 2.0 # Self-propulsion coefficient
KK = 2.0 # Shear viscosity coefficient
rho0 = 5.0 # Mean density

modeNumber = 3
q = modeNumber*2*np.pi

# Bases and Domain
r = d3.Coordinate('r')
dist = d3.Distributor(r, dtype=dtype)
rBasis = d3.Chebyshev(r, size=Nr, bounds=(rInner,rOuter), dealias=dealias)


rho0 = dist.Field(name='rho0', bases = rBasis)
delrho = dist.Field(name='delrho', bases = rBasis)
delvR = dist.Field(name='delvR', bases = rBasis)
delvTheta = dist.Field(name='delvTheta', bases = rBasis)

reciprocal = dist.Field(name='vel0', bases = rBasis)

rCoord = dist.local_grids(rBasis)[0]
reciprocal['g'] = 1/rCoord

dtheta = lambda A: 1j*q*A
dr = lambda A: d3.Differentiate(A, r)
liftBasis = rBasis.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

problem = d3.IVP([delrho, delvR], namespace=locals())

problem.add_equation("v1*dt(delrho) + v1*v0*reciprocal*dtheta(delrho) + (v0*rho0*lamda)*delvR*reciprocal = 0")
problem.add_equation("dt(delvR) + lamda*reciprocal*dtheta(delvR) + (v1/rho0)*dr(delrho) = 0")

# problem.add_equation("dt(delrho) + div(delrho*vel0) = 0")
# problem.add_equation("radial(delv(r=rInner)) = 0")
# problem.add_equation("radial(delv(r=rInner)) = 0")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = T

# Initial condition: Gaussian blob near inner boundary
delrho['g'] = 0.05*np.random.randn(*delrho['g'].shape)  # Add some noise
delvR['g'] = 0.0*np.random.randn(*delvR['g'].shape)

row = 3
col = 3
nAxes = row*col
counter = 0
delrhoList = []
delvList = []
tList = []
# while solver.proceed:
#     solver.step(tStep)
#     t = solver.sim_time
#     tCompare = T*counter/nAxes + tStep
#     if t >= tCompare and t - tStep < tCompare:
#         print(f"Iteration {solver.iteration}, Time {t:.4f}")
#         delrhoList.append((delrho['g'].T).copy())
#         delvList.append((delvR['g'].T).copy())
#         tList.append(t)
#         counter +=1

while solver.proceed:
    # Update the forcing term at each timestep
    # f['g'] = noise(fieldArraySize, solver.sim_time)

    solver.step(tStep)
    tList.append(solver.sim_time)
    delrhoList.append(delrho['g'].copy())
    delvList.append(delvR['g'].copy())

delvList = np.array(delvList)  # Shape: (num_time_steps, num_x_points)
delrhoList = np.array(delrhoList)  # Shape: (num_time_steps, num_x_points)

#### Plot the results
toSkip = 0

boolPlotComponents = False
if boolPlotComponents:

    fig, axes = plt.subplots(1, 2, figsize = (18, 12), constrained_layout=True)
    c = axes[0].pcolormesh(rCoord, tList[toSkip:], delrhoList[toSkip:].real, shading='auto', cmap='inferno')  # Plot for r(x,t)
    plt.colorbar(c, ax=axes[0])
    axes[0].set_xlabel(r'$\delta \rho$')
    axes[0].set_ylabel('t')
    # axes[0].title(rf"Re $\delta \rho(q = {q:.4f}, y, t)$")

    c = axes[1].pcolormesh(rCoord, tList[toSkip:], delvList[toSkip:].real, shading='auto', cmap='inferno')  # Plot for n(x,t)
    plt.colorbar(c, ax=axes[1])
    # axes[1].colorbar(label=r"Re $\delta n(x,t)$")
    axes[1].set_xlabel(r'$\delta v_r$')
    axes[1].set_ylabel('t')
    # plt.title(rf"Re $\delta n(q = {q:.4f}, y, t)$")
    plt.show()

if not boolPlotComponents:
    row = 3
    col = 3
    nAxes = row*col
    Ntheta = 512
    theta_vals = np.linspace(0, 2*np.pi, Ntheta, endpoint=False)
    R, Theta = np.meshgrid(rCoord, theta_vals, indexing='ij')
    pcm_list = []
    func_list = []
    coutner = 0
    for j, t in enumerate(tList):
        tCompare = T*counter/nAxes + tStep
        if t >= tCompare and t - tStep < tCompare:
            print(f"Iteration {solver.iteration}, Time {t:.4f}")
            F = delrhoList[j][:, np.newaxis] * np.exp(1j * q * Theta)
            F = F.real  # Use real part for visualization
            func_list.append(F)
            counter += 1

    fig, axes = plt.subplots(row, col, figsize=(12, 12), subplot_kw={'projection': 'polar'}, constrained_layout=True)
    fig.suptitle(f"Density perturbation $\\delta \\rho$ in annulus at different times (T={T:.2f})", fontsize=16)
    vmin = min(np.min(f) for f in func_list)
    vmax = max(np.max(f) for f in func_list)

    for i, ax in enumerate(axes.flatten()):
        pcm = ax.pcolormesh(Theta, R, func_list[i], shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
        pcm_list.append(pcm)
        ax.set_xticklabels([]) # hide theta labels
        ax.set_yticklabels([]) # hide r labels
        ax.set_xlabel(f"$\\delta \\rho$ (t={tList[i]:.4f})")

#     delv_r, delv_phi = (delvList[i])[:,:,0], (delvList[i])[:,:,1]
#     X = R * np.cos(Theta)
#     Y = R * np.sin(Theta)

#     U = delv_r * np.cos(Theta) - delv_phi * np.sin(Theta)  # x-component
#     V = delv_r * np.sin(Theta) + delv_phi * np.cos(Theta)  # y-component

#     # Plot vector field (use slicing if too dense)
#     stride = (slice(None, None, 4), slice(None, None, 4))  # adjust to reduce arrow count

#     q = ax.quiver(X[stride], Y[stride], U[stride], V[stride], scale=5000, color='black')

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

#     delv_r, delv_phi = (delvList[i])[:,:,0], (delvList[i])[:,:,1]
#     X = R * np.cos(Theta)
#     Y = R * np.sin(Theta)

#     U = delv_r * np.cos(Theta) - delv_phi * np.sin(Theta)  # x-component
#     V = delv_r * np.sin(Theta) + delv_phi * np.cos(Theta)  # y-component

#     # Plot vector field (use slicing if too dense)
#     stride = (slice(None, None, 4), slice(None, None, 4))  # adjust to reduce arrow count

#     q = ax.quiver(X[stride], Y[stride], U[stride], V[stride], scale=5000, color='black')

# fig.colorbar(pcm_list[0], ax=axes, orientation='vertical', shrink=0.6)
# plt.show()