import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import matplotlib.colors as colors

# No kk dependent terms
# No boundary dynamics
# Only two boundary conditions: v_r zero at inner and outer radius

dtype = np.complex128
dealias = 1
Nr = 512
rInner = 2.0
rOuter = 4.0
tStep = 2e-4
T = 20000*tStep

sigma = 0.5 # Noise amplitude
lamda = 0.7  # Toner Tu coefficient
v1 = 5.0  # Compressibility coefficient
v0 = 1.0  # Mean speed
alpha = 2.0 # Self-propulsion coefficient
kk = 0.002 # Shear viscosity coefficient
rho0 = 5.0 # Mean density

modeNumber = 3
q = modeNumber*2*np.pi

# Bases and Domain
r = d3.Coordinate('r')
dist = d3.Distributor(r, dtype=dtype)
rBasis = d3.Chebyshev(r, size=Nr, bounds=(rInner,rOuter), dealias=dealias)
rCoord = dist.local_grids(rBasis)[0]

rho = dist.Field(name='rho', bases = rBasis)
vR = dist.Field(name='vR', bases = rBasis)
vPhi = dist.Field(name='vPhi', bases = rBasis)
nR = dist.Field(name='nR', bases = rBasis)
nPhi = dist.Field(name='nPhi', bases = rBasis)

reci = dist.Field(name='reci', bases = rBasis)
reci['g'] = 1/rCoord
logR = dist.Field(name='logR', bases = rBasis)
logR['g'] = np.log(rCoord/rInner)

tau1 = dist.Field(name='tau1')  # Tau field for r
tau2 = dist.Field(name='tau2')  # Tau field for n
tau3 = dist.Field(name='tau3')  # Tau field for n

dPhi = lambda A: 1j*q*A
dr = lambda A: d3.Differentiate(A, r)
laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A) + dr(dr(A))
laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A)
liftBasis = rBasis.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

problem = d3.IVP([rho, vR, vPhi, tau1, tau2, tau3], namespace=locals())

problem.add_equation("v1*dt(rho) + v1*v0*reci*dPhi(rho) + (v0*rho0*lamda)*vR*reci + v0*rho0*lamda*logR*(vR*reci + dr(vR) + reci*dPhi(vPhi)) + lift(tau2,-1) = 0")
problem.add_equation("dt(vR) + lamda*reci*dPhi(vR) - 2*lamda*reci*vPhi + (v1/rho0)*dr(rho) - kk*dr(dr(vR)) - kk*reci*dr(vR) + lift(tau1,-1) = nR")
problem.add_equation("dt(vPhi) + lamda*reci*dPhi(vPhi) + lamda*reci*vR + 2*alpha*vPhi + (v1/rho0)*reci*dPhi(rho) -kk*(laplac(vPhi) + 2*reci*reci*dPhi(vR)) + lift(tau3,-1)= -kk*reci*reci*v0 + nPhi")

S = 0.02
problem.add_equation("vR(r=rInner) = 0")
problem.add_equation("vPhi(r=rInner) = 0")
problem.add_equation("vR(r=rOuter) = 0")
# problem.add_equation("dt(rho(r=rOuter)) +v0*dPhi(rho)(r=rOuter) - v0*S*vR(r=rOuter) = 0")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = T

# Initial condition: Gaussian blob near inner boundary
rho['g'] = 0.09*np.random.randn(*rho['g'].shape)  # Add some noise
vR['g'] = 0.1*np.random.randn(*vR['g'].shape)
vPhi['g'] = 0.0*np.random.randn(*vPhi['g'].shape)  # Initialize delvTheta to zero

row = 3
col = 3
nAxes = row*col
counter = 0
delrhoList = []
delvRList = []
delvThetaList = []
tList = []

while solver.proceed:
    # Update the forcing term at each timestep
    nR['g'] = sigma*np.sqrt(tStep)*(np.random.randn(Nr)+1j*np.random.randn(Nr))
    nPhi['g'] = sigma*np.sqrt(tStep)*(np.random.randn(Nr)+1j*np.random.randn(Nr))

    solver.step(tStep)
    tList.append(solver.sim_time)
    delrhoList.append(rho['g'].copy())
    delvRList.append(vR['g'].copy())
    delvThetaList.append(vPhi['g'].copy())

delvRList = np.array(delvRList)  # Shape: (num_time_steps, num_x_points)
delrhoList = np.array(delrhoList)  # Shape: (num_time_steps, num_x_points)
delvThetaList = np.array(delvThetaList)


boolPlotComponents = True
if boolPlotComponents:
    labels = [r'$\delta \rho$', r'$\delta v_r$', r'$\delta v_\theta$']
    labelType = ['Re', 'Im']
    fieldList = [delrhoList, delvRList, delvThetaList]
    toSkip = 0
    stride = 10

    fig, axes = plt.subplots(2, 3, figsize = (18, 6), constrained_layout=True)
    for row, temp in enumerate(axes):
        for col, ax in enumerate(temp):
            field = fieldList[col][toSkip:].real if row == 0 else fieldList[col][toSkip:].imag
            c = ax.pcolormesh(rCoord, tList[toSkip:][::stride], field[::stride], norm=colors.CenteredNorm(), shading='auto', cmap='RdBu_r')  # Plot for n(x,t) #cmap='inferno' RdBu_r
            plt.colorbar(c, ax=ax)
            ax.set_ylabel('t')
            ax.set_xlabel(f'{labelType[row]} {labels[col]}')
    plt.show()

if not boolPlotComponents:
    row = 3
    col = 3
    nAxes = row*col
    Ntheta = 256
    theta_vals = np.linspace(0, 2*np.pi, Ntheta, endpoint=False)
    R, Theta = np.meshgrid(rCoord, theta_vals, indexing='ij')
    pcm_list = []
    delrhoPlotList = []
    delvRPlotList = []
    delvThetaPlotList = []
    tPlotList = []
    counter = 1
    for j, t in enumerate(tList):
        tCompare = T*counter/nAxes
        if t >= tCompare and t - tStep < tCompare:
            print(f"Time {t:.4f}")
            F = delrhoList[j][:, np.newaxis] * np.exp(1j * modeNumber * Theta)
            delrhoPlotList.append(F.real) # Use real part for visualization
            F = delvRList[j][:, np.newaxis] * np.exp(1j * modeNumber * Theta)
            delvRPlotList.append(F.real) # Use real part for visualization
            F = delvThetaList[j][:, np.newaxis] * np.exp(1j * modeNumber * Theta)
            delvThetaPlotList.append(F.real) # Use real part for visualization
            tPlotList.append(t)
            counter += 1

    fig, axes = plt.subplots(row, col, figsize=(12, 12), subplot_kw={'projection': 'polar'}, constrained_layout=True)
    fig.suptitle(f"Density perturbation $\\delta \\rho$ in annulus at different times (T={T:.2f})", fontsize=16)
    vmin = min(np.min(f) for f in delrhoPlotList)
    vmax = max(np.max(f) for f in delrhoPlotList)

    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)
    x_lin = np.linspace(-rOuter, rOuter, 500)
    y_lin = np.linspace(-rOuter, rOuter, 500)
    Xg, Yg = np.meshgrid(x_lin, y_lin)
    for i, ax in enumerate(axes.flatten()):
        print(f'axis {i}')
        vmin2 = min(np.min(f) for f in delrhoPlotList[i])
        vmax2 = max(np.max(f) for f in delrhoPlotList[i])
        # pcm = ax.pcolormesh(Theta, R, delrhoPlotList[i], norm=colors.CenteredNorm(), cmap='inferno')
        pcm = ax.pcolormesh(Theta, R, delrhoPlotList[i], cmap='RdBu_r', vmin =vmin, vmax=vmax)
        pcm_list.append(pcm)
        ax.set_xticklabels([]) # hide theta labels
        ax.set_yticklabels([]) # hide r labels
        ax.set_xlabel(f"$\\delta \\rho$ (t={tPlotList[i]:.4f})")

        delv_r, delv_theta = delvRPlotList[i], delvThetaPlotList[i] +0.0*np.ones_like(delvThetaPlotList[i])  # Add a small offset to avoid zero vectors
        speed = np.sqrt(delv_r**2 + delv_theta**2)
        if speed.max() > 0.1 and False:
            U = delv_r * np.cos(Theta) - delv_theta * np.sin(Theta)
            V = delv_r * np.sin(Theta) + delv_theta * np.cos(Theta)

            points = np.column_stack((X.flatten(), Y.flatten()))
            U_vals = U.flatten()
            V_vals = V.flatten()
            Ug = griddata(points, U_vals, (Xg, Yg), method='cubic', fill_value=0)
            Vg = griddata(points, V_vals, (Xg, Yg), method='cubic', fill_value=0)
            speed = np.sqrt(Ug**2 + Vg**2)

            Rgrid = np.sqrt(Xg**2 + Yg**2)
            mask = (Rgrid < rInner) | (Rgrid > rOuter)
            Ug[mask] = np.nan
            Vg[mask] = np.nan
            ax.streamplot(Xg, Yg, Ug, Vg, color='black', minlength=0.1, density=1.6, integration_direction='both')
            ax.set_aspect('equal')

    # fig.colorbar(pcm_list[0], ax=axes, orientation='vertical', shrink=0.6)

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