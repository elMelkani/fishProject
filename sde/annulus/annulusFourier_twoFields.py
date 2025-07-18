import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import matplotlib.colors as colors

# No boundary dynamics
# Only two boundary conditions: v_r zero at inner and outer radius
dtype = np.complex128
dealias = 1
Nr = 256
rInner = 3.0
rOuter = 20.0
tStep = 2e-3
steps = 8000
T = steps*tStep

sigma = 1.5 # Noise amplitude
lamda = 0.7  # Toner Tu coefficient
zeta = 5.0  # Compressibility coefficient
v0 = 1.0  # Mean speed
alpha = 8.0 # Self-propulsion coefficient
kk = 0.01 # Shear viscosity coefficient
rho0 = lamda*v0*v0/zeta # Mean density
a = 1

modeNumber = 10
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
logR['g'] = np.log(rCoord/a)

taus = []
for i in range(1, 3):
    tau = dist.Field(name=f'tau{i}')
    taus.append(tau)

dPhi = lambda A: 1j*q*A*reci
dr = lambda A: d3.Differentiate(A, r)
laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A) + dr(dr(A)) #this is the scalar Laplacian
# laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A) 
liftBasis = rBasis.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

problem = d3.IVP([rho, vR] + taus, namespace=locals())

problem.add_equation("dt(rho) + v0*reci*dPhi(rho) + rho0*reci*vR + rho0*logR*(dr(vR) + reci*vR) + lift(tau2,-1) = 0")
problem.add_equation("dt(vR) + lamda*v0*reci*(dPhi(vR)) + zeta*dr(rho) - kk*(laplac(vR) - reci**2*vR) + lift(tau1,-1) = nR") #
# problem.add_equation("dt(vPhi) = 0")

S = 0.02
boolGood = True
if boolGood:
    problem.add_equation("vR(r=rInner) = 0")
    # problem.add_equation("vPhi(r=rInner) = 0")
    problem.add_equation("vR(r=rOuter) = 0")
    # problem.add_equation("vPhi(r=rOuter) = 0")
else:
    problem.add_equation("vR(r=rInner) = 0")
    problem.add_equation("dr(rho)(r=rInner) = 0")
    problem.add_equation("dr(rho)(r=rOuter) = 0")
    problem.add_equation("vR(r=rOuter) = 0")

# problem.add_equation("dt(rho(r=rOuter)) +v0*dPhi(rho)(r=rOuter) - v0*S*vR(r=rOuter) = 0")

solver = problem.build_solver(d3.SBDF2)
solver.stop_sim_time = T

# Initial condition: Gaussian blob near inner boundary
mat = np.random.randn(*rho['g'].shape)
rCenter = (rInner + rOuter)/2
rho['g'] = 0.0*np.random.randn(*rho['g'].shape) + 0.1*np.exp(-(rCoord - rCenter)**2/0.1)  # Add some noise
vR['g'] = 0.0*np.random.randn(*vR['g'].shape)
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
    toPlot = 1000
    if steps > 5000:
        stride = steps//toPlot
    else:
        stride = 1

    fig, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout=True)
    for row, temp in enumerate(axes):
        for col, ax in enumerate(temp):
            field = fieldList[col][toSkip:].real if row == 0 else fieldList[col][toSkip:].imag
            c = ax.pcolormesh(rCoord, tList[toSkip:][::stride], field[::stride], norm=colors.CenteredNorm(), shading='auto', cmap='RdBu_r')  # Plot for n(x,t) #cmap='inferno' RdBu_r
            plt.colorbar(c, ax=ax)
            ax.set_ylabel('t')
            ax.set_xlabel(f'{labelType[row]} {labels[col]} ($q = 2\\pi\\times${modeNumber})')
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

    fig, axes = plt.subplots(row, col, figsize=(10, 10), subplot_kw={'projection': 'polar'}, constrained_layout=True)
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
        U = delv_r * np.cos(Theta) - delv_theta * np.sin(Theta)  # x-component
        V = delv_r * np.sin(Theta) + delv_theta * np.cos(Theta)  # y-component

        # Plot vector field (use slicing if too dense)
        stride = (slice(None, None, 8), slice(None, None, 8))  # adjust to reduce arrow count
        # q = ax.quiver(Theta[stride], R[stride], U[stride], V[stride], scale=0.4, color='black')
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

    fig.colorbar(pcm_list[0], ax=axes, orientation='vertical', shrink=0.6)

    plt.show()