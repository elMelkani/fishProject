import numpy as np
import dedalus.public as d3
from multiprocessing import Pool
import matplotlib.pyplot as plt
from pytest import param
from scipy.interpolate import griddata
import matplotlib.colors as colors

# No boundary dynamics
# Only two boundary conditions: v_r zero at inner and outer radius

def computeFields(params): #computes with new bc
    omega,seed = params
    np.random.seed(seed)

    rInner = 3.0
    rOuter = 20.0

    sigma = 1.0 # Noise amplitude
    lamda = 0.7  # Toner Tu coefficient
    zeta = 5.0  # Compressibility coefficient
    v0 = 1.0  # Mean speed
    alpha = 8.0 # Self-propulsion coefficient
    kk = 0.01 # Shear viscosity coefficient
    rho0 = lamda*v0*v0/zeta # Mean density
    a = 1

    q = modeNumber*2*np.pi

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
    for i in range(1, 5):
        tau = dist.Field(name=f'tau{i}')
        taus.append(tau)

    dPhi = lambda A: 1j*q*A
    dt = lambda A: -1j*omega*A
    dr = lambda A: d3.Differentiate(A, r)
    laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A) + dr(dr(A)) #this is the scalar Laplacian
    liftBasis = rBasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)

    problem = d3.LBVP([rho, vR, vPhi] + taus, namespace=locals())

    problem.add_equation("dt(rho) + v0*reci*dPhi(rho) + rho0*reci*vR + rho0*logR*(dr(vR) + reci*vR + reci*dPhi(vPhi)) + lift(tau2,-1) = 0")
    problem.add_equation("dt(vR) + lamda*v0*reci*(dPhi(vR) - 2*vPhi) + zeta*dr(rho) - kk*(laplac(vR) - reci**2*vR - 2*reci**2*dPhi(vPhi)) + lift(tau1,-1) = nR") #
    problem.add_equation("dt(vPhi) + lamda*v0*reci*(dPhi(vPhi) + vR) + 2*alpha*v0*v0*vPhi + zeta*reci*dPhi(rho) -kk*(laplac(vPhi) - reci**2*vPhi + 2*reci**2*dPhi(vR)) + lift(tau3,-1) + lift(tau4, -2) = -kk*v0*reci**2 + nPhi")

    S = 0.02
    problem.add_equation("vR(r=rInner) = 0")
    problem.add_equation("vPhi(r=rInner) = 0")
    problem.add_equation("vR(r=rOuter) = 0")
    problem.add_equation("vPhi(r=rOuter) = 0")

    nR['g'] = sigma*(np.random.randn(Nr)+1j*np.random.randn(Nr))
    nPhi['g'] = sigma*(np.random.randn(Nr)+1j*np.random.randn(Nr))
    solver = problem.build_solver()
    solver.solve()

    rho_g = rho.allgather_data('g')
    vR_g = vR.allgather_data('g')
    vPhi_g = vPhi.allgather_data('g')

    return rCoord, rho_g, vR_g, vPhi_g

dtype = np.complex128
dealias = 1
Nr = 256

modeNumber = 2

numRealizations = 8
nProcesses = min(numRealizations, 8)
params = ()

if __name__ == "__main__":
    omegas = [0.01]
    fig, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout=True)
    labels = [r'$\delta \rho$', r'$\delta v_r$', r'$\delta v_\theta$']
    labelType = ['Re', 'Im']
    for omIndex, omega in enumerate(omegas):
        actuallyCompute = False
        paramArray = [params]*numRealizations
        for i in range(numRealizations):
            paramArray[i] = paramArray[i] + (omega, i+1,) # append integers as the seed for pseudo random generators
        # Create a pool of processes
        with Pool(processes = nProcesses) as pool:
            results = pool.map(computeFields, paramArray) # Map the function to the array elements
        rCoords, rho_gs, vR_gs, vPhi_gs = zip(*results)
        rCoord = rCoords[0]
        fieldList = [rho_gs, vR_gs, vPhi_gs]
        for row, temp in enumerate(axes):
            for col, ax in enumerate(temp):
                field = fieldList[col]
                for i, f in enumerate(field):
                    if row == 1:
                        ax.plot(rCoord, f.imag, label=f's{i+1}', alpha = 0.3)
                    elif row == 0:
                        ax.plot(rCoord, f.real, label=f's{i+1}', alpha = 0.3)
                ax.set_xlabel('r')
                ax.set_ylabel(f'{labelType[row]} {labels[col]} ($q = 2\\pi\\times${modeNumber}, $\\omega =$ {omega:.2f})')
                # ax.legend()
    plt.show()