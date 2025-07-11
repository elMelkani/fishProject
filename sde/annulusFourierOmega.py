import numpy as np
import dedalus.public as d3
from multiprocessing import Pool
import matplotlib.pyplot as plt
import matplotlib.colors as colors

import init_phycalc
from fishTools.fileManagement import remoteBool

# import logging
# logger = logging.getLogger(__name__)
# logging.basicConfig(filename='example.log', encoding='utf-8', level=logging.DEBUG)

plt.rcParams['savefig.dpi'] = 300  #500 is nice

def eqn(lhs, rhs, tauIndices = [], tauLifts = []):
    string = ""
    for i, tau in enumerate(tauIndices):
        string += f" + lift(tau{tau}, {tauLifts[i]})"
    string += f" = {rhs}"
    string = lhs + string
    return string

def computeFields(params): #computes with new bc
    rO, omega, seed = params
    np.random.seed(seed)

    rInner = 3.0
    rOuter = rO

    sigma = 1.5 # Noise amplitude
    lamda = 0.7  # Toner Tu coefficient
    zeta = 5.0  # Compressibility coefficient
    v0 = 3.0  # Mean speed
    alpha = 8.0 # Self-propulsion coefficient
    kk = 0.01 # Shear viscosity coefficient
    rho0 = lamda*v0*v0/zeta # Mean density
    a = 1

    beta = 0.741
    gamma = 4.

    q = modeNumber*2*np.pi/rOuter
    S = 1j*beta*q - gamma*q**2 #TODO: Correc this.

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
    nBC = 4
    for i in range(1, nBC + 1):
        tau = dist.Field(name=f'tau{i}')
        taus.append(tau)

    dPhi = lambda A: 1j*modeNumber*2*np.pi*A
    dt = lambda A: -1j*omega*A
    dr = lambda A: d3.Differentiate(A, r)
    laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A) + dr(dr(A)) #this is the scalar Laplacian
    liftBasis = rBasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)

    problem = d3.LBVP([rho, vR, vPhi] + taus, namespace=locals())

    for eqn in eqns:
        problem.add_equation(eqn)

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
Nr = 512

saveFile = False
if remoteBool:
    numRealizations = 30
    nProcesses = min(numRealizations, 15)
    saveFile = True
else: #mac
    numRealizations = 8
    nProcesses = min(numRealizations, 8)

modeNumber = 20

eqns = []
bk_rho_LHS, bk_rho_RHS = "dt(rho) + v0*reci*dPhi(rho) + rho0*reci*vR + rho0*logR*(dr(vR) + reci*vR + reci*dPhi(vPhi))", "0"
bk_vR_LHS, bk_vR_RHS = "dt(vR) + lamda*v0*reci*(dPhi(vR) - 2*vPhi) + zeta*dr(rho) - kk*(laplac(vR) - reci**2*vR - 2*reci**2*dPhi(vPhi))", "nR"
bk_vPhi_LHS, bk_vPhi_RHS = "dt(vPhi) + lamda*v0*reci*(dPhi(vPhi) + vR) + 2*alpha*v0*v0*vPhi + zeta*reci*dPhi(rho) -kk*(laplac(vPhi) - reci**2*vPhi + 2*reci**2*dPhi(vR))", "-kk*v0*reci**2 + nPhi"
bc_vRAtOuter = "vR(r=rOuter) = 0"

eqns.append(eqn(bk_rho_LHS, bk_rho_RHS, [1], [-1]))
eqns.append(eqn(bk_vR_LHS, bk_vR_RHS, [2], [-1]))
eqns.append(eqn(bk_vPhi_LHS, bk_vPhi_RHS, [3, 4], [-1, -2]))

eqns.append("vR(r=rInner) = 0")
eqns.append("vPhi(r=rInner) = 0")
eqns.append("dt(rho(r=rOuter)) + (v0/rOuter)*dPhi(rho)(r=rOuter) - (S/zeta)*vR(r=rOuter) = 0")
eqns.append("vPhi(r=rOuter) = 0")

plotEnsemble = False
makeDispersionPlot = True

omValues = 4
if __name__ == "__main__":
    omegas = np.linspace(0.0, 28, omValues)
    if plotEnsemble:
        fig, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout=True)
        labels = [r'$\delta \rho$', r'$\delta v_r$', r'$\delta v_\theta$']
        labelType = ['Re', 'Im']
    elif makeDispersionPlot:
            fig, ax = plt.subplots(tight_layout=True, figsize=(8.0, 4.5))
            ax.set_title(rf"Dispersion plot: $n={modeNumber}$")
            ax.set_xlabel(r"$\omega$")
            ax.set_ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
            # ax.axvline(om1P*q, color='gray', linestyle='--')
            # ax.axvline(om1N*q, color='gray', linestyle='--')
    for outerRadius in [10, 40, 100, 200]:
        params = (outerRadius,)
        means = np.zeros(omValues)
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
            h_Ensemble = np.array([rg[-1] for rg in rho_gs])
            correlationValue = np.mean(np.abs(h_Ensemble)**2, axis=0) # this is the physical quantity, averaged over the ensemble
            # correlationStd = np.std(np.abs(h_Ensemble)**2, axis=0) # this is the standard deviation; not sure what it means physically
            means[omIndex] = correlationValue
            if plotEnsemble:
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
        if makeDispersionPlot:
            ax.plot(omegas, means, 'o-', label=rf"rOut={outerRadius}")
            ax.legend()
            ax.set_yscale('log')
    if not saveFile:
        plt.show()
    else:
        if plotEnsemble:
            plt.savefig('ensembleFields.png')
        elif makeDispersionPlot:
            plt.savefig('dispersionPlot.png')
        else:
            print("No plot to save")