import numpy as np
import dedalus.public as d3
from multiprocessing import Pool
import matplotlib.pyplot as plt
import os
import pickle
from tqdm import tqdm

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from fishTools.fileManagement import remoteBool, REPO_PATH, createFolder
from fishTools.fitting import fitPowerLawLinear

# from dedalus.tools.config import config
# config['logging']['stdout_level'] = 'warning'
# config['logging']['filename'] = 'dedalus.log' 
# config['logging']['file_level'] = 'info'

plt.rcParams['savefig.dpi'] = 300  #500 is nice

def eqn(lhs, rhs, tauIndices = [], tauLifts = []):
    string = ""
    for i, tau in enumerate(tauIndices):
        string += f" + lift(tau{tau}, {tauLifts[i]})"
    string += f" = {rhs}"
    string = lhs + string
    return string

def computeFields(params): #computes with new bc
    rO, rInner, q, omega, seed = params
    np.random.seed(seed)

    rOuter = rO
    sigma = 1.5 # Noise amplitude

    S = 1j*beta*q - gamma*q**2

    r = d3.Coordinate('r')
    dist = d3.Distributor(r, dtype=dtype)
    rBasis = d3.Chebyshev(r, size=Nr, bounds=(rInner,rOuter), dealias=dealias)
    rCoord = dist.local_grids(rBasis)[0]

    rho = dist.Field(name='rho', bases = rBasis)
    vR = dist.Field(name='vR', bases = rBasis)
    # vPhi = dist.Field(name='vPhi', bases = rBasis)
    nR = dist.Field(name='nR', bases = rBasis)
    nPhi = dist.Field(name='nPhi', bases = rBasis)

    reci = dist.Field(name='reci', bases = rBasis)
    reci['g'] = 1/rCoord
    logR = dist.Field(name='logR', bases = rBasis)
    logR['g'] = np.log(rCoord/a)

    taus = []
    nBC = 2
    for i in range(1, nBC + 1):
        tau = dist.Field(name=f'tau{i}')
        taus.append(tau)

    dPhi = lambda A: 1j*int(rOuter*q)*A
    dt = lambda A: -1j*omega*A
    dr = lambda A: d3.Differentiate(A, r)
    laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A) + dr(dr(A)) #this is the scalar Laplacian
    liftBasis = rBasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)

    dicty = {**locals(), 'v0': v0, 'rho0': rho0, 'zeta': zeta, 'lamda': lamda, 'kk': kk, 'alpha': alpha, 'beta': beta, 'gamma': gamma} #combine local variables with some of the global ones
    problem = d3.LBVP([rho, vR] + taus, namespace = dicty)

    for eqn in eqns:
        problem.add_equation(eqn)

    nR['g'] = sigma*(np.random.randn(Nr)+1j*np.random.randn(Nr))
    nPhi['g'] = sigma*(np.random.randn(Nr)+1j*np.random.randn(Nr))
    solver = problem.build_solver()
    solver.solve()

    rho_g = rho.allgather_data('g')
    vR_g = vR.allgather_data('g')
    # vPhi_g = vPhi.allgather_data('g')
    vPhi = np.zeros_like(vR_g)  # Placeholder for vPhi, not computed in this function

    return rCoord, rho_g, vR_g, vPhi

dtype = np.complex128
dealias = 1
Nr = 1024 #512

saveFile = False
if remoteBool:
    numRealizations = 30
    nProcesses = min(numRealizations, 30)
    saveFile = True
else: #mac
    numRealizations = 8
    nProcesses = min(numRealizations, 8)

eqns = []
bk_rho_LHS, bk_rho_RHS = "dt(rho) + v0*reci*dPhi(rho) + rho0*reci*vR + rho0*logR*(dr(vR) + reci*vR)", "0"
bk_vR_LHS, bk_vR_RHS = "dt(vR) + lamda*v0*reci*dPhi(vR) + zeta*dr(rho) - kk*(laplac(vR) - reci**2*vR)", "nR"
bc_vRAtOuter = "vR(r=rOuter) = 0"

# eqns.append(eqn(bk_rho_LHS, bk_rho_RHS, [1], [-1]))
# eqns.append(eqn(bk_vR_LHS, bk_vR_RHS, [2], [-1]))

eqns.append(eqn(bk_rho_LHS, bk_rho_RHS, [], []))
eqns.append(eqn(bk_vR_LHS, bk_vR_RHS, [1, 2], [-1, -2]))

eqns.append("vR(r=rInner) = 0")
# eqns.append("dr(rho)(r=rInner) = 0")
eqns.append("dt(rho(r=rOuter)) + (v0/rOuter)*dPhi(rho)(r=rOuter) - (S/zeta)*vR(r=rOuter) = 0")

lamda = 0.7  # Toner Tu coefficient
zeta = 5.0  # Compressibility coefficient
v0 = 3.0  # Mean speed
alpha = 8.0 # Self-propulsion coefficient
kk = 0.01 # Shear viscosity coefficient
rho0 = lamda*v0*v0/zeta # Mean density
a = 1

beta = 0.741
gamma = 4.

v1 = lamda*v0
sqd = np.sqrt(4*v0*v1*beta**2 + (lamda*v0-v0)**2)

om1P = (v0+lamda*v0+sqd)/2
om1N = (v0+lamda*v0-sqd)/2

qy1 = 0 + gamma

if __name__ == "__main__":

    makeDispersionPlot = False
    makePowerPlot = False
    loadEnsemble = False
    saveEnsemble = False
    plotEnsemble = True

    newF = 'savesTwoFull'
    folder = os.path.join(REPO_PATH, f"sde/annulus/{newF}/")
    createFolder(folder) #makes folder only if it does not already exist
    createFolder(rf'{folder}ensemble/') #makes folder only if it does not already exist
    fileName = ""

    # qs = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.1, 0.2])
    qs = np.array([0.003])
    omValues = 80
    rInner = 2000.0

    for eqn in eqns:
        print(eqn)

    powerMeans = np.zeros(len(qs))
    powerStds = np.zeros(len(qs))
    for qIndex, q in enumerate(qs):
        print(f"penetration depth is {1/(qy1*q*q):.2f}")
        print(f"Frequencies are {om1P*q + 1j*0*q*q:.4f} and {om1N*q + 1j*0*q*q:.4f}")

        # omegas = np.linspace(0.0, 2*np.max([om1P*q, om1N*q]), omValues)
        omegas = np.array([0.01])
        if len(omegas) == 1:
            dOmega = 0
        else:
            dOmega = omegas[1] - omegas[0]
        if makeDispersionPlot:
            fig, ax = plt.subplots(constrained_layout = True, figsize = (8.0, 4.5))
            ax.set_title(rf"Spectral density plot: $q={q:.2f}$")
            ax.set_xlabel(r"$\omega$")
            ax.set_ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
            ax.axvline(x = om1P*q, color = 'black', linestyle=':')
            ax.axvline(x = om1N*q, color = 'black', linestyle=':')
        for outerRadius in [8000]:
        # for outerRadius in [100]:
            modeNumber = int(outerRadius*q) 
            params = (outerRadius, rInner, q)
            means = np.zeros(len(omegas))
            for omIndex, omega in tqdm(enumerate(omegas), total=len(omegas)):
                actuallyCompute = False
                bigName = rf'{fileName}_q={q:.4f}_om={omega:.5f}_rOut={outerRadius}_rIn={rInner}'
                ensembleName = rf'{folder}ensemble/{bigName}.pkl'
                if plotEnsemble:
                    figEnsemble, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout = True)
                    labels = [r'$\delta \rho$', r'$\delta v_r$', r'$\delta v_\theta$']
                    labelType = ['Re', 'Im']
                if loadEnsemble:
                    try:
                        with open(ensembleName, "rb") as f:
                            h_Ensemble = pickle.load(f)
                    except FileNotFoundError:
                        print(f"File not found for q={q:.4f} and omega={omega:.5f}, will compute ensemble")
                        # actuallyCompute = True
                        continue
                elif actuallyCompute or not loadEnsemble:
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
                    S = 1j*beta*q - gamma*q**2
                    h_Ensemble = h_Ensemble*zeta/S
                    if saveEnsemble:
                        pickle.dump(h_Ensemble, open(ensembleName,'wb'), protocol=4)
                correlationValue = np.mean(np.abs(h_Ensemble)**2, axis=0) # this is the physical quantity, averaged over the ensemble
                # correlationStd = np.std(np.abs(h_Ensemble)**2, axis=0) # this is the standard deviation; not sure what it means physically
                powerMeans[qIndex] += dOmega*correlationValue # integrating to get the power spectrum
                means[omIndex] = correlationValue
                if plotEnsemble:
                    for row, temp in enumerate(axes):
                        for col, axis in enumerate(temp):
                            field = fieldList[col]
                            for i, f in enumerate(field):
                                if row == 1:
                                    axis.plot(rCoord, f.imag, label=f's{i+1}', alpha = 0.3)
                                elif row == 0:
                                    axis.plot(rCoord, f.real, label=f's{i+1}', alpha = 0.3)
                            axis.set_xlabel('r')
                            axis.set_ylabel(f'{labelType[row]} {labels[col]} ($q = ${q:.2f}, $\\omega =$ {omega:.2f})')
                            # ax.legend()
                    if saveFile:
                        figEnsemble.savefig(f'{folder}ensembleFields{bigName}.png')
                        plt.close(figEnsemble)
                    else:
                        print(f"Showing ensemble fields for q={q:.2f} and omega={omega:.2f}")
                        plt.show()
            if makeDispersionPlot:
                line1, = ax.plot(omegas, means, 'o-', label=rf"rOut={outerRadius}, n={modeNumber}")
                # ax.axvline(x = om1P*q, color = line1.get_color(), linestyle='--')
        if makeDispersionPlot:
            if not saveFile:
                fig.show()
            else:
                print(f"Saving dispersion plot for q={q:.2f}")
                ax.legend()
                ax.set_yscale('log')
                fig.savefig(f'{folder}dispersionPlot{bigName}.png')
                plt.close(fig)
    if makePowerPlot:
        fig, ax = plt.subplots(tight_layout=True, figsize=(8.0, 4.5))
        ax.set_title(r"Power spectrum")
        ax.set_xlabel(r"$q$")
        ax.set_ylabel(r"$ \int d \omega \, \langle |h(q,\omega)|^2 \rangle$")
        ax.plot(qs, powerMeans, 'o-', label='Power spectrum')

        coef, pow = fitPowerLawLinear(qs, powerMeans, power = None, fixedPower = False, coefPositive = True)
        ax.plot(qs, coef*qs**(pow), ':', label=f'Fit: {coef:.2e} $q^{{{pow:.2f}}}$', color='orange')

        ax.legend()
        ax.set_xscale('log')
        ax.set_yscale('log')
        plt.savefig(rf'{folder}{fileName}power.png', dpi=350)
        plt.close(fig)