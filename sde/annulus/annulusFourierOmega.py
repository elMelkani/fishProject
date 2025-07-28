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
    rO, omega, seed = params
    np.random.seed(seed)

    rInner = 2000.0
    rOuter = rO
    sigma = 1.5 # Noise amplitude

    S = 1j*beta*q - gamma*q**2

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

    dPhi = lambda A: 1j*int(rOuter*q)*A
    dt = lambda A: -1j*omega*A
    dr = lambda A: d3.Differentiate(A, r)
    laplac = lambda A: reci*reci*dPhi(dPhi(A)) + reci*dr(A) + dr(dr(A)) #this is the scalar Laplacian
    liftBasis = rBasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)

    dicty = {**locals(), 'v0': v0, 'rho0': rho0, 'zeta': zeta, 'lamda': lamda, 'kk': kk, 'alpha': alpha, 'beta': beta, 'gamma': gamma} #combine local variables with some of the global ones
    problem = d3.LBVP([rho, vR, vPhi] + taus, namespace = dicty)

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

saveFile = True
if remoteBool:
    numRealizations = 60
    nProcesses = min(numRealizations, 30)
    saveFile = True
else: #mac
    numRealizations = 8
    nProcesses = min(numRealizations, 8)

q = 0.01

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

lamda = 0.7  # Toner Tu coefficient
zeta = 5.0  # Compressibility coefficient
v0 = 3.0  # Mean speed
alpha = 8.0 # Self-propulsion coefficient
kk = 0.0 #0.01 # Shear viscosity coefficient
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

    makeDispersionPlot = True
    makePowerPlot = False
    loadEnsemble = False
    saveEnsemble = False
    plotEnsemble = True

    newF = 'savesNoK'
    folder = os.path.join(REPO_PATH, f"sde/annulus/{newF}/")
    createFolder(folder) #makes folder only if it does not already exist
    createFolder(rf'{folder}ensemble/') #makes folder only if it does not already exist
    fileName = ""

    omValues = 80

    print(f"penetration depth is {1/(qy1*q*q):.2f}")
    print(f"Frequencies are {om1P*q + 1j*0*q*q:.4f} and {om1N*q + 1j*0*q*q:.4f}")
    omegas = np.linspace(0.0, 0.08, omValues)
    # omegas = np.array([0.07,0.08])
    if makeDispersionPlot:
        fig, ax = plt.subplots(constrained_layout = True, figsize = (8.0, 4.5))
        ax.set_title(rf"Spectral density plot: $q={q:.2f}$")
        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
    for outerRadius in [12000]:
    # for outerRadius in [100]:
        modeNumber = int(outerRadius*q) 
        params = (outerRadius,)
        means = np.zeros(len(omegas))
        for omIndex, omega in tqdm(enumerate(omegas), total=len(omegas)):
            actuallyCompute = False
            bigName = rf'{fileName}_q={q:.4f}_om={omega:.5f}_rOut={outerRadius}_rIn={2000}'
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
                if saveEnsemble:
                    pickle.dump(h_Ensemble, open(ensembleName,'wb'), protocol=4)
            correlationValue = np.mean(np.abs(h_Ensemble)**2, axis=0) # this is the physical quantity, averaged over the ensemble
            # correlationStd = np.std(np.abs(h_Ensemble)**2, axis=0) # this is the standard deviation; not sure what it means physically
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
                figEnsemble.savefig(f'{folder}ensembleFields{bigName}.png')
                plt.close(figEnsemble)
        if makeDispersionPlot:
            print(means)
            line1, = ax.plot(omegas, means, 'o-', label=rf"rOut={outerRadius}, n={modeNumber}")
            # ax.axvline(x = om1P*q, color = line1.get_color(), linestyle='--')
            # ax.axvline(x = om1N*q, color = line1.get_color(), linestyle='--')
    if not saveFile:
        plt.show()
    else:
        if makeDispersionPlot:
            print(f"Saving dispersion plot for q={q:.2f}")
            ax.axvline(x = om1P*q, color = 'black', linestyle=':')
            ax.axvline(x = om1N*q, color = 'black', linestyle=':')
            ax.legend()
            ax.set_yscale('log')
            fig.savefig(f'{folder}dispersionPlot{bigName}.png')
        else:
            print("No plot to save")