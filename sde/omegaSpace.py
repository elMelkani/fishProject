#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
from multiprocessing import Pool
import pickle
import os

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from fishTools.fileManagement import createFolder, writeRowsToCSV, REPO_PATH, remoteBool
from fishTools.fitting import fitPowerLawLinear

def noise():
    return sigma*(np.random.randn(Ny)+1j*np.random.randn(Ny))

def computeBC(params): #computes with new bc
    #Simulation parameters
    ll,v1,K,D,v0,beta,gamma,S,q,Ly,omega,seed = params
    np.random.seed(seed)

    ycoord = d3.Coordinate('y')
    dist = d3.Distributor(ycoord, dtype=dtype)
    ybasis = d3.Chebyshev(ycoord, size=Ny, bounds=(-Ly,0), dealias=dealias)
    y = dist.local_grid(ybasis)

    r = dist.Field(name='r', bases=ybasis)
    n = dist.Field(name='n', bases=ybasis)
    f = dist.Field(name='f', bases=ybasis)
    tau1 = dist.Field(name='tau1')  
    tau2 = dist.Field(name='tau2')  
    tau3 = dist.Field(name='tau3')  
    tau4 = dist.Field(name='tau4')  

    dy = lambda A: d3.Differentiate(A, ycoord)
    liftBasis = ybasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)
    problem = d3.LBVP([r, n, tau1, tau2, tau3, tau4], namespace=locals())

    problem.add_equation("-1j*omega*r +1j*v0*q*r +v0*dy(n) +D*q*q*r -D*dy(dy(r)) + lift(tau2,-1) + lift(tau3,-2) = 0") #-2 also works for this one
    problem.add_equation("-1j*omega*n +1j*ll*q*n +v1*dy(r) +K*q*q*n -K*dy(dy(n)) + lift(tau1,-1) + lift(tau4,-2) = f") #-2 also works for this one
    # Boundary Conditions:
    problem.add_equation("-1j*omega*r(y=0) +1j*v0*q*r(y=0) - v0*S*n(y=0) = 0")
    problem.add_equation("dy(r)(y=0) = 0")
    problem.add_equation("r(y=-Ly) = 0")
    problem.add_equation("n(y=-Ly) = 0")

    f['g'] = noise()
    solver = problem.build_solver()
    solver.solve()

    rg = r.allgather_data('g')
    layerDiff = abs(rg[-1] - rg[-2])
    h = rg[-1]/S

    if plotEnsemble:
        y_plot = ybasis.global_grid(dist, scale=1).ravel()
        ng = n.allgather_data('g')
        rg = r.allgather_data('g')
        return y_plot, ng, rg
        y_plot = ybasis.global_grid(dist, scale=1).ravel()
        ng = n.allgather_data('g')
        rg = r.allgather_data('g')
        if dist.comm.rank == 0:
            plt.figure(constrained_layout=True, figsize=(12, 8))
            plt.plot(y_plot, ng.T.real, label = r"Re $\delta n(q, y, \omega)$")
            plt.plot(y_plot, ng.T.imag, ':', label = r"Im $\delta n(q, y, \omega)$")
            plt.plot(y_plot, rg.T.real, label = r"Re $\delta \rho(q, y, \omega)$")
            plt.plot(y_plot, rg.T.imag, ':', label = r"Im $\delta \rho(q, y, \omega)$")
            plt.legend()
            plt.title(rf"BVP in Fourier space with $q={q}$ and $\omega = {omega}$")
            plt.xlim(-Ly,0)
        plt.show()
    return (h, layerDiff)

def theoryCalcs():
    sqd = np.sqrt(4*v0*v1*beta**2 + (ll-v0)**2)

    om1P = (v0+ll+sqd)/2
    om1N = (v0+ll-sqd)/2

    gammaPart = 2*beta*gamma*v1*v0/sqd
    om2P = (1+beta**2)*((D-K)*sqd - (D+K)*(ll - v0))/(2*sqd) + gammaPart
    om2N = (1+beta**2)*((D-K)*sqd + (D+K)*(ll - v0))/(2*sqd) - gammaPart

    qy1 = 2*D*beta*(1+beta**2)/(ll - v0 + sqd) + gamma
    qy2 = 2*D*beta*(1+beta**2)/(ll - v0 - sqd) + gamma
    return om1P, om1N, om2P, om2N, qy1, qy2

#Dedalus global setup
dtype = np.complex128
Ny = 2**13 #number of Chebyshev modes
dealias = 1

saveFile = False
if remoteBool:
    numRealizations = 60
    nProcesses = min(numRealizations, 30)
    saveFile = True
else: #mac
    numRealizations = 16
    nProcesses = min(numRealizations, 8)
colors = plt.cm.viridis(np.linspace(0, 1, numRealizations))

newF = 'subs2'
folder = os.path.join(REPO_PATH, f"sde/saves/{newF}/")
createFolder(folder) #makes folder only if it does not already exist
createFolder(rf'{folder}ensemble/') #makes folder only if it does not already exist
fileName = ""
sigma = 1.0

# subs1
# ll = 0.8 #lambda_1
# v1 = 1.1
# K = 9.7
# D = 0.5
# v0 = 1.0
# beta = -0.2
# gamma = 4.

# subs2
ll = 0.997 #lambda_1
v1 = 1.1
K = 9.7
D = 0.5
v0 = 1.0
beta = 0.741
gamma = 4.

qs = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.1, 0.2])
qs = np.array([0.001])
omValues = 10 #130

compareMathematica = False
makeDispersionPlot = False
makePowerPlot = False
loadEnsemble = False
saveEnsemble = False
plotEnsemble = True

params = {
"sigma": sigma,
"ll": ll,
"v1": v1,
"K": K,
"D": D,
"v0": v0,
"beta": beta,
"gamma": gamma,
"qs": qs,
}
writeRowsToCSV(f"{folder}{fileName}params.csv", [params.keys(), params.values()])

if __name__ == "__main__":
    om1P, om1N, om2P, om2N, qy1, qy2 = theoryCalcs()
    powerMeans = np.zeros(len(qs))
    powerStds = np.zeros(len(qs))
    for qIndex, q in enumerate(qs):
        S = 1j*beta*q - gamma*q**2
        print(f"Penetration depth is {1/(qy1*q*q):.2f} and {1/(qy2*q*q):.2f}")
        print(f"Frequency at {(om1P*q):.4f} and {(om1N*q):.4f}")
        diff = abs(om1P - om1N)*q
        omegas = np.linspace(om1N*q - diff, om1P*q + diff, omValues)
        dOmega = omegas[1] - omegas[0]

        omegas = [0.01]

        if makeDispersionPlot:
            fig, ax = plt.subplots(tight_layout=True, figsize=(8.0, 4.5))
            ax.set_title(rf"Dispersion plot: $q={q}$ and theor. peaks at $\omega=${om1N*q:.4f} and {om1P*q:.4f}")
            ax.set_xlabel(r"$\omega$")
            ax.set_ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
            ax.axvline(om1P*q, color='gray', linestyle='--')
            ax.axvline(om1N*q, color='gray', linestyle='--')

        for lengthFactor in [13]:
            Ly = lengthFactor*max(1/(qy1*q*q), 1/(qy2*q*q))
            Ly = 50000
            params = (ll,v1,K,D,v0,beta,gamma,S,q,Ly,)
        
            means = np.zeros(omValues)
            stds = np.zeros(omValues)

            for omIndex, omega in enumerate(omegas):
                actuallyCompute = False
                if loadEnsemble:
                    try:
                        with open(rf'{folder}ensemble/{fileName}_ensemble_q={q:.4f}_om={omega:.5f}.pkl', "rb") as f:
                            h_Ensemble = pickle.load(f)
                    except FileNotFoundError:
                        print(f"File not found for q={q:.4f} and omega={omega:.5f}, will compute ensemble")
                        actuallyCompute = True
                        continue
                elif actuallyCompute or not loadEnsemble:
                    paramArray = [params]*numRealizations
                    for i in range(numRealizations):
                        paramArray[i] = paramArray[i] + (omega, i+1,) # append integers as the seed for pseudo random generators
                    # Create a pool of processes
                    with Pool(processes = nProcesses) as pool:
                        results = pool.map(computeBC, paramArray) # Map the function to the array elements
                    if plotEnsemble:
                        yCoords, ngs, rgs = zip(*results)
                        yCoord = yCoords[0]
                        fieldList = [ngs, rgs]
                        figEnsemble, axes = plt.subplots(2, 2, figsize = (15, 10), constrained_layout = True)
                        labels = [r'$\delta \rho$', r'$\delta v_y$']
                        labelType = ['Re', 'Im']
                        for row, temp in enumerate(axes):
                            for col, axis in enumerate(temp):
                                field = fieldList[col]
                                for i, f in enumerate(field):
                                    if row == 1:
                                        axis.plot(yCoord, f.T.imag, label=f's{i+1}', alpha = 0.3)
                                    elif row == 0:
                                        axis.plot(yCoord, f.T.real, label=f's{i+1}', alpha = 0.3)
                                axis.set_xlabel('y')
                                axis.set_ylabel(f'{labelType[row]} {labels[col]} ($q = ${q:.2f}, $\\omega =$ {omega:.2f})')
                                # axis.set_xlim(-Ly,0)
                        plt.show()
                    h_Ensemble, layerDiffs = zip(*results)
                    print(f"Difference bw the two layers is {np.max(layerDiffs):.2e}")
                    h_Ensemble = np.array(h_Ensemble)
                    if saveEnsemble:
                        pickle.dump(h_Ensemble, open(rf'{folder}ensemble/{fileName}_ensemble_q={q:.4f}_om={omega:.5f}.pkl','wb'), protocol=4)
                if plotEnsemble:
                    print('TODO: Plot ensemble')
                correlationValue = np.mean(np.abs(h_Ensemble)**2, axis=0) # this is the physical quantity, averaged over the ensemble
                correlationStd = np.std(np.abs(h_Ensemble)**2, axis=0) # this is the standard deviation; not sure what it means physically
                means[omIndex] = correlationValue
                stds[omIndex] = correlationStd
                powerMeans[qIndex] += dOmega*correlationValue # integrating to get the power spectrum
            if makeDispersionPlot:
                ax.plot(omegas, means, 'o-', label=rf"$\langle |h(q,\omega)|^2 \rangle$, L={lengthFactor}")
                if compareMathematica:
                    try:
                        data = np.loadtxt(f"{REPO_PATH}/analytics/data/subs2_data_q_{q:.4f}.csv", delimiter=",")
                        x_math, y_math = data[:, 0], data[:, 1]
                        factor = 1
                    # if q == 0.01:
                        # factor = 16
                    # elif q == 0.02:
                        # factor = 3
                    # else:
                        # factor = 1
                        ax.plot(x_math, factor*y_math, label='Mathematica prediction', linestyle='--')
                    except FileNotFoundError:
                        print(f"Mathematica data file not found for q={q:.4f}. Skipping comparison.")

                ax.set_yscale('log')
                ax.legend()
                plt.savefig(rf'{folder}{fileName}dispersionLog_q={q:.4f}.png', dpi=350)
                ax.set_yscale('linear')
                ax.fill_between(omegas, means - stds, means + stds, alpha=0.1, label=rf"±1 Std Dev, L={Ly}")
                ax.legend()
                plt.savefig(rf'{folder}{fileName}dispersion_q={q:.4f}.png', dpi=350)
                plt.close(fig)

    if makePowerPlot:
        fig, ax = plt.subplots(tight_layout=True, figsize=(8.0, 4.5))
        ax.set_title(r"Power spectrum")
        ax.set_xlabel(r"$q$")
        ax.set_ylabel(r"$ \int d \omega \, \langle |h(q,\omega)|^2 \rangle$")
        ax.plot(qs, powerMeans, 'o-', label='Power spectrum')

        coef, pow = fitPowerLawLinear(qs, powerMeans, power = None, fixedPower = False, coefPositive = True)
        ax.plot(qs, coef*qs**(pow), ':', label=f'Fit: {coef:.2e} $q^{{{pow:.2f}}}$', color='orange')

        if compareMathematica:
            try:
                data = np.loadtxt(f"{REPO_PATH}/analytics/data/subs2_power.csv", delimiter=",")
                ax.plot(data[:, 0], data[:, 1], label='Mathematica prediction', linestyle='--')
            except FileNotFoundError:
                pass
        ax.legend()
        ax.set_xscale('log')
        ax.set_yscale('log')
        plt.savefig(rf'{folder}{fileName}power.png', dpi=350)
        plt.close(fig)
        # plt.show()
