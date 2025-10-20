#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import dedalus.public as d3
import os
import matplotlib.pyplot as plt
from multiprocessing import Pool
import pickle
from tqdm import tqdm

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from fishTools.fileManagement import remoteBool, REPO_PATH, createFolder

def computeFields(params): #computes with new bc
    q, Ly, omega, seed = params
    np.random.seed(seed)

    ycoord = d3.Coordinate('y')
    dist = d3.Distributor(ycoord, dtype=dtype)
    ybasis = d3.Chebyshev(ycoord, size=Ny, bounds=(-Ly,0), dealias=dealias)
    y = dist.local_grid(ybasis)

    noise = dist.Field(name='noise', bases = ybasis)
    r = dist.Field(name='r', bases=ybasis)
    n = dist.Field(name='n', bases=ybasis)
    f = dist.Field(name='f', bases=ybasis)

    tau1 = dist.Field(name='tau1')
    tau2 = dist.Field(name='tau2')
    tau3 = dist.Field(name='tau3')
    tau4 = dist.Field(name='tau4')

    dx = lambda A: 1j*q*A
    dt = lambda A: -1j*omega*A
    dy = lambda A: d3.Differentiate(A, ycoord)

    liftBasis = ybasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)

    rY = dy(r) + lift(tau1, -1) # First-order reduction
    nY = dy(n) + lift(tau2, -1)
    nYY = dy(nY) + lift(tau3, -1)
    rYY = dy(rY) + lift(tau4, -1)

    dicty = {**locals(), 'sigma':sigma, 'll': ll, 'v0': v0, 'v1': v1, 'kk': kk, 'dd': dd, 'aa': aa, 'bb': bb} #combine local variables with some of the global ones
    problem = d3.LBVP([r, n, tau1, tau2, tau3, tau4], namespace = dicty)

    problem.add_equation("dt(r) + v0*dx(r) + v0*nY - dd*dx(dx(r)) - dd*rYY= 0") 
    problem.add_equation("dt(n) + ll*dx(n) + v1*rY - kk*dx(dx(n)) - kk*nYY = noise")

    problem.add_equation("r(y=-Ly) = 0")
    problem.add_equation("n(y=-Ly) = 0")
    problem.add_equation("(v0*q - omega)*(r(y=0) - bb*n(y=0)) - aa*v0*q*n(y=0) = 0")
    problem.add_equation("dy(r)(y=0) = 0")

    tStep = 2e-3 # effective time step for noise
    noise['g'] = sigma*np.sqrt(tStep)*(np.random.randn(Ny)+1j*np.random.randn(Ny))
    solver = problem.build_solver()
    solver.solve()

    r_g = r.allgather_data('g')
    n_g = n.allgather_data('g')

    return y, r_g, n_g

def theoryCalcs():
    # sqd = np.sqrt(4*v0*v1*beta**2 + (ll-v0)**2)

    # om1P = (v0+ll+sqd)/2
    # om1N = (v0+ll-sqd)/2

    # gammaPart = 2*beta*gamma*v1*v0/sqd
    # om2P = (1+beta**2)*((D-K)*sqd - (D+K)*(ll - v0))/(2*sqd) + gammaPart
    # om2N = (1+beta**2)*((D-K)*sqd + (D+K)*(ll - v0))/(2*sqd) - gammaPart

    # qy1 = 2*D*beta*(1+beta**2)/(ll - v0 + sqd) + gamma
    # qy2 = 2*D*beta*(1+beta**2)/(ll - v0 - sqd) + gamma
    # return om1P, om1N, om2P, om2N, qy1, qy2
    pass

saveFile = False
if remoteBool:
    numRealizations = 80
    nProcesses = min(numRealizations, 20)
    saveFile = True
else: #mac
    numRealizations = 8
    nProcesses = min(numRealizations, 8)

# Dedalus settings
dtype = np.complex128
Ny = 2048
dealias = 1 #Since this is a linear problem

#Simulation parameters
sigma = 0.1
v0 = 1.0
ll = 0.8 #lambda_1
v1 = 1.1
kk = 9.7
dd = 0.5

bb = 2
aa = -0.1

q = 0.03
omega = 0.5

# om1P, om1N, om2P, om2N, qy1, qy2 = theoryCalcs()

# print(f"penetration depth is {1/(qy1*q*q):.2f} and {1/(qy2*q*q):.2f}")
# print(f"Frequencies are {om1P*q + 1j*om2P*q*q:.4f} and {om1N*q + 1j*om2N*q*q:.4f}")

boolPowerMode = False
if __name__ == "__main__":

    if boolPowerMode:
        makeDispersionPlot = False
        makePowerPlot = True
        loadEnsemble = True
        saveEnsemble = False
        plotEnsemble = False
    else: # data making mode
        makeDispersionPlot = True
        makePowerPlot = False
        loadEnsemble = False
        saveEnsemble = True
        plotEnsemble = True

    newF = 'try'
    folder = os.path.join(REPO_PATH, f"sde/newBC/{newF}/")
    createFolder(folder) #makes folder only if it does not already exist
    createFolder(rf'{folder}ensemble/') #makes folder only if it does not already exist
    fileName = ""

    qs = np.array([0.001])
    omValues = 50

    powerMeans = np.zeros(len(qs))
    powerStds = np.zeros(len(qs))
    for qIndex, q in enumerate(qs):

        # omegas = np.linspace(np.min([om1P*q, om1N*q]), 1.3*np.max([om1P*q, om1N*q]), omValues)
        omegas = np.array([0.01])
        if len(omegas) == 1:
            dOmega = 0
        else:
            dOmega = omegas[1] - omegas[0]
        if makeDispersionPlot:
            fig, ax = plt.subplots(constrained_layout = True, figsize = (8.0, 4.5))
            ax.set_title(rf"Spectral density plot: $q={q:.4f}$")
            ax.set_xlabel(r"$\omega$")
            ax.set_ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
            # ax.axvline(x = om1P*q, color = 'black', linestyle=':')
            # ax.axvline(x = om1N*q, color = 'black', linestyle=':')
        for Ly in [5000]:
            params = (q, Ly)
            means = np.zeros(len(omegas))
            for omIndex, omega in tqdm(enumerate(omegas), total=len(omegas)):
                actuallyCompute = False
                bigName = rf'{fileName}_q={q:.4f}_om={omega:.5f}_Ly={Ly}'
                ensembleName = rf'{folder}ensemble/{bigName}.pkl'
                if plotEnsemble:
                    figEnsemble, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout = True)
                    labels = [r'$\delta \rho$', r'$\delta v_r$', 'a']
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
                    yCoords, r_gs, n_gs = zip(*results)
                    # yCoord = yCoords[0]
                    fieldList = [r_gs, n_gs]
                    nTop = np.array([ng[-1] for ng in n_gs])
                    h_Ensemble = -1j*v0*nTop/(q*v0 - omega)
                    if saveEnsemble:
                        pickle.dump(h_Ensemble, open(ensembleName,'wb'), protocol=4)
                correlationValue = np.mean(np.abs(h_Ensemble)**2, axis=0) # this is the physical quantity, averaged over the ensemble
                # correlationStd = np.std(np.abs(h_Ensemble)**2, axis=0) # this is the standard deviation; not sure what it means physically
                powerMeans[qIndex] += dOmega*correlationValue # integrating to get the power spectrum
                means[omIndex] = correlationValue
                if plotEnsemble:
                    for row, temp in enumerate(axes):
                        for col, axis in enumerate(temp):
                            if col == 2:
                                if row == 1:
                                    continue
                                axis.plot(h_Ensemble.real)
                                axis.plot(h_Ensemble.imag)
                                axis.plot(np.abs(h_Ensemble)**2)
                                axis.axhline(y = correlationValue, color='black', linestyle='--')
                                continue
                            field = fieldList[col]
                            # print(yCoords.dtype)
                            print(yCoords)
                            for i, f in enumerate(field):
                                if row == 1:
                                    axis.plot(yCoords[0], f.imag, label=f's{i+1}', alpha = 0.3)
                                elif row == 0:
                                    axis.plot(yCoords[0], f.real, label=f's{i+1}', alpha = 0.3)
                            axis.set_xlabel('r')
                            axis.set_ylabel(f'{labelType[row]} {labels[col]} ($q = ${q:.4f}, $\\omega =$ {omega:.4f})')
                            # ax.legend()
                    if saveFile:
                        figEnsemble.savefig(f'{folder}ensembleFields{bigName}.png')
                        plt.close(figEnsemble)
                    else:
                        print(f"Showing ensemble fields for q={q:.3f} and omega={omega:.3f}")
                        plt.show()
            if makeDispersionPlot:
                line1, = ax.plot(omegas, means, 'o-', label=rf"rOut")
                # ax.axvline(x = om1P*q, color = line1.get_color(), linestyle='--')
        if makeDispersionPlot:
            if not saveFile:
                fig.show()
            else:
                print(f"Saving dispersion plot for q={q:.4f}")
                ax.legend()
                ax.set_yscale('log')
                fig.savefig(f'{folder}dispersionPlot{bigName}.png')
                plt.close(fig)



# h = rg[-1]/S