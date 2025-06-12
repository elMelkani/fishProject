#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt

from multiprocessing import Pool
import pickle
from sys import platform #(linux ou mac="darwin")
from fishTools.fileManagement import createFolder, REPO_PATH

import init_phycalc
import csv

import os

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

    # y_plot = ybasis.global_grid(dist, scale=1).ravel()
    rg = r.allgather_data('g')
    layerDiff = abs(rg[-1] - rg[-2])
    h = rg[-1]/S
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
Ny = 512
dealias = 1

sigma = 1.0


ll = 0.8 #lambda_1
v1 = 1.1
K = 9.7
D = 0.5
v0 = 1.0
beta = -0.2
gamma = 4.

q = 0.01
S = 1j*beta*q - gamma*q**2

saveFile = True
current_dir = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(current_dir, 'BVP/')
fileName = rf'q{q:.4f}'
if platform == 'darwin': #mac
    numRealizations = 16
    nProcesses = min(numRealizations, 8)
else:
    numRealizations = 50
    nProcesses = min(numRealizations, 25)
    saveFile = True
    folder = 'BVP/'

omValues = 80
if __name__ == "__main__":
    om1P, om1N, om2P, om2N, qy1, qy2 = theoryCalcs()

    print(f"Penetration depth is {1/(qy1*q*q):.2f} and {1/(qy2*q*q):.2f}")
    print(f"Frequency at {(om1P*q):.2f} and {(om1N*q):.2f}")

    
    omegas = np.linspace(0.7*om1N*q, 1.2*om1P*q, omValues)

    plt.figure(constrained_layout=True, figsize=(8.0, 4.5))
    plt.title(rf"Dispersion plot with $q={q}$ and theoretical dispersion peaks at $\omega =$ {om1P*q:.4f} and {om1N*q:.4f}")
    plt.xlabel(r"$\omega$")
    plt.ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
    plt.axvline(om1P*q, color='gray', linestyle='--')
    plt.axvline(om1N*q, color='gray', linestyle='--')

    for lengthFactor in [13]:
        Ly = lengthFactor*max(1/(qy1*q*q), 1/(qy2*q*q))
        params = (ll,v1,K,D,v0,beta,gamma,S,q,Ly,)
    
        means = np.zeros(omValues)
        stds = np.zeros(omValues)
        for j, omega in enumerate(omegas):
            paramArray = [params]*numRealizations
            for i in range(numRealizations):
                paramArray[i] = paramArray[i] + (omega, i+1,) # append integers as the seed for pseudo random generators
            # Create a pool of processes
            with Pool(processes = nProcesses) as pool:
                results = pool.map(computeBC, paramArray) # Map the function to the array elements
            h_Ensemble, layerDiffs = zip(*results)
            print(f"Difference bw the two layers is {np.max(layerDiffs):.2e}")
            h_Ensemble = np.array(h_Ensemble)
            correlations = np.abs(h_Ensemble)**2
            means[j] = np.mean(correlations, axis=0)
            stds[j] = np.std(correlations, axis=0)
    

        plt.plot(omegas, means, 'o-', label=rf"$\langle |h(q,\omega)|^2 \rangle$, L={lengthFactor}")
        plt.fill_between(omegas, means - stds, means + stds, alpha=0.1, label=rf"±1 Std Dev, L={lengthFactor}")
    
    data = np.loadtxt(f"{REPO_PATH}/analytics/data_0.01.csv", delimiter=",")
    x_math, y_math = data[:, 0], data[:, 1]

    plt.plot(x_math, 60*y_math, label='Mathematica prediction', linestyle='--')
    plt.legend()
    # plt.savefig(rf'{folder}dispersion_{fileName}.png', dpi=350)
    plt.show()
    
    """
    loadingOfFile = False
    if loadingOfFile:
        with open(rf'{folder}{fileName}_ensemble.pkl', "rb") as f:
            h_Ensemble = pickle.load(f)
    print("All done, now saving ensemble")
    pickle.dump(h_Ensemble, open(rf'{folder}{fileName}_ensemble.pkl','wb'), protocol=4)

    correlations = np.array([timeCorrelation(np.conj(row)) for row in h_Ensemble])
    correlation = np.mean(correlations, axis=0)  # (50,)
    deviationsReal = np.std(correlations.real, axis=0)
    deviationsImag = np.std(correlations.imag, axis=0)

    toSkip = 0
    whichZero = 5

    inits = np.array([0.5, 0.5, 0.5, om1P*q, -om2P*q**2, om1N*q, -om2N*q**2])
    (complexExpFit, errorsFit, fittedTime, fitter, eqn) = getFit(tSequence, correlation, whichZero, 9000, inits)

    row = np.concatenate(([q],complexExpFit))

    # Append the row to the CSV file
    with open(rf'{folder}results.csv', mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)

    print("Row appended successfully!")

    if saveFile:
        np.save(rf'{folder}{fileName}_fit.npy', complexExpFit)
        np.save(rf'{folder}{fileName}_params.npy', params)
    figAutocorrelation(600)


    colors = plt.cm.viridis(np.linspace(0, 1, numRealizations))
    fig = plt.figure(figsize=(18, 12))
    ax3 = fig.add_subplot(1, 1, 1)

    for i, h in enumerate(h_Ensemble):
        ax3.plot(tSequence, h.real, color=colors[i], linestyle='-')
        ax3.plot(tSequence, h.imag, color=colors[i], linestyle=':')
    plt.tight_layout()
    plt.show()
    if saveFile:
        plt.savefig(rf'{folder}h_{fileName}.jpeg')
    """
