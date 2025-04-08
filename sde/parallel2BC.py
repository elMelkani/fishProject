#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt

from multiprocessing import Pool
import pickle
from sys import platform #(linux ou mac="darwin")

import init_phycalc
from fishTools.correlation import timeCorrelation
from fishTools.plotting import plotParams, plotAutocorrelation
from fishTools.fit import getFit, processParameters
import csv

def figAutocorrelation(pointsToPlot):
    fig = plt.figure(figsize=(18, 12))
    ax3 = fig.add_subplot(1, 1, 1)

    plotUntil = min(len(tSequence), int(1.8*fittedTime))
    plotOptions = {
        "xlabel": rf"Time (t) with $dt = {timestep:.4f}$",
        "yLabel": "Normalized time-correlation",
        "title": rf"$\langle h(q={q:.4f}, t') h(q=-{q:.4f}, t' + t)\rangle$ fitted with {eqn}",
        "deviations": (deviationsReal + 1j*deviationsImag)[:plotUntil]
         }

    plotAutocorrelation(ax3, tSequence[:plotUntil], correlation[:plotUntil], fittedTime, fitter[:plotUntil], pointsToPlot, **plotOptions)

    theoryParams = np.array([complexExpFit[0], complexExpFit[1], complexExpFit[2], om1P*q, -om2P*q**2, om1N*q, -om2N*q**2])

    ax3.legend()

    plotUntil = max(int(1.8*fittedTime*timestep), abs(2*np.pi/(om1P*q)), abs(2*np.pi/(om1N*q)), abs(1/(om2P*q**2)), abs(1/(om2N*q**2)))
    plotUntil = min(stopTime, plotUntil)

    ax3.axvline(abs(2*np.pi/(om1P*q)), color='black', linestyle='dotted', alpha =.8,  lw=1.)
    ax3.axvline(abs(2*np.pi/(om1N*q)), color='black', linestyle='dotted', alpha =.8,  lw=1.)
    ax3.axvline(abs(2*np.pi/complexExpFit[3]), color='orange', linestyle='dotted', alpha =.8,  lw=1.)
    ax3.axvline(abs(2*np.pi/complexExpFit[5]), color='orange', linestyle='dotted', alpha =.8,  lw=1.)

    ax3.axvline(abs(1/(om2P*q**2)), color='black', linestyle='dashed', alpha =.8,  lw=1.)
    ax3.axvline(abs(1/(om2N*q**2)), color='black', linestyle='dashed', alpha =.8,  lw=1.)
    ax3.axvline(abs(1/complexExpFit[4]), color='orange', linestyle='dashed', alpha =.8,  lw=1.)
    ax3.axvline(abs(1/complexExpFit[6]), color='orange', linestyle='dashed', alpha =.8,  lw=1.)
    ax3.set_xlim(0, plotUntil)

    plt.tight_layout()
    plt.show()
    if saveFile:
        plt.savefig(f'{folder}fig_{fileName}.png')
    return ax3

def noise(t):
    #noise = sigma*np.sqrt(timestep)*(np.random.RandomState().randn(Ny)+1j*np.random.RandomState().randn(Ny))
    noise = sigma*np.sqrt(timestep)*(np.random.randn(Ny)+1j*np.random.randn(Ny))
    return noise

def computeForQ(params):

    #Simulation parameters
    ll,v1,K,D,v0,beta,gamma,q,S,Ly = params
    # Global settings

    # Create bases and domain
    ycoord = d3.Coordinate('y')
    dist = d3.Distributor(ycoord, dtype=dtype)
    ybasis = d3.ComplexFourier(ycoord, size=Ny, bounds=(-Ly,0), dealias=dealias)
    y = dist.local_grid(ybasis)

    # Define fields and tau fields for boundary conditions
    r = dist.Field(name='r', bases=ybasis)
    n = dist.Field(name='n', bases=ybasis)
    f = dist.Field(name='f', bases=ybasis)
    tau_r = dist.Field(name='tau_r')  # Tau field for r
    tau_n = dist.Field(name='tau_n')  # Tau field for n

    dy = lambda A: d3.Differentiate(A, ycoord) # Define shorthands for operators

    problem = d3.IVP([r, n, tau_r, tau_n], namespace = locals())

    # Add tau functions to enforce BCs
    problem.add_equation("dt(r) +1j*v0*q*r +v0*dy(n) +D*q*q*r -D*dy(dy(r)) + tau_r = 0")
    problem.add_equation("dt(n) +1j*ll*q*n +v1*dy(r) +K*q*q*n -K*dy(dy(n)) + tau_n = f")

    # Boundary Conditions:
    problem.add_equation("dt(r(y=0)) +1j*v0*q*r(y=0) - v0*S*n(y=0) = 0")
    #problem.add_equation("r(y=Ly) = 0")  # Dirichlet BC at bottom for r
    problem.add_equation("n(y=-Ly) = 0")  # Dirichlet BC at bottom for n

    r['g'] = 0.0*np.cos(0.1*np.pi * y)
    n['g'] = 0.0*np.cos(0.1*np.pi * y)
    #We start from all zeroes in the initial conditions as this eliminates the homogeneous part of the solution.

    solver = problem.build_solver(d3.RK443)  # also try SBDF2
    solver.stop_sim_time = stopTime

    h = np.zeros(nSteps + 1, dtype = 'complex64')
    step = 0
    maxDiff = 0.0
    while solver.proceed: # Time stepping
        f['g'] = noise(f['g'].copy(), solver.sim_time) # Update the forcing term at each timestep
        solver.step(timestep)
        h[step] = r['g'][-1]
        step+=1
        diffNow = np.max(abs(r['g'][-1] - r['g'][-2]))
        maxDiff = max([diffNow, maxDiff])
    print(f"Maximum difference bw the two layers is {maxDiff:.3f}")
    return h

def computeBC(params): #computes with new bc

    #Simulation parameters
    ll,v1,K,D,v0,beta,gamma,q,S,Ly,seed = params
    np.random.seed(seed)

    # Create bases and domain
    ycoord = d3.Coordinate('y')
    dist = d3.Distributor(ycoord, dtype=dtype)
    ybasis = d3.Chebyshev(ycoord, size=Ny, bounds=(-Ly,0), dealias=dealias)
    y = dist.local_grid(ybasis)

    # Define fields
    r = dist.Field(name='r', bases=ybasis)
    n = dist.Field(name='n', bases=ybasis)
    f = dist.Field(name='f', bases=ybasis)

    # Define tau fields for boundary conditions
    tau1 = dist.Field(name='tau1')  # Tau field for r
    tau2 = dist.Field(name='tau2')  # Tau field for n
    tau3 = dist.Field(name='tau3')  # Tau field for n
    tau4 = dist.Field(name='tau4')  # Tau field for n

    # Define shorthands for operators
    dy = lambda A: d3.Differentiate(A, ycoord)
    liftBasis = ybasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)

    # Define problem
    problem = d3.IVP([r, n, tau1, tau2, tau3, tau4], namespace=locals())

    problem.add_equation("dt(r) +1j*v0*q*r +v0*dy(n) +D*q*q*r -D*dy(dy(r)) + lift(tau2,-1) + lift(tau3,-2) = 0") #-2 also works for this one
    problem.add_equation("dt(n) +1j*ll*q*n +v1*dy(r) +K*q*q*n -K*dy(dy(n)) + lift(tau1,-1) + lift(tau4,-2) = f") #-2 also works for this one

    # Boundary Conditions:
    problem.add_equation("dt(r(y=0)) +1j*v0*q*r(y=0) - v0*S*n(y=0) = 0")
    problem.add_equation("dy(r)(y=0) = 0")
    problem.add_equation("r(y=-Ly) = 0")
    problem.add_equation("n(y=-Ly) = 0")

    # Initial conditions: r(x,0) and n(x,0)
    amp = 0.0
    r['g'] = amp*np.cos(5*y/Ly)# Example initial condition for r
    n['g'] = amp*np.sin(7*y/Ly)  # Example initial condition for n

    # Build solver
    solver = problem.build_solver(d3.RK443)  # also try SBDF2
    solver.stop_sim_time = stopTime

    h = np.zeros(nSteps, dtype = 'complex64')
    step = 0
    maxDiff = 0.0
    while solver.proceed: # Time stepping
        f['g'] = noise(solver.sim_time) # Update the forcing term at each timestep
        if step == nSteps:
            break
        h[step] = r['g'][-1]
        diffNow = np.max(abs(r['g'][-1] - r['g'][-2]))
        maxDiff = max([diffNow, maxDiff])

        solver.step(timestep)
        step += 1

    print(f"Maximum difference bw the two layers is {maxDiff:.5f}")
    return h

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
Ny = 1024
dealias = 1

sigma = 1.0

saveFile = False
if platform == 'darwin': #mac
    numRealizations = 8
    nProcesses = min(numRealizations, 8)
else:
    numRealizations = 50
    nProcesses = min(numRealizations, 25)
    saveFile = True

ll = 0.8 #lambda_1
v1 = 1.1
K = 9.7
D = 0.5
v0 = 1.0
beta = -0.2
gamma = 4.

q = 0.015
S = 1j*beta*q - gamma*q**2

om1P, om1N, om2P, om2N, qy1, qy2 = theoryCalcs()

print(f"Penetration depth is {1/(qy1*q*q):.2f} and {1/(qy2*q*q):.2f}")
print(f"Period at {2*np.pi/(om1P*q):.2f} and {2*np.pi/(om1N*q):.2f}")

timeTheory = max(2*np.pi/(om1P*q), 2*np.pi/(om1N*q), 1/(om1P*q*q), 1/(om2P*q*q))

Ly = 12*max(1/(qy1*q*q), 1/(qy2*q*q))

timestep = 0.1
nSteps = 1300*100
stopTime = int(16*timeTheory)
nSteps = int(stopTime/timestep)
stopTime = timestep*nSteps
tSequence = np.linspace(0, stopTime, nSteps)

params = (ll,v1,K,D,v0,beta,gamma,q,S,Ly,)

fileName = rf'q{q:.4f}'
folder = 'bc3/'

if __name__ == "__main__":
    ensembleArray = np.arange(numRealizations)
    paramArray = [params]*numRealizations
    for i in range(numRealizations):
        paramArray[i] = paramArray[i] + (i+1,) # append integers as the seed for pseudo random generators

    # Create a pool of processes
    with Pool(processes = nProcesses) as pool:
        # Map the function to the array elements
        results = pool.map(computeBC, paramArray)
    h_Ensemble = np.array(results)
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
