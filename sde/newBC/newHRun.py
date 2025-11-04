#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from json import load
import re
from unittest.mock import NonCallableMagicMock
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
from fishTools.fitting import fitPowerLawNew, getFit

def doTimeCorrelationStuff(omegas, funcs, start, end, inits, ax, labels):
    t, R_t = getFT(omegas, funcs)
    R_t = R_t/R_t[0]

    (complexExpFit, _, _, fittingFunctionValues, _) = getFit(t[start:end], R_t[start:end], whichZero=4, pointsToKeep=5000, initParams = inits, mode = 'normalizedSingleExp')
    
    if ax is not None:
        ax.plot(t[start:end], R_t.real[start:end], label=labels[0])
        ax.plot(t[start:end], R_t.imag[start:end], label=labels[1])
        ax.plot(t[start:end], fittingFunctionValues.real[start:end], 'g:', label=labels[2])
        ax.plot(t[start:end], fittingFunctionValues.imag[start:end], 'r:', label=labels[3])
    return complexExpFit

def parse_complex(s): # for reading mathematica generated csv files
    # ensure it's a plain string
    s = str(s).strip().replace(' ', '')
    # remove wrapping quotes, if present
    s = s.strip('"').strip("'")
    # convert Mathematica's *^exponent notation to Python's e
    s = re.sub(r'\*\^([+-]?\d+)', r'e\1', s)
    # replace imaginary unit
    s = s.replace('I', 'j').replace('*j', 'j')
    try:
        return complex(s)
    except ValueError:
        print(f"Could not parse complex number from string: {s!r}")
        return np.nan

def getFT(x_math, y_math): #computes inverse fourier transform from mathematica data

    omegas = np.asarray(x_math)
    S_samples = np.asarray(y_math)
    domega = omegas[1] - omegas[0]
    m = len(omegas)

    N = 6*2**int(np.ceil(np.log2(max(2*m, 256)))) # choose FFT length (>= m). increase if you want longer time-window
    dt = 2*np.pi / (N * domega) # time spacing consistent with angular-frequency sampling
    omega_bins = 2*np.pi * np.fft.fftfreq(N, d=dt) # FFT frequency bins in FFT ordering (rad/s)

    S_bins = np.zeros(N, dtype=complex) # interpolate your provided samples onto the FFT bins.
    mask = (omega_bins >= omegas.min()) & (omega_bins <= omegas.max())
    if mask.sum() > 0:
        S_bins[mask] = np.interp(omega_bins[mask], omegas, S_samples.real) \
                    + 1j*np.interp(omega_bins[mask], omegas, S_samples.imag)

    # inverse FFT (angular-frequency -> time scaling)
    R_t = np.fft.ifft(S_bins) * (N * domega) / (2*np.pi)
    t = np.arange(N) * dt   # starts at 0
    return t, R_t

def computeFields(params): #computes with new bc
    q, Ly, omega, seed = params
    np.random.seed(seed)

    ycoord = d3.Coordinate('y')
    dist = d3.Distributor(ycoord, dtype=dtype)
    ybasis = d3.Chebyshev(ycoord, size=Ny, bounds=(-Ly,0), dealias=dealias)
    y = dist.local_grid(ybasis)

    r = dist.Field(name='r', bases = ybasis)
    n = dist.Field(name='n', bases = ybasis)
    fRe = dist.Field(name='fRe', bases = ybasis)
    fIm = dist.Field(name='fIm', bases = ybasis)
    h = dist.Field(name='h')

    tau1 = dist.Field(name='tau1')
    tau2 = dist.Field(name='tau2')
    tau3 = dist.Field(name='tau3')
    tau4 = dist.Field(name='tau4')

    fRe.fill_random('g', seed=seed)
    fIm.fill_random('g', seed=seed+1)

    dx = lambda A: 1j*q*A
    dt = lambda A: -1j*omega*A
    dy = lambda A: d3.Differentiate(A, ycoord)

    liftBasis = ybasis.derivative_basis(1)
    lift = lambda A, n: d3.Lift(A, liftBasis, n)

    bool2BC = True

    if bool2BC:
        rY = dy(r) + lift(tau1, -1) # First-order reduction
        nY = dy(n) + lift(tau2, -1)
        nYY = dy(nY) + lift(tau3, -1)
        rYY = dy(rY) + lift(tau4, -1)

        dicty = {**locals(), 'sigma':sigma, 'll': ll, 'v0': v0, 'v1': v1, 'kk': kk, 'dd': dd, 'aa': aa, 'bb': bb}
        problem = d3.LBVP([r, n, h, tau1, tau2, tau3, tau4], namespace = dicty) #combine local variables with some of the global ones

        problem.add_equation("dt(r) + v0*dx(r) + v0*nY - dd*dx(dx(r)) - dd*rYY= 0") 
        problem.add_equation("dt(n) + ll*dx(n) + v1*rY - kk*dx(dx(n)) - kk*nYY = sigma*fRe + 1j*sigma*fIm")

        problem.add_equation("r(y=-Ly) = 0")
        problem.add_equation("n(y=-Ly) = 0")
        problem.add_equation("v0*n(y=0) - 1j*v0*q*h + 1j*omega*h = 0")
        problem.add_equation("r(y=0) - bb*n(y=0) - aa*1j*q*h = 0")
        problem.add_equation("dy(r)(y=0) = 0")

    else:
        rY = dy(r) # since rY derivative does not bring another b.c. when turned into second order.
        nY = dy(n) + lift(tau1, -1)
        nYY = dy(nY) + lift(tau2, -1)

        dicty = {**locals(), 'sigma':sigma, 'll': ll, 'v0': v0, 'v1': v1, 'kk': kk, 'dd': dd, 'aa': aa, 'bb': bb}
        problem = d3.LBVP([r, n, tau1, tau2, h], namespace = dicty) #combine local variables with some of the global ones

        problem.add_equation("dt(r) + v0*dx(r) + v0*nY - dd*dx(dx(r)) = 0") 
        problem.add_equation("dt(n) + ll*dx(n) + v1*rY - kk*dx(dx(n)) - kk*nYY = sigma*fRe + 1j*sigma*fIm")

        problem.add_equation("n(y=-Ly) = 0")
        problem.add_equation("v0*n(y=0) - 1j*v0*q*h + 1j*omega*h = 0")
        problem.add_equation("r(y=0) - bb*n(y=0) - aa*1j*q*h = 0")

    solver = problem.build_solver()
    solver.solve()

    r_g = r.allgather_data('g')
    n_g = n.allgather_data('g')
    h_g = h.allgather_data('g')
    return y, r_g, n_g, h_g

def theoryCalcs(q):

    denom = 2*(bb*bb*v1 - v0)
    renum = -v0*(v0 - 2*aa*bb*v1 - 2*bb*bb*v1 + ll)
    repart = renum*q/denom

    deter = v0*v0 + 4*aa*aa*v0*v1 + 4*aa*bb*v0*v1 - 2*v0*ll - 4*aa*bb*v1*ll + ll*ll
    sqrt = np.sqrt(deter + 0*1j)
    imnum = -v0*sqrt
    impart = imnum*q/denom 
    impart = impart if np.imag(impart)<0 else -impart

    root = repart + impart

    om1BP = ll*q - 1j*kk*q*q
    om2BP = v0*q - 1j*dd*q*q
    return om1BP, om2BP, root

def plotEnsembleFunc(fieldList, h_Ensemble, correlationValue, yCoord, q, omega):
    figEnsemble, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout = True)
    labels = [r'$\delta \rho$', r'$\delta n$']
    labelType = ['Re', 'Im']
    for row, temp in enumerate(axes):
        for col, axis in enumerate(temp):
            if col == 2:
                if row == 1:
                    continue
                axis.plot(h_Ensemble.real, label='Re@h')
                axis.plot(h_Ensemble.imag, label='Im@h')
                axis.plot(np.abs(h_Ensemble), label='Sqrt@<hh>')
                axis.axhline(y = np.sqrt(correlationValue), color='black', linestyle='--')
                axis.set_ylabel(r'Statistics of $h$')
                axis.legend()
                continue
            field = fieldList[col]
            for i, f in enumerate(field):
                if row == 1:
                    axis.plot(yCoord, f.imag, label=f's{i+1}', alpha = 0.3)
                elif row == 0:
                    axis.plot(yCoord, f.real, label=f's{i+1}', alpha = 0.3)
            axis.set_xlabel('y')
            axis.set_ylabel(f'{labelType[row]} {labels[col]} ($q = ${q:.4f}, $\\omega =$ {omega:.4f})')
    return figEnsemble, axes

saveFile = True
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
sigma = 0.01
v0 = 1.0
ll = 0.8 #lambda_1
v1 = 1.1
kk = 9.7
dd = 0.5

bb = 2.0 # previously 2.0, now 1.0
aa = -0.1

runMode = 'timeCorrelations' # 'dataMaking' , 'powerPlotMaking', 'mathematicaDispersion', 'timeCorrelations'

if __name__ == "__main__":

    # set everything to false initially
    makeDispersionPlot = False
    makePowerPlot = False
    loadEnsemble = False
    saveEnsemble = False
    plotEnsemble = False
    loadMathematica = False
    plotCorrelations = False

    if runMode == 'powerPlotMaking': # power plot making mode
        makePowerPlot = True
        loadEnsemble = True
    elif runMode == 'dataMaking': # data making mode
        makeDispersionPlot = True
        saveEnsemble = True
        plotEnsemble = True
    elif runMode == 'mathematicaDispersion': # mathematica plotting mode
        makeDispersionPlot = True
        loadEnsemble = True
        loadMathematica = True
    elif runMode == 'timeCorrelations': # time correlations mode
        loadMathematica = False
        loadEnsemble = True
        plotCorrelations = True

    newF = 'big2BC'
    folder = os.path.join(REPO_PATH, f"sde/newBC/{newF}/")
    createFolder(folder) #makes folder only if it does not already exist
    createFolder(rf'{folder}ensemble/') #makes folder only if it does not already exist
    fileName = ""

    qs = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
    # qs = np.array([0.001, 0.01])
    # qs = np.array([0.01])
    qs = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
    # qs = np.array([0.0002])
    omValues = 150
    depthFactors = np.array([5, 15, 30])
    depthFactors = np.array([1,2])

    powerMeans = np.zeros((len(depthFactors), len(qs)))
    # powerStds = np.zeros(3, len(qs))

    if plotCorrelations:
        fitsArray = []
        fitsArrayMath = []
        figCorr, axsCorr = plt.subplots(3, 2, figsize=(12, 8), constrained_layout=True)

    for qIndex, q in enumerate(qs):

        om1BP, om2BP, omRoot = theoryCalcs(q)
        qyIm = np.imag(omRoot)*bb/v0
        penDepth = -1/qyIm
        print(f"Penetration depth is {penDepth:.2f},  for q={q:.4f}")
        omArr = [np.real(om1BP), np.real(om2BP)]

        omegas = np.linspace(0.7*np.min(omArr), 1.3*np.max(omArr), omValues)
        # omegas = np.array([0.01])
        if len(omegas) == 1:
            dOmega = 0
        else:
            dOmega = omegas[1] - omegas[0]
        if loadMathematica:
            try:
                data = np.loadtxt(f"{REPO_PATH}/sde/newBC/mathematicaData/data_{q:.4f}.csv", delimiter=",")
                x_math, y_math = data[:, 0], data[:, 1]
            except FileNotFoundError:
                print(f"Mathematica data file not found for q={q:.4f}. Skipping comparison.")
                continue
            
        if makeDispersionPlot:
            fig, ax = plt.subplots(constrained_layout = True, figsize = (8.0, 4.5))
            ax.set_title(rf"Spectral density plot: $q={q:.4f}$")
            ax.set_xlabel(r"$\omega$")
            ax.set_ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
        for depthInd, depthFactor in enumerate(depthFactors): #[10, 50, 100]:
            # Ly = int(depthFactor*penDepth)
            # Ly = int(depthFactor*penDepth*(q/0.001)) # to keep Ly constant across qs
            # Ly = 100000
            Lys = [50000, 100000]
            Ly = Lys[depthInd]
            params = (q, Ly)
            means = np.zeros(len(omegas))
            stds = np.zeros(len(omegas))
            for omIndex, omega in tqdm(enumerate(omegas), total=len(omegas)):
                actuallyCompute = False
                bigName = rf'{fileName}_q={q:.4f}_om={omega:.5f}_Ly={Ly}'
                ensembleName = rf'{folder}ensemble/{bigName}.pkl' 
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
                    yCoords, r_gs, n_gs, h_Ensemble = zip(*results)
                    yCoord = yCoords[0]
                    fieldList = [r_gs, n_gs]
                    # nTop = np.array([ng[-1] for ng in n_gs])
                    # h_Ensemble = -1j*v0*nTop/(q*v0 - omega)
                    h_Ensemble = np.array(np.concatenate(h_Ensemble).tolist())
                    if saveEnsemble:
                        pickle.dump(h_Ensemble, open(ensembleName,'wb'), protocol=4)
                correlationValue = np.mean(np.abs(h_Ensemble)**2, axis=0) # this is the physical quantity, averaged over the ensemble
                correlationStd = np.std(np.abs(h_Ensemble)**2, axis=0) # this is the standard deviation; gives an idea of convergence
                powerMeans[depthInd, qIndex] += dOmega*correlationValue # integrating to get the power spectrum
                means[omIndex] = correlationValue
                stds[omIndex] = correlationStd
                if plotEnsemble:
                    figEnsemble, axes = plotEnsembleFunc(fieldList, h_Ensemble, correlationValue, yCoord, q, omega)
                    if saveFile:
                        figEnsemble.savefig(f'{folder}ensembleFields{bigName}.png')
                        plt.close(figEnsemble)
                    else:
                        print(f"Showing ensemble fields for q={q:.3f} and omega={omega:.3f}")
                        plt.show()
            if makeDispersionPlot:
                line1, = ax.plot(omegas, means, 'o-', label=f'd.f.={depthFactor}')
                ax.fill_between(omegas, means - stds/numRealizations, means + stds/numRealizations, color=line1.get_color(), alpha=0.3)
        if makeDispersionPlot:
            if loadMathematica:
                factor = 0.01
                ax.plot(x_math, factor*y_math, label='Mathematica prediction', linestyle=':')
            ax.axvline(x = np.real(om1BP), color = 'blue', linestyle=':', label='bulk mode 1')
            ax.axvline(x = np.real(om2BP), color = 'blue', linestyle=':', label='bulk mode 2')
            ax.axvline(x = np.real(omRoot), color = 'red', linestyle='--', label='boundary mode (linear)')
            ax.legend()
            if not saveFile:
                fig.show()
            else:
                print(f"Saving dispersion plot for q={q:.4f}")
                ax.set_xlim([omegas[0], omegas[-1]])
                fig.savefig(f'{folder}dispersionPlotLinear{bigName}.png', dpi=350)
                ax.set_yscale('log')
                fig.savefig(f'{folder}dispersionPlot{bigName}.png', dpi=350)
                plt.close(fig)
        if runMode == 'timeCorrelations':
            if qIndex > len(axsCorr.flatten()) - 1:
                ax = None
            else:
                ax = axsCorr.flatten()[qIndex]
            if loadMathematica:
                complexExpFit = doTimeCorrelationStuff(x_math, y_math, 0, 100, [np.real(omRoot), -np.imag(omRoot)], ax, ['M.Re', 'M.Im', 'M.Re fit', 'M.Im fit'])
                fitsArrayMath.append(complexExpFit)

            complexExpFit = doTimeCorrelationStuff(omegas, means, 0, 70, [np.real(omRoot), -np.imag(omRoot)], ax, ['Re', 'Im', 'Re fit', 'Im fit'])
            fitsArray.append(complexExpFit)
            
            if ax is not None: 
                ax.legend()
                ax.set_title(f'q={q:.4f}')

    if runMode == 'timeCorrelations':
        figCorr.savefig(rf'{folder}{fileName}_corr.png', dpi=350)
        plt.close(figCorr)

        qMaths = np.array([0.0001, 0.0002, 0.0005])
        qTots = np.concatenate((qMaths, qs))
        if loadMathematica:
            fitsArrayMathAppend = []
            for q in qMaths:
                om1BP, om2BP, omRoot = theoryCalcs(q)
                data = np.loadtxt(f"{REPO_PATH}/sde/newBC/mathematicaData/data_{q:.4f}.csv", delimiter=",")
                x_math, y_math = data[:, 0], data[:, 1]
                complexExpFit = doTimeCorrelationStuff(x_math, y_math, 0, 100, [np.real(omRoot), -np.imag(omRoot)], None, None)
                fitsArrayMathAppend.append(complexExpFit)

            fitsArrayMath = np.concatenate((fitsArrayMathAppend, fitsArrayMath))
            fitsArrayMath = np.array(fitsArrayMath)
        
        

        fitsArray = np.array(fitsArray)
        fig, axs = plt.subplots(1, 2, figsize=(12, 8), constrained_layout=True)
        om1BP, om2BP, omRoot = theoryCalcs(1)
        axs[0].scatter(qs, fitsArray[:,0], label='dedalus')
        if loadMathematica:
            axs[0].scatter(qTots, fitsArrayMath[:,0], label='Mathematica', alpha = 0.3)
            axs[1].scatter(qTots, fitsArrayMath[:,1], label='Mathematica', alpha = 0.3)

        try:
            data = np.genfromtxt(f"{REPO_PATH}/sde/newBC/mathematicaData/boundaryRoot.csv", delimiter=',', dtype=str, autostrip=True) # boundaryRoot.csv
            x_math = data[:, 0].astype(float)
            y_math = np.array([parse_complex(y) for y in data[:, 1]])
            axs[0].plot(x_math, np.real(y_math), color = 'green', linestyle='-', alpha = 0.5, label='Exact root')
            axs[1].plot(x_math, -np.imag(y_math), color = 'green', linestyle='-', alpha = 0.5, label='Exact root')
        except FileNotFoundError:
            print("Mathematica exact root file not found.")

        axs[0].plot(qs, qs*np.real(om1BP), color = 'blue', linestyle=':', label='bulk mode 1')
        axs[0].plot(qs, qs*np.real(om2BP), color = 'blue', linestyle=':', label='bulk mode 2')
        axs[0].plot(qTots, qTots*np.real(omRoot), color = 'red', linestyle='--', label='boundary mode (linear)')
        axs[1].scatter(qs, fitsArray[:,1], label='dedalus')
       
        axs[1].plot(qTots, -qTots*np.imag(omRoot), color = 'red', linestyle='--', label='boundary mode (linear)')
        axs[1].plot(qs, qs*qs*dd, color = 'blue', linestyle=':', label='bulk mode 1')

        for ax in axs:
            ax.set_xlabel('q')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.legend()
        fig.savefig(rf'{folder}{fileName}_params.png', dpi=350)
        plt.close(fig)

    if makePowerPlot:
        fig, ax = plt.subplots(tight_layout=True, figsize=(8.0, 4.5))
        ax.set_title(r"Power spectrum")
        ax.set_xlabel(r"$q$")
        ax.set_ylabel(r"$ \int d \omega \, \langle |h(q,\omega)|^2 \rangle$")
        for depthInd, depthFactor in enumerate(depthFactors): #[10, 50, 100]:
            ax.plot(qs, powerMeans[depthInd], 'o-', label=f'Power spectrum (depth={depthFactor})')

            # qs = qs[:-2]
            # powerMeans = powerMeans[:-2]
            s = 1
            e = -2
            result, _ = fitPowerLawNew(qs[s:e], powerMeans[depthInd,s:e], params = [1, -4], func = 'positiveCoefPowerLaw', diffBy = 'log')
            coef, pow = result
            ax.plot(qs[s:e], coef*qs[s:e]**(pow), ':', label=f'Fit: {coef:.2e} $q^{{{pow:.2f}}}$', color='orange')

        ax.legend()
        ax.set_xscale('log')
        ax.set_yscale('log')
        plt.savefig(rf'{folder}{fileName}_power.png', dpi=350)
        plt.close(fig)
