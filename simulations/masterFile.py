#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from sys import platform
# import argparse
# import getpass
# import os
# from os.path import join
import pickle
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm
import csv
from scipy.stats import linregress

from simulationClass import fishSimulation
from simulationResultClass import fishSimulationResult
from analysisClass import shapeAnalysis

import init_phycalc
from fishTools.correlation import dispersionCalculation
from fishTools.plotting import plotParams, plotAutocorrelation, plotAutocorrelations, plotDispersion, plotDispersionSlice
from fishTools.fit import processParameters, fitPowerLaw
from fishTools.fileManagement import createFolder

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
plt.rcParams['savefig.dpi'] = 300  #500 is nice
plt.rcParams['savefig.format'] = 'jpeg' #jpeg is much faster, png is less compressed
plt.ioff() #turn off interactive mode
figSize = (8.0, 4.5)

#TODO: instead of success return the ending iteration. keep array of start and ends. make average out of all even those that failed.

#%%% Shape statistics plotting functions

def plotSimAutoCorrelations(path, analysisDict, particularQs = []): #done
    counter = 0
    r = 2 #rows
    c = 3 #columns
    until = 0
    while until != -1:
        if counter + r*c < modeMax:
            until = counter + r*c
        else:
            until = -1
        fig, axs = plt.subplots(r, c, constrained_layout=True, figsize=(18,12))
        fig.suptitle(f"Time-correlations $C_n(\\tau) = \\langle \\Delta_n(t)\\Delta^*_n(t+\\tau) \\rangle_t $ of sim: $N={N}$, iters = {iterations}, <R> = {meanRadius:.2f}.")
        correlations = analysisDict['correlations'][counter:until]
        fittedTimes = analysisDict['fittedTimes'][counter:until]
        fitters = analysisDict['fittingFunctions'][counter:until]

        totalTimes = iterations*np.ones(fittedTimes.shape[0])
        plotUntils = np.minimum(totalTimes, 1.8*fittedTimes).astype(int)
        plotOptions = {'deviations': analysisDict['correlationDeviations'][counter:until]}
        plotAutocorrelations(axs.flat, analysisDict['tSequence'], correlations, fittedTimes, fitters, plotUntils, 1000, **plotOptions)
        for i, ax in enumerate(axs.flat):
            ax.set_xlabel(f"Mode {counter + i}")

        #plt.show()
        plt.savefig(f'{path}corr_zero{whichZero}_q{counter}to{counter + r*c-1}')
        plt.close()

        counter += r*c
    for q in particularQs:
        fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
        fig.suptitle(f"Time-correlations $C_n(\\tau) = \\langle \\Delta_n(t)\\Delta^*_n(t+\\tau) \\rangle_t $ of sim: $N={N}$, iters = {iterations}, <R> = {meanRadius:.2f}, mode = {q}.")
        correlations = analysisDict['correlations'][q]
        fittedTimes = analysisDict['fittedTimes'][q]
        fitters = analysisDict['fittingFunctions'][q]

        plotUntils = np.minimum(iterations, 1.8*fittedTimes).astype(int)
        plotOptions = {'deviations': analysisDict['correlationDeviations'][q][0:plotUntils]}
        plotAutocorrelation(ax, analysisDict['tSequence'][0:plotUntils], correlations[0:plotUntils], fittedTimes, fitters[0:plotUntils], 1000, **plotOptions)

        ax.set_xlabel("Iteration")
        ax.set_xlim(0, plotUntils)
        #plt.show()
        plt.savefig(f'{path}corr_zero{whichZero}_q{q}')
        plt.close()

def plotAtZeroTime(path, analysisDict): #done

    amps = analysisDict['correlations'][modeMin:,0].real
    
    powerFourCoef = fitPowerLaw(qArray, amps, -4)
    powerTwoCoef = fitPowerLaw(qArray, amps, -2)
    slope, intercept, _, _, _ = linregress(np.log(qArray), np.log(amps))

    fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
    plt.suptitle(rf"Power function for sim: $N={N}$, iters = {iterations}, <R> = {meanRadius:.2f}.")
    plt.loglog(qArray, amps, label = "Equal time correlation")
    plt.loglog(qArray, powerFourCoef*np.power(qArray, -4), label = rf"{powerFourCoef:.2e}$q^{-4}$")
    plt.loglog(qArray, powerTwoCoef*np.power(qArray, -2), label = rf"{powerTwoCoef:.2e}$q^{-2}$")
    plt.loglog(qArray, np.exp(intercept) * qArray**(slope), label = rf"{np.exp(intercept):.2e}$q^{{{slope:.2e}}}$")

    print(analysisDict['correlationDeviations'].shape)

    devs = abs(analysisDict['correlationDeviations'][modeMin:,0])
    plt.fill_between(qArray, amps - devs, amps + devs, color="b", alpha=0.1, label="±1 Std Dev across runs")
    plt.xlabel("mode number")
    plt.legend()
    plt.savefig(rf'{path}power')
    plt.close()

def plotPower(path, analysisDict): #done

    amps = analysisDict['correlations'][modeMin:,0].real

    powerFourCoef = fitPowerLaw(qArray, amps, -4)
    powerTwoCoef = fitPowerLaw(qArray, amps, -2)
    slope, intercept, _, _, _ = linregress(np.log(qArray), np.log(amps))

    fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
    plt.suptitle(rf"Power function for sim: $N={N}$, iters = {iterations}, <R> = {meanRadius:.2f}.")
    plt.loglog(qArray, amps, label = "Equal time correlation")
    plt.loglog(qArray, powerFourCoef*np.power(qArray, -4), label = rf"{powerFourCoef:.2e}$q^{-4}$")
    plt.loglog(qArray, powerTwoCoef*np.power(qArray, -2), label = rf"{powerTwoCoef:.2e}$q^{-2}$")
    plt.loglog(qArray, np.exp(intercept) * qArray**(slope), label = rf"{np.exp(intercept):.2e}$q^{{{slope:.2e}}}$")

    print(analysisDict['correlationDeviations'].shape)

    devs = abs(analysisDict['correlationDeviations'][modeMin:,0])
    plt.fill_between(qArray, amps - devs, amps + devs, color="b", alpha=0.1, label="±1 Std Dev across runs")
    plt.xlabel("mode number")
    plt.legend()
    plt.savefig(rf'{path}power')
    plt.close()

def makeDispersionPlot(path, analysisDict, particularQs = []): #done
    (dispersion, frequenciesSorted) = dispersionCalculation(analysisDict['correlations'], samplingRate=1)
    plotOptions = {
        'title': rf"Dispersion for sim: $N={N}$, iters = {iterations}, <R> = {meanRadius:.2f}",
        'xlabel': "Mode number $q$",
        'ylabel': r"Frequency $\omega$ (iteration inverse)"}

    fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
    ax = plotDispersion(ax, dispersion, frequenciesSorted, **plotOptions)
    #plt.show()
    plt.savefig(rf'{path}dispersion')
    plt.close()

    for q in particularQs:
        plotOptions = {
            'title': rf"Dispersion slice at mode {q} for simulation with $N={N}$, iters = {iterations}",
            'xlabel': r"Frequency $\omega$ (iteration inverse)",
            'ylabel': r"$\langle|h(q,\omega)|^2\rangle$"}

        fig, ax = plt.subplots(constrained_layout=True, figsize = figSize)
        ax = plotDispersionSlice(ax, dispersion[:, q], frequenciesSorted, **plotOptions)
        plt.savefig(rf'{path}dispersion_q{q}')
        plt.close()

def figParams(path, analysisDict, zoom = False):
    complexExpFit = processParameters(analysisDict['complexExpFit'], "byOmega").copy()

    fig, axs = plt.subplots(1, 3, constrained_layout=True, figsize = tuple(1.3*np.array(figSize)))
    fig.suptitle(rf"Fit parameters of $(R_1+i I) e^{{ (i\omega_1-\lambda_1) t }} + (R_1-iI) e^{{ (i\omega_2-\lambda_2) t }}$ for sim (zero = {whichZero})")
    plotOptions = {"xlabel": "mode number $n$"}
    plotParams(axs, qArray, complexExpFit[modeMin:], **plotOptions)

    powerLawCoefs = analysisDict['fitParamsPowerLawCoefs']
    powerLawPowers = analysisDict['fitParamsPowers']
    powerLawFits = [coef*(qArray**power) for coef, power in zip(powerLawCoefs, powerLawPowers)]

    for i in range(7):
        if i <=2:
            axisInd = 0
        elif i ==3 or i ==5:
            axisInd = 1
        elif i ==4 or i==6:
            axisInd = 2
        axs[axisInd].plot(qArray, powerLawFits[i], label=rf'{powerLawCoefs[i]:.2e} $q^{{{fitPowers[i]}}}$')

    axs[0].set_yscale("log")
    axs[1].plot(qArray, qArray*flockSpeed, "--", label=r'$\omega = v_0 q$' )
    for i in range(3):
        axs[i].legend()

    addLabel = ''
    if zoom:
        addLabel = '_zoomed'
        allValues = np.concatenate((powerLawFits[0], powerLawFits[1], powerLawFits[2]), axis=0) #Concatenate all y axis values
        allValues = [v for v in allValues if v > 0] # Remove negative values from allValues because its a loglog plot
        axs[0].set_ylim([min(allValues), max(allValues)])
        allValues = np.concatenate((powerLawFits[3], powerLawFits[5]), axis=0) #Concatenate all y axis values
        axs[1].set_ylim([min(allValues), max(allValues)])
        allValues = np.concatenate((powerLawFits[4], powerLawFits[6]), axis=0) #Concatenate all y axis values
        axs[2].set_ylim([min(allValues), max(allValues)])

    fig.savefig(rf'{path}zero{whichZero}_params{addLabel}')
    #plt.show()
    plt.close()

def makeAllAnalysisPlots(path, analysisDict):  
    np.save(f'{path}zero{whichZero}_analysis.npy', analysisDict)
    print(f"Saved analysis data to {path}. Now making plots.")
    plotPower(path, analysisDict)
    plotSimAutoCorrelations(path, analysisDict)
    makeDispersionPlot(path, analysisDict)
    figParams(path, analysisDict, zoom = False)
    figParams(path, analysisDict, zoom = True)
    print(f"Done making plots for {path}")
#%%% Main part

def combineData(correlations):
    """
    Input: Correlations is a list of nRealizations number of np arrays of shape (nModes, iters) where iters is different for each realization.
    nRealizations here maybe reduced if some runs were too short.
    Combine arrays of different lengths by calculating the mean and standard deviation for each index across all arrays.
    """
    #TODO: Move to fishtools. Make test file to plot to check if it works well
    maxCols = max(arr.shape[1] for arr in correlations)
    means = []
    stds = []

    for col in range(maxCols):
        # Collect slices from all arrays that have this column
        colValues = np.array([arr[:, col] for arr in correlations if arr.shape[1] > col])

        # Compute mean and std along axis=0 (across arrays)
        meanCol = np.mean(colValues, axis=0)
        stdColReal = np.std(colValues.real, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        stdColImag = np.std(colValues.imag, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        # we use ddof=1 for sample std deviation, but if only one realization, we set it to 0

        means.append(meanCol)
        stds.append(stdColReal + 1j*stdColImag)  # Combine real and imaginary stds. In this way of calculating std we are taking real and imag parts to be independent.
    
    meanCorrelationPerQ = np.stack(means, axis=1) #shape = (nModes, maxCols)
    deviationPerQ = np.stack(stds, axis=1) #shape = (nModes, maxCols)
    return meanCorrelationPerQ, deviationPerQ

def launchCompute(seed):
    createFolder(f'{folder}run{seed}')
    temp = params.copy()
    temp['seed'] = seed
    simulator = fishSimulation(temp)

    gen = simulator.simulateContinuous() #create a generator
    with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "wb") as f: #use ab to append
        while True:
            try:
                result = next(gen)
                pickle.dump(result, f)
            except StopIteration as e: #The generator is exhausted
                successBool, endIter, polarizations, millings, nShapes = e.value  # Capture the returned value
                break  # Exit loop when generator is exhausted
    print(f"Final success of run {seed}: {successBool}")
    fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
    fig.suptitle(f"Polarization and milling order parameter of sim: $N={N}$, iters = {iterations}.")
    ax.plot(polarizations, label = "Polarization")
    ax.plot(millings, label = "Milling")
    ax.plot(nShapes, label = "1/(no. of Shapes)")
    if endIter > endClip:
        ax.axvline(endIter - endClip)
    ax.legend()
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Order parameter")
    plt.savefig(f"{folder}run{seed}/{fileName}{seed}_order")
    plt.close()
    return (successBool, endIter)

saveFile = True
if platform=='darwin': #mac
    numRealizations = 12
    nProcesses = min(numRealizations, 8)
else:
    numRealizations = 16
    nProcesses = min(numRealizations, 25)
    saveFile = True

N = 20000
iterations = 20000
print(f"N: {N} & iters: {iterations}")

params = {
    "rr": 1.0, #radius of repulsion zone
    "ro": 6.0, #radius of orientation zone
    "ra": 6.05, #radius of attraction zone
    "dt": 1.0,
    "v0": 0.1, #should always be smaller than rr/dt
    "sigma": 0.15, #strength of noise
    "alpha": np.pi*250/180, #field of perception
    "omega": np.pi*20/180, #max turning speed in radians per unit time
    "L": 2*np.sqrt(N), # twice times the diameter of 100% efficiently packed disks. Increased by 10% to provide more margin for error.
    "N": N,
    "iterations": iterations,
    "alphaParameter": 0.3
}

newF = 'many_run6Apr'
folder = f"../../saves/{newF}/"
createFolder(folder) #makes folder only if it does not already exist


# fileName = f"N{N}_i{iterations}"
fileName = ""

endClip = 200 # clip the last 200 iterations
startClip = 100 # clip the first 100 iterations
if __name__ == '__main__':
    #Run parallel computations
    runParallelBool = False
    if runParallelBool:

        with open(f"{folder}{fileName}params.csv",'w') as f:
            w = csv.writer(f)
            w.writerow(params.keys())
            w.writerow(params.values())
        # Create a pool of processes
        with Pool(processes = nProcesses) as pool:
            # Map the function to the array elements
            healthParametersOfAll = pool.map(launchCompute, list(range(numRealizations))) #use integers 0 to numRealizations as the seed value
            successList, endIters = zip(*healthParametersOfAll)
            # successList = pool.map(launchCompute, list(range(numRealizations))) #use integers 0 to numRealizations as the seed value
            # successList = zip(*healthParametersOfAll)
        with open(f"{folder}{fileName}successes.csv",'w') as f:
            w = csv.writer(f)
            w.writerow(successList) #write the booleans of whether the runs were a success and should be data analysed
            w.writerow(endIters) #Final value of the iteration where run ended
            # w.writerow(millings)

    #Do statistics
    with open(f"{folder}{fileName}params.csv", 'r') as f: #read the proper csv file
        reader = csv.reader(f)
        keys = next(reader)  # Read the first row as keys
        values = next(reader)  # Read the second row as values
        params = dict(zip(keys, values))
    
    statisticsBool = True
    if statisticsBool:
        """ #to load params
        with open(f"{folder}{fileName}params.csv", 'r') as f:
            reader = csv.reader(f)
            keys = next(reader)  # Read the first row as keys
            values = next(reader)  # Read the second row as values
            params = dict(zip(keys, values))
        """
        skipTheseSeeds = []

        with open(f"{folder}{fileName}successes.csv", mode='r') as file:
            reader = csv.reader(file)
            successList = next(reader)
            # endIters = next(reader)
        # successList = [x == "True" for x in successList]
        successList = [True]*numRealizations #initialize all to True
        # endIters = [int(x) for x in endIters]
        shapeAnalysisObjects = []
        for seed in range(numRealizations):
            if seed in skipTheseSeeds:
                successList[seed] = False #artificially eliminate it from analysis
                continue
            # if not successList[seed]:
            #    continue
            shapes = []
            with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "rb") as f:
                try:
                    while True:
                        # Load each object until EOFError is raised
                        position, orient, shape = pickle.load(f)
                        shapes.append(shape)
                except EOFError:
                    pass
            if len(shapes) < 1500:
                print(f"Not enough data in file {seed}")
                successList[seed] = False
                continue
            if len(shapes) == iterations:
                shapes = np.array(shapes[startClip:]) # do not clip the end because run was successful
            else:
                shapes = np.array(shapes[startClip:len(shapes) - endClip])
            shapeAnalysisObjects.append(shapeAnalysis(shapes, dt = 1)) #the analysis object will automatically deduce the iterations from the shape data
            print(f"Done reading file {seed}")

        radii = [analysisObject.computeShapeDeviations() for analysisObject in shapeAnalysisObjects]
        meanRadius = np.mean(radii)
        flockSpeed = params['v0']/meanRadius
        print(f"With mean radius of {meanRadius:.2f}, we can calculate up to {int(2*np.pi*meanRadius)} modes")

        modeMax = 150
        modeMin = 2
        qArray = np.arange(modeMin, modeMax, dtype=float)
        whichZero = 6
        fitModeMin = 20
        fitModeMax = 80
        fitPowers = [-4, -2, 0, 1, 2, 1, 2] #powers for the power law of each fitting parameter

        #Create mean object and perform analysis for mean object
        correlations = [analysisObject.computeCorrelations(modeMax) for analysisObject in shapeAnalysisObjects] #"shape" = (nRealizations, nModes, iters) where iters is different for each realization
        meanCorrelationPerQ, deviationPerQ = combineData(correlations) #both are shape = (nModes, maxIters)

        meanShapeAnalysis = shapeAnalysis()
        meanShapeAnalysis.meanRadius = meanRadius #the only information from real space
        meanShapeAnalysis.buildFromCorrelations(meanCorrelationPerQ, deviationPerQ, modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, dt = 1) #deduces maxIters from the shape of the correlation array
        print("Mean object built")
        
        powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(meanShapeAnalysis.fitParamsPowerLawCoefs, fitPowers)]
        newInits = np.array(powerLawFits).transpose()
        meanShapeAnalysis.buildAfterCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions
        analysisDict = meanShapeAnalysis.prepareAnalysisDict()

        createFolder(f'{folder}average')
        path = f"{folder}average/{fileName}"
        makeAllAnalysisPlots(path, analysisDict)

        #Now for each individual run
        analyzeIndividuallyBool = True
        if analyzeIndividuallyBool:
            count = 0
            for indexLoop in range(numRealizations):
                if not successList[indexLoop]:
                    continue
                print(f"Analyzing run {indexLoop}")
                path = f"{folder}run{indexLoop}/{fileName}"
                shapeAnalysisObjects[indexLoop].buildAfterCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers)
                powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeAnalysisObjects[indexLoop].fitParamsPowerLawCoefs, fitPowers)]
                newInits = np.array(powerLawFits).transpose()
                shapeAnalysisObjects[indexLoop].buildAfterCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions
                analysisDict = shapeAnalysisObjects[indexLoop].prepareAnalysisDict()
                makeAllAnalysisPlots(path, analysisDict)
                count+=1
                
    videoMakeBool = False
    if videoMakeBool: #Make video
        print("Now making video")
        seed = successList.index(True) #first successful run
        # seed = 8
        videoIters = min(2500, iterations)
        videoIters = iterations

        #with open(f"{folder}Params_{filename}.pkl", 'rb') as file:
            #params = pickle.load(file)

        poss= []
        orients = []
        shapes = []
        with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "rb") as f:
            try:
                while True:
                    # Load each object until EOFError is raised
                    position, orient, shape = pickle.load(f)
                    poss.append(position)
                    orients.append(orient)
                    shapes.append(shape)
            except EOFError:
                pass
        print("Done reading file for video making")
        poss = np.array(poss)
        orients = np.array(orients)

        simulationResult = fishSimulationResult(params, poss, orients, shapes)
        path = f"{folder}run{seed}/{fileName}sim{seed}"
        videoOptions = {"fishObject": "quiver", "showShapes": True, "kinematicInfo": True, "videoIters": videoIters}
        simulationResult.makeVideo(path, **videoOptions)
