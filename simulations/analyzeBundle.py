import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from analysisClass import shapeAnalysis
from fishTools.fileManagement import createFolder, REPO_PATH, loadDictFromCSV
from fishTools.correlation import combineData, dispersionCalculation
from fishTools.fitting import fitPowerLaw, processParameters, getFittingFunction
from fishTools.plotting import addManyPlots, plotAutocorrelations, plotDispersionSlice, getParameterNames

####CHANGE THESE:
runType = 'savesRect' # Options: 'saves' and 'savesRect'
newF = 'July30Rect'
seeds = range(9) # typically range(12) for 'saves' and range(9) for 'savesRect'

runFolder = os.path.join(REPO_PATH, f"simulations/{runType}/{newF}/")
fileNamePrefix = ""
params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")
df = pd.read_csv(f'{runFolder}analysesManual.csv', sep=',')

mode = 'normalizedDoubleExp'
if mode == 'doubleExp':
    whichZero = 6
    fitModeMin, fitModeMax = 10, 100
    fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
elif mode == 'normalizedDoubleExp':
    whichZero = 5
    fitModeMin, fitModeMax = 10, 100
    fitPowers = [None]*6 # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
elif mode == 'singleExp':
    whichZero = 4
    fitModeMin, fitModeMax = 5, 100
    fitPowers = [None, None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
elif mode == 'normalizedSingleExp':
    whichZero = 4
    fitModeMin, fitModeMax = 5, 100
    fitPowers = [None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.

boolPower = False
boolFit = True
plotDispersionFit = False
plotSomeCorrelations = False
plotSomeDispersions = False

seeds = []
badSeeds = [4,8]
badSeeds = []

dictsAnalysis = []
dictsFit = []

lengths = []
labels = []
radii = []
correlationsToUse = []

for ind, row in df.iterrows():
    seed = int(row['seed'])
    if int(row['goodness']) == 0:
        print(f"Skipping run {seed}")
        continue # bad seed
    if seed in badSeeds:
        print(f"Skipping run {seed}")
        continue # bad seed
    else:
        print(f"Loaded good run {seed} with goodness {row['goodness']}")
        seeds.append(seed)
        path = f"{runFolder}run{seed}/"
        dict = np.load(f'{path}analysis.npy', allow_pickle=True).item()
        dictsAnalysis.append(dict)
        corr = dict['correlations']
        correlationsToUse.append(corr[:,:-200]) # Exclude last 200 time units to avoid noise
        radii.append(dict['meanRadius'])

        lenFloat = len(corr[0])/1000
        label =f's{seed}[{lenFloat:.1f}k]'
        labels.append(label)

        dict = np.load(f'{path}{mode}/zero{whichZero}_analysis.npy', allow_pickle=True).item()
        dictsFit.append(dict)

path = f"{runFolder}total/"
createFolder(path) #makes folder only if it does not already exist

mean, dev = combineData(correlationsToUse) #both are shape = (nModes, maxIters)
modeMax = mean.shape[0]
qArray = np.arange(2, modeMax, dtype=float)
meanRadius = np.mean(radii)
shapeObject = shapeAnalysis(correlationData = (mean, dev), dt = 1) #the effective iterations will be deduced from the shape data
shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
shapeObject.meanRadius = meanRadius #the only information from real space
shapeObject.flockSpeed = float(params['v0'])
shapeObject.characteristicString = f" for run {newF}"
print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes")

qArrayList = [qArray for _ in range(len(dictsAnalysis))]  # Create a list of qArrays for each dict

if boolPower:
    fig, ax = shapeObject.figPower()
    y_list = []
    for dict in dictsAnalysis:
        temp = dict['correlations'][2:,0]
        y_list.append(temp.real)
    
    addManyPlots(ax, labels, qArrayList, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
    ax.legend()
    ax.minorticks_on()
    ax.tick_params(which='minor', labelbottom=False, labelleft=False)
    fig.savefig(f"{path}power.png", dpi = 600)
    plt.close()
        
shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = None, mode = mode) 
powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
newInits = np.array(powerLawFits).transpose()
shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode) #use better initial conditions

if plotSomeCorrelations: #TODO Use welch to combine
    qs = [10,20,30,40,50,80]
    fig, axs = plt.subplots(2, 3, figsize=(18,12), constrained_layout=True)
    plotTitle = f"Time-correlations $C_n(t) = \\langle \\Delta_n(\\tau)\\Delta^*_n(t+\\tau) \\rangle_\\tau${shapeObject.characteristicString}"
    fig.suptitle(plotTitle)
    correlations = shapeObject.correlations[qs]
    deviations = shapeObject.correlationDeviations[qs]
    fittedTimes = shapeObject.fittedTimes[qs]
    fitters = np.array(shapeObject.fittingFunctions)[qs]

    plotUntils = np.minimum(shapeObject.iterations*np.ones(fittedTimes.shape[0]), 1.3*fittedTimes).astype(int) #minimum should not be larger than self.iterations
    # plotOptions = {'deviations': shapeObject.correlationDeviations[qs].real}
    # plotAutocorrelations(axs.flat, shapeObject.tSequence, correlations.real, fittedTimes, fitters, plotUntils, 800, **plotOptions)
    for axInd, ax in enumerate(axs.flat):
        q = qs[axInd]

        end = plotUntils[axInd]
        tS = shapeObject.tSequence[:end]
        corr = correlations[axInd][:end].real
        ax.plot(tS, corr, color='black', label='Re Mean object')
        # ax.plot(tS, fitters[axInd][:end].real*corr.real[0], color='red', linestyle='--', label="Re fit")
        ax.fill_between(tS, corr - deviations[axInd][:end].real, corr + deviations[axInd][:end].real, color="black", alpha=0.2, label="±1 Std Dev")

        x_list = []
        y_list = []
        for dict in dictsAnalysis:
            length = min(len(dict['tSequence']), plotUntils[axInd])
            temp = dict['correlations'][q][:length]*corr.real[0]/dict['correlations'][q][0].real
            y_list.append(temp.real)
            x_list.append(dict['tSequence'][:length])

        addManyPlots(ax, labels, x_list, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
        
        ax.set_xlabel(f"Mode {qs[axInd]}")
        ax.legend()

    fig.savefig(f"{path}someCorrelations.png", dpi = 600)
    plt.close()

if plotSomeDispersions:
    meanCut = shapeObject.correlations[:90,:3000]
    qs = [10,20,30,40,50,80]
    (dispersionMean, frequenciesSortedMean) = dispersionCalculation(shapeObject.correlations, samplingRate = 1, normalizeBy = "max", fractionToTake = 0.4)
    fig, axs = plt.subplots(2, 3, figsize=(18,12), constrained_layout=True)
    for axInd, ax in enumerate(axs.flat):
        q = qs[axInd]
        x_list = []
        y_list = []
        for dict in dictsAnalysis:
            corr = dict['correlations']
            dispersionSlice, frequenciesSorted = dispersionCalculation(corr[q,:].reshape(1, -1), samplingRate = 1, normalizeBy='max', fractionToTake = 0.3) #shape is (tMax, qMax)
            y_list.append(dispersionSlice)
            x_list.append(frequenciesSorted)
        addManyPlots(ax, labels, x_list, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
        ax.set_title(f"Mode {qs[axInd]}")
        plotDispersionSlice(ax, dispersionMean[:,q], frequenciesSortedMean, label = 'Mean', plotstyle = 'k-', epsilon = 0.0005)
        ax.legend()
        ax.set_yscale("log")
    fig.savefig(f"{path}someDispersions.png", dpi = 600)
    plt.close()

if plotDispersionFit:
    parameterNames = [r'$\omega_0$', r'm', r'$\gamma$']
    eqn = r"$\sim 1/(|\omega - \omega_0|^{{m}} + \gamma^{{m}})$"
    fig, axes = plt.subplots(1, 3, constrained_layout=True, figsize=(18, 6))
    fig.suptitle(f"Fit parameters for dispersion {eqn}{shapeObject.characteristicString}")
    shapeObject.plotMeanSpeed(axes.flat[0], qArray)
    for i in range(3):
        ax = axes.flat[i]

        x_list = []
        y_list = []
        for seed, dict in enumerate(dictsAnalysis):
            temp = dict['dispersionFitParams']
            if seed == 0 and i ==0:
                # print(temp.keys())
                pass
            # if seed == 9:
            #     continue
            paramsTot = np.array(temp['naive'])
            if i == 0:
                paramsTot[:,i] = paramsTot[:,i]*2*np.pi # manually fixing factor of 2*pi when converting frequency to angular frequency.
            y_list.append(paramsTot[:,i])
        addManyPlots(ax, labels, qArrayList, y_list, plotKind = 'scatter', linestyle ="-", alpha = 0.25)
        # coef, power = fitPowerLaw(qArray, paramsTot[:,i])
        # ax.plot(qArray, coef * qArray**power, linestyle='--', label= rf"{coef:.1e}$n^{{{power:.1f}}}$")
        ax.legend()
        ax.set_xlabel("Mode number $n$")
        ax.set_ylabel(parameterNames[i])
    fig.savefig(f"{path}dispersion_fits.png", dpi = 600)
    plt.close()

if boolFit:
    parameterNames, _ = getParameterNames(mode)
    fitParams = processParameters(shapeObject.complexExpFitParams, "byOmega", mode).copy()
    fitParams = fitParams[2:]  # Exclude the first two modes
    _, fittingFormula = getFittingFunction([], mode, *fitParams[0]) # unpack the list into a tuple
    powerLawFits = [coef*(qArray**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]

    if mode == 'normalizedSingleExp':
        fig, axes = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 6))
        shapeObject.plotMeanSpeed(axes.flat[0], qArray)
    elif mode == 'normalizedDoubleExp':
        fig, axes = plt.subplots(2, 3, constrained_layout=True, figsize=(18, 12))
        shapeObject.plotMeanSpeed(axes.flat[2], qArray)
        shapeObject.plotMeanSpeed(axes.flat[4], qArray)
    fig.suptitle(f"Fit parameters for {fittingFormula}{shapeObject.characteristicString}")
    for i in range(len(parameterNames)):
        ax = axes.flat[i]

        x_list = []
        y_list = []
        for dict in dictsFit:
            temp = dict['complexExpFit'][2:]
            y_list.append(temp[:,i])
        addManyPlots(ax, labels, qArrayList, y_list, plotKind = 'scatter', linestyle ="-", alpha = 0.25)
        ax.scatter(qArray, fitParams[:,i], color='black')
        ax.set_xlabel("Mode number $n$")
        ax.set_ylabel(parameterNames[i])
        ax.plot(qArray, powerLawFits[i], label=rf'{shapeObject.fitParamsPowerLawCoefs[i]:.1e} $q^{{{shapeObject.fitParamsPowers[i]:.1f}}}$', linestyle='--')
        ax.legend()

    fig.savefig(f"{path}{mode}Fit.png", dpi = 600)
    plt.close()

    path = os.path.join(path, f"{mode}/")
    createFolder(path)
    shapeObject.figAutoCorrelations(path)
    analysisDict = shapeObject.prepareAnalysisDict()
    np.save(f'{path}zero{whichZero}_{mode}_analysis.npy', analysisDict)
    analysisDict = shapeObject.prepareFitDict()
    np.save(f'{path}zero{whichZero}_{mode}_fit.npy', analysisDict)
    print(f"Saved analysis data to {path}.")

# fig, axes = plt.subplots(2, 3, constrained_layout=True, figsize=(18, 12))
# fittingFormula = r"$(R_1+i I) e^{{ (i\omega_1-\lambda_1) t }} + (R_1-iI) e^{{ (i\omega_2-\lambda_2) t }}$"
# fig.suptitle(f"Fit parameters for {fittingFormula}{shapeObject.characteristicString}")
# parameterNames = [r"$R$", r"I", r"$\omega_1$", r"$\lambda_1$", r"$\omega_2$", r"$\lambda_2$"]

# shapeObject.plotMeanSpeed(axes.flat[2], qArray)
# shapeObject.plotMeanSpeed(axes.flat[4], qArray)
# for i in range(6):
#     ax = axes.flat[i]

#     x_list = []
#     y_list = []
#     for dict in dictsFit:
#         temp = dict['complexExpFit'][2:]
#         y_list.append(temp[:,i])
#     addManyPlots(ax, labels, qArrayList, y_list, plotKind = 'scatter', linestyle ="-", alpha = 0.25)
#     ax.scatter(qArray, fitParams[:,i], color='black')
#     ax.legend()
#     ax.set_xlabel("Mode number $n$")
#     ax.set_ylabel(parameterNames[i])

#     powerLawFits = [coef*(qArray**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
#     ax.plot(qArray, powerLawFits[i], label=rf'{shapeObject.fitParamsPowerLawCoefs[i]:.1e} $q^{{{shapeObject.fitParamsPowers[i]:.1f}}}$', linestyle='--')
#     ax.legend()
