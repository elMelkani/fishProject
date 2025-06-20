import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import constr
from sympy import plot

import init_phycalc
from analysisClass import shapeAnalysis
from fishTools.fileManagement import createFolder, REPO_PATH, loadDictFromCSV
from fishTools.correlation import combineData, dispersionCalculation
from fishTools.fitting import fitPowerLaw
from fishTools.plotting import addManyPlots, plotAutocorrelations, plotDispersionSlice

newF = 'may14'
seeds = range(12)
runFolder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
fileNamePrefix = ""
params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")

mode = 'singleExp'
if mode == 'doubleExp':
    whichZero = 6
    fitModeMin, fitModeMax = 10, 130
    fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
elif mode == 'singleExp':
    whichZero = 4
    fitModeMin, fitModeMax = 5, 130
    fitPowers = [None, None, None]

boolPower = False
boolSingleExp = False
finalPlots = False
plotAllCorrelations = False

seeds = []
dicts = []
df = pd.read_csv(f'{runFolder}analyses.csv', sep=',')
for ind, row in df.iterrows():
    seed = int(row['seed'])
    if int(row['goodness']) == 0:
        print(f"Skipping run {seed}")
        continue # bad seed
    else:
        print(f"Good seed {seed} with goodness {row['goodness']}")
        seeds.append(seed)
        path = f"{runFolder}run{seed}/{mode}/"
        dict = np.load(f'{path}zero{whichZero}_analysis.npy', allow_pickle=True).item()
        dicts.append(dict)

path = f"{runFolder}total/"
createFolder(path) #makes folder only if it does not already exist

correlationsToUse = []
radii = []
labels = []
for i, dict in enumerate(dicts):
    corr = dict['correlations']
    correlationsToUse.append(corr)
    radii.append(dict['meanRadius'])
    lenFloat = len(corr[0])/1000
    label = f's{seeds[i]}[{lenFloat:.1f}k]'
    labels.append(label)

mean, dev = combineData(correlationsToUse) #both are shape = (nModes, maxIters)
modeMax = mean.shape[0]
qArray = np.arange(2, modeMax, dtype=float)
meanRadius = np.mean(radii)
shapeObject = shapeAnalysis(correlationData = (mean, dev), dt = 1) #the effective iterations will be deduced from the shape data
shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
shapeObject.meanRadius = meanRadius #the only information from real space
print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes")

shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = None, mode = mode) 
powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
newInits = np.array(powerLawFits).transpose()
shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode) #use better initial conditions
shapeObject.characteristicString = f" for run {newF}"

qArrayList = [qArray for _ in range(len(dicts))]  # Create a list of qArrays for each dict

if boolPower:
    fig, ax = shapeObject.figPower()
    y_list = []
    for dict in dicts:
        temp = dict['correlations'][2:,0]
        y_list.append(temp.real)
    
    addManyPlots(ax, labels, qArrayList, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
    ax.legend()
    ax.minorticks_on()
    ax.tick_params(which='minor', labelbottom=False, labelleft=False)
    fig.savefig(f"{path}power.png", dpi = 600)
    plt.close()

if boolSingleExp:
    fig, axes = shapeObject.figParamsSingle(float(params['v0']))
    for i in range(3):
        x_list = []
        y_list = []
        for dict in dicts:
            temp = dict['complexExpFit'][2:]
            y_list.append(temp[:,i])
    
        addManyPlots(axes[i], labels, qArrayList, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
        axes[i].legend()
    # axes[2].set_yscale('log')
    # axes[2].set_xscale('log')
    fig.savefig(f"{path}singleExpFit.png", dpi = 600)
    plt.close()

if plotAllCorrelations:
    qs = [10,20,30,40,50,80]
    fig, axs = plt.subplots(2, 3, figsize=(18,12), constrained_layout=True)
    plotTitle = f"Time-correlations $C_n(t) = \\langle \\Delta_n(\\tau)\\Delta^*_n(t+\\tau) \\rangle_\\tau${shapeObject.characteristicString}"
    fig.suptitle(plotTitle)
    correlations = shapeObject.correlations[qs]
    deviations = shapeObject.correlationDeviations[qs]
    fittedTimes = shapeObject.fittedTimes[qs]
    fitters = np.array(shapeObject.fittingFunctions)[qs]

    plotUntils = np.minimum(shapeObject.iterations*np.ones(fittedTimes.shape[0]), 1.8*fittedTimes).astype(int) #minimum should not be larger than self.iterations
    plotOptions = {'deviations': shapeObject.correlationDeviations[qs].real}
    # plotAutocorrelations(axs.flat, shapeObject.tSequence, correlations.real, fittedTimes, fitters, plotUntils, 800, **plotOptions)
    for axInd, ax in enumerate(axs.flat):
        q = qs[axInd]
        x_list = []
        y_list = []
        for dict in dicts:
            length = min(len(dict['tSequence']), plotUntils[axInd])
            temp = dict['correlations'][q][:length]
            y_list.append(temp.real)
            x_list.append(dict['tSequence'][:length])

        addManyPlots(ax, labels, x_list, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
        end = plotUntils[axInd]
        tS = shapeObject.tSequence[:end]
        corr = correlations[axInd][:end].real
        ax.plot(tS, corr, color='black', label='Re Mean object')
        ax.plot(tS, fitters[axInd][:end].real, color='red', linestyle='--', label="Re fit")
        ax.fill_between(tS, corr - deviations[axInd][:end].real, corr + deviations[axInd][:end].real, color="black", alpha=0.2, label="±1 Std Dev")
        ax.set_xlabel(f"Mode {qs[axInd]}")
        ax.legend()

    fig.savefig(f"{path}someCorrelations.png", dpi = 600)
    plt.close()

meanCut = shapeObject.correlations[:90,:3000]
qs = [10,20,30,40,50,80]
(dispersionMean, frequenciesSortedMean) = dispersionCalculation(shapeObject.correlations, samplingRate = 1, normalizeBy = "area", fractionToTake = 1)
fig, axs = plt.subplots(2, 3, figsize=(18,12), constrained_layout=True)
for axInd, ax in enumerate(axs.flat):
    q = qs[axInd]
    x_list = []
    y_list = []
    for dict in dicts:
        corr = dict['correlations']
        dispersionSlice, frequenciesSorted = dispersionCalculation(corr[q,:].reshape(1, -1), samplingRate = 1, normalizeBy='area', fractionToTake = 0.3) #shape is (tMax, qMax)
        y_list.append(dispersionSlice)
        x_list.append(frequenciesSorted)
    addManyPlots(ax, labels, x_list, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
    ax.set_title(f"Mode {qs[axInd]}")
    plotDispersionSlice(ax, dispersionMean[:,q], frequenciesSortedMean, label = 'Mean', plotstyle = 'k-', epsilon = 0.0005)
    ax.legend()
    ax.set_yscale("log")
fig.savefig(f"{path}someDispersions.png", dpi = 600)
plt.close()

if finalPlots:
    shapeObject.figAutoCorrelations(path)
    shapeObject.figDispersion(path, normalizeBy = 'area')
    shapeObject.figDispersion(path, normalizeBy = 'max')



# analysisDict = shapeObject.prepareAnalysisDict()
# np.save(f'{path}zero{whichZero}_analysis.npy', analysisDict)
# print(f"Saved analysis data to {path}.")