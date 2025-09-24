import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from analysisClassWelch import shapeAnalysis
from fishTools.fileManagement import createFolder, REPO_PATH, loadDictFromCSV
from fishTools.correlation import normalizedDispersionWelch, dispersionWelchSegments, timeCorrelationWelchSegments, getSegmentsForWelch, timeCorrelationWelch
from fishTools.fitting import fitPowerLaw, processParameters, getFittingFunction, getFit, fitDispersion, normalizedLorentzianGeneral, eqnNormalizedLorentzianGeneral
from fishTools.plotting import addManyPlots, plotAutocorrelations, plotDispersionSlice, getParameterNames

runType = 'saves' # Options: 'saves' and 'savesRect'
newF = 'may14'
seeds = range(12) # 12 for saves and 9 for savesRect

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
    whichZero = 6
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

boolGetCorrelations = True
boolFit = True
# finalPlots = False
plotSomeCorrelations = True
plotSomeDispersions = True
boolDispersionFits = True

seeds = []
# badSeeds = [2,3,4,5,6,7,8,9,10,11]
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

periodMultiple = 16 # how many periods to use for the segment length in welch

path = f"{runFolder}totalWelch_{periodMultiple}/"
createFolder(path) #makes folder only if it does not already exist

speed = float(params['v0'])
meanRadius = np.mean(radii)
print(f"With mean radius of {meanRadius:.2f}, we can calculate up to {int(np.pi*meanRadius)} modes")
modeMax = dictsAnalysis[seeds[0]]['correlations'].shape[0] #all seeds should have the same number of modes
qArray = np.arange(2, modeMax, dtype=float)
characteristicString = f" for run {newF}"

if boolGetCorrelations:

    meanCorrelationPerQ = []
    deviationPerQ = []

    for q in range(modeMax):
        if q == 0:
            periodEstimate = 1000 # arbitrary
        else:
            periodEstimate = int(2*np.pi*meanRadius/(speed*q))
        allSegs = []
        for dict in dictsAnalysis:
            signal = dict['hQs'].T[q]
            segments = getSegmentsForWelch(signal, nSegments = None, nperseg = int(periodMultiple*periodEstimate), overlapFraction = 0.5, window='hann')
            allSegs.extend(segments)

        corr, dev = timeCorrelationWelchSegments(allSegs)
        meanCorrelationPerQ.append(corr)
        deviationPerQ.append(dev)
    
    if plotSomeCorrelations:
        qs = [10,20,30,40,50,80]
        fig, axs = plt.subplots(2, 3, figsize=(18,12), constrained_layout=True)
        plotTitle = f"Time-correlations $C_n(t) = \\langle \\Delta_n(\\tau)\\Delta^*_n(t+\\tau) \\rangle_\\tau${characteristicString}"
        fig.suptitle(plotTitle)

        for axInd, ax in enumerate(axs.flat):
            q = qs[axInd]
            periodEstimate = int(2*np.pi*meanRadius/(speed*q))

            corr, dev = meanCorrelationPerQ[q], deviationPerQ[q]
            tSeq = np.arange(corr.shape[0])
            length = min(3*periodEstimate, corr.shape[0]) # shape of corr is reduced due to welsh
            ax.plot(tSeq[:length], corr.real[:length], label='Re Mean', color = 'black')
            ax.fill_between(tSeq[:length], corr.real[:length] - dev.real[:length], corr.real[:length] + dev.real[:length], alpha =0.25, label='±1 Std Dev', color = 'black')
            ax.set_xlabel(f"Mode {qs[axInd]}")
            ax.legend()

            x_list = []
            y_list = []
            for dict in dictsAnalysis:
                signal = dict['hQs'].T[q]
                corr = timeCorrelationWelch(signal, nSegments = None, nperseg = int(periodMultiple*periodEstimate), overlapFraction = 0.5, window='hann')
                corr = corr/corr[0].real  # Normalize the correlation
                length = min(len(dict['tSequence']), 3*periodEstimate, corr.shape[0]) # shape of corr is reduced due to welsh
                temp = corr[:length]
                y_list.append(temp.real)
                x_list.append(dict['tSequence'][:length])

            addManyPlots(ax, labels, x_list, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
        fig.savefig(f"{path}someCorrelations.png", dpi = 600)
        plt.close()
    
    if boolFit:
        shapeObject = shapeAnalysis(correlationData = (meanCorrelationPerQ, deviationPerQ), dt = 1) #the effective iterations will be deduced from the shape data
        shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
        shapeObject.meanRadius = meanRadius #the only information from real space
        shapeObject.flockSpeed = speed
        shapeObject.characteristicString = characteristicString

        shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = None, mode = mode) 
        powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
        newInits = np.array(powerLawFits).transpose()
        shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode) #use better initial conditions

        # params plot goes here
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
            # for dict in dictsFit:
            #     temp = dict['complexExpFit'][2:]
            #     y_list.append(temp[:,i])
            # addManyPlots(ax, labels, qArrayList, y_list, plotKind = 'scatter', linestyle ="-", alpha = 0.25)
            ax.scatter(qArray, fitParams[:,i], color='black')
            ax.set_xlabel("Mode number $n$")
            ax.set_ylabel(parameterNames[i])
            ax.plot(qArray, powerLawFits[i], label=rf'{shapeObject.fitParamsPowerLawCoefs[i]:.1e} $n^{{{shapeObject.fitParamsPowers[i]:.1f}}}$', linestyle='--')
            ax.legend()

        fig.savefig(f"{path}{mode}Fit.png", dpi = 600)
        plt.close()

        pathFit = os.path.join(path, f"{mode}/")
        createFolder(pathFit)
        shapeObject.figAutoCorrelations(pathFit)

if plotSomeDispersions:
    qs = [10,30,50,80,100,150]
    fig, axs = plt.subplots(2, 3, figsize=(12,8), constrained_layout=True)

    speed = float(params['v0'])
    meanRadius = np.mean(radii)
    print(f"Mean radius: {meanRadius}")

    for axInd, ax in enumerate(axs.flat):
        q = qs[axInd]
        periodEstimate = int(2*np.pi*meanRadius/(speed*q))

        x_list = []
        y_list = []
        allSegs = []
        for dict in dictsAnalysis:
            signal = dict['hQs'].T[q]
            disp, fShifted = normalizedDispersionWelch(signal, samplingRate = 1, nSegments = None, nperseg = int(periodMultiple*periodEstimate), overlapFraction = 0.5, window='hann', normalizeBy = 'max')
            y_list.append(disp)
            x_list.append(fShifted)

            segments = getSegmentsForWelch(signal, nperseg=int(periodMultiple*periodEstimate))
            allSegs.extend(segments)

        addManyPlots(ax, labels, x_list, y_list, plotKind = 'plot', linestyle ="-", alpha = 0.5)
        disp, std, fShifted = dispersionWelchSegments(allSegs, samplingRate = 1, normalizeBy = 'max')
        ax.plot(fShifted, disp, label='Dispersion', color = 'black')

        ax.set_xlabel(f"Mode {qs[axInd]}")
        ax.set_xlim(-0.02, 0.05)
        ax.set_yscale('log')
    fig.savefig(f"{path}someDispersions.png", dpi = 600)
    plt.close()

if boolDispersionFits:
    disps = []
    ffs = []
    fitParams = []
    fitValues = []

    dispersionSliceFormula = r"$\langle|h(q,\omega)|^2\rangle$" 
    xLabel = r"Frequency $\omega$ (iteration inverse)" #TODO: Check if this is off by a factor of 2pi

    counter, until = 0, 0 #tracking for loop
    r, c = 2, 2 #rows and columns
    plotTitle = f"Dispersion slice {dispersionSliceFormula} for {characteristicString}"
    totQs = modeMax - 15
    segLengthMultiple = 15
    while until != -1:
        if counter + r*c < totQs:
            until = counter + r*c
        else: # this is the last plot
            until = -1
        fig, axs = plt.subplots(r, c, constrained_layout=True, figsize=(18,12))
        fig.suptitle(plotTitle)
        for i, ax in enumerate(axs.flat):
            if counter + i < totQs:
                q = 2 + counter + i
                periodEstimate = int(2*np.pi*meanRadius/(speed*q))
                allSegs = []
                for dict in dictsAnalysis:
                    signal = dict['hQs'].T[q]
                    segments = getSegmentsForWelch(signal, nperseg=int(segLengthMultiple*periodEstimate))
                    allSegs.extend(segments)
                disp, std, fShifted = dispersionWelchSegments(allSegs, samplingRate = 1, normalizeBy = 'max')
                disps.append(disp)
                ffs.append(fShifted)

                plotOptions = {
                    'title': f"Mode no. {q}",
                    'xlabel': xLabel,
                    'ylabel': dispersionSliceFormula,
                    'label': f'Welch with segments of {segLengthMultiple} periods'
                    }
                ax, start, end = plotDispersionSlice(ax, disp, fShifted, **plotOptions)
                xxx = np.asarray(fShifted[start:end], dtype=np.float64).flatten()
                yyy = np.asarray(disp[start:end], dtype=np.float64).flatten()
                ax.set_yscale('log')

                guess = [0, 1, 1e-02] if counter == 0 else fitParams[-1]

                fittingParams, _ = fitDispersion(xxx, yyy, guess, func = 'normalizedLorentzianGeneral', diffBy = 'log')
                fitParams.append(fittingParams)
                ax.plot(xxx, normalizedLorentzianGeneral(xxx, *fittingParams), linestyle = ':', label=eqnNormalizedLorentzianGeneral(*fittingParams))
                ax.legend()
            else:
                plt.savefig(f'{path}dispersion_q{q}to{q}')
                plt.close()
                break
        plt.savefig(f'{path}dispersion_q{q}to{q}')
        plt.close()
        counter += r*c

    fitParams = np.array(fitParams)
    fitParams.shape

    fig, axs = plt.subplots(1, 3, figsize=(12,8), constrained_layout=True)

    qArray2 = np.arange(2, fitParams.shape[0] + 2)

    for j, ax in enumerate(axs.flat):
        ax.scatter(qArray2, fitParams[:,j])
        coef, pow = fitPowerLaw(qArray2[5:], fitParams[5:,j], power = None, fixedPower = False, coefPositive = False)
        ax.plot(qArray2, coef * qArray2**pow, linestyle='--', label = f"Fit: {coef:.2f} * q^{pow:.2f}")
        ax.legend()
    plt.savefig(f'{path}dispersion_fits.png')
    plt.close()
"""

meanRadius = np.mean(radii)
shapeObject = shapeAnalysis(correlationData = (mean, dev), dt = 1) #the effective iterations will be deduced from the shape data
shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
shapeObject.meanRadius = meanRadius #the only information from real space
shapeObject.flockSpeed = float(params['v0'])
shapeObject.characteristicString = f" for run {newF}"


qArrayList = [qArray for _ in range(len(dictsAnalysis))]  # Create a list of qArrays for each dict
        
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
"""
