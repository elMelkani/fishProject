import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import colorsys
from scipy.interpolate import interp1d, RegularGridInterpolator

from fishTools.fileManagement import SHARED_PATH
from fishTools.fitting import findNthZero, findNthZero2, fitPowerLaw
from fishTools.correlation import dispersionCalculation, getCommonInterpolation
from fishTools.plotting import plotDispersionSlice, plotDispersion, plotDispersionPhysical
from dataAnalysis.experimentsTools import getCategoryString, getDictofInfos, addManyPlots, timeCorrelationInterpolator, combinations

def zeroListMaker(correlations, whichZero):
    zeros = [findNthZero2(correlations[ind], whichZero) for ind in np.arange(nQValues)] 
    time = np.array(zeros)/60 #to get time in seconds
    return time**(-1)

figSize = (10.0, 6.0)
# Interpolates in both q and time.

# def getPastelColours(n, pastel_factor = 0.2):
#     """
#     Generate n visually distinct pastel colors.
#     Args:
#         n (int): Number of colors.
#         pastel_factor (float): Between 0 and 1. Higher = lighter pastels.
#     Returns:
#         List of (R, G, B) tuples, each in [0, 1].
#     """
#     cmap = plt.get_cmap('hsv')  #'hsv', 'rainbow', 'nipy_spectral', 'plasma', etc.
#     colours = []
#     colours2 = ['#8dd3c7','#ffffb3','#bebada','#fb8072','#80b1d3','#fdb462','#b3de69','#fccde5','#d9d9d9','#bc80bd','#ccebc5','#ffed6f']
#     colours3 = ['#a6cee3','#1f78b4','#b2df8a','#33a02c','#fb9a99','#e31a1c','#fdbf6f','#ff7f00','#cab2d6','#6a3d9a','#ffff99','#b15928']
#     for i in range(n):
#         hue = i / n  # Evenly spaced hues
#         # Low saturation, high value (brightness)
#         rgb = colorsys.hsv_to_rgb(hue, 0.4, 1.0)
#         # Blend with white to get pastel
#         pastel_rgb = tuple((1.0 - pastel_factor) * c + pastel_factor for c in rgb)
#         colours.append(pastel_rgb)
#     return colours3

colors = ['#a6cee3','#1f78b4','#b2df8a','#33a02c','#fb9a99','#e31a1c','#fdbf6f','#ff7f00','#cab2d6','#6a3d9a','#ffff99','#b15928']

categoryDict = {
    'Year': 2022,
    'Month': 'March',
    'Day': 1  # None means all days
}

boolCorrelation = False
boolSlice = False
boolDispersion = False
boolZeroes = False
boolSingleFit = True

categories = [categoryDict]
for categoryDict in combinations:
    print(f"At category {getCategoryString(categoryDict)}")
    df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/vortices.csv"), sep=';')
    infoDict = getDictofInfos(df, categoryDict, ['correlations', 'meanRadius', 'meanShape', 'tSequence', 'complexExpFit'], whichFit = 'single')
    strings = np.array(infoDict['labelStrings'])
    if len(strings) == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        continue
    gsds = np.array(infoDict['gsds'])
    radiiInMeters = gsds * np.array(infoDict['meanRadius'])
    totalCorrelations = [corrs for corrs in infoDict['correlations']]
    tSequences = infoDict['tSequence']
    complexExpFits = infoDict['complexExpFit']

    interpolators = []
    durationList = []
    qStart = 0 #smallest value allowed for q where all interpolators are well defined. This is 2/radmin
    qEnd = np.inf #largest value allowed for q .... This is 2/radmax.
    for ind, string in enumerate(strings):
        tSequence = tSequences[ind]
        corr = totalCorrelations[ind]
        durationList.append(tSequence[-1])
        modeMax = corr.shape[0]
        r = radiiInMeters[ind]
        interpolator = timeCorrelationInterpolator(corr, tSequence, r)
        interpolators.append(interpolator)
        qStart = max(qStart, 2/r)
        qEnd = min(qEnd, (modeMax - 1)/r)

    print(f"Min q is {qStart} and max q is {qEnd}")
    nQValues = 150
    qValues = np.linspace(qStart, qEnd, nQValues)  # q values to sample at

    sampledPoints = []
    tValueLists = []

    for ind, string in enumerate(strings):
        maxT = durationList[ind]
        tValues = np.linspace(0, maxT, int(maxT) * 60)  # 60 samples/sec
        tValueLists.append(tValues)
        
        X, Y = np.meshgrid(qValues, tValues, indexing='ij')
        points = np.stack([X.ravel(), Y.ravel()], axis=-1)
        Z = interpolators[ind](points).reshape(X.shape)
        sampledPoints.append(Z)

    medianT = np.median(durationList)
    tValues = np.linspace(0, medianT, int(medianT) * 60) # 3. Create a common time base up to the median

    X_common, Y_common = np.meshgrid(qValues, tValues, indexing='ij')
    points_common = np.stack([X_common.ravel(), Y_common.ravel()], axis=-1)

    truncatedSamples = []
    for interpolator in interpolators:
        Z = interpolator(points_common).reshape(X_common.shape)
        truncatedSamples.append(Z)

    # 6. Stack and take the mean
    stacked = np.stack(truncatedSamples, axis=0)  # shape (nInterpolators, nq, nt)
    means = np.nanmean(stacked, axis=0)              # shape (nq, nt)
    realDevs = np.nanstd(stacked.real, axis=0)
    imagDevs = np.nanstd(stacked.imag, axis=0)
    devs = realDevs +1j*imagDevs

    labelsForPanelOne = []
    if categoryDict['Day'] is None:
        labelsForPanelOne = strings.copy()
    else: #include more information if category is a particular day
        for ind, string in enumerate(strings):
            plotLabel = f"{string} [T={durationList[ind]:.0f} s, $\\langle r_0 \\rangle$={radiiInMeters[ind]:.1f} m]"
            labelsForPanelOne.append(plotLabel)
    
    qIndicesForPlot = [0, nQValues//4, nQValues//2, 3*nQValues//4] # four qs taken for plotting

    if boolCorrelation:
        fig, axes = plt.subplots(2, 2, constrained_layout=True, figsize=(13, 13))
        for axInd, ax in enumerate(axes.flat):
            qInd = qIndicesForPlot[axInd]
            ax.set_title(f"Time correlation at $q = {qValues[qInd]:.2f}$ $m^{{-1}}$")
            mean = means[qInd]
            dev = devs[qInd]
            u = findNthZero(tValues, mean, 6) #plot until 6th zero
            
            x_list = [tValues[:u]]*len(strings) #same x values for all
            x_list = [tValues[:u] for tValues in tValueLists]
            y_list = [sample[qInd, :].real[:min(u, sample.shape[1])] for sample in sampledPoints]
            # y_list = [sample[qInd, :].real[:u] for sample in sampledPoints]
            addManyPlots(ax, labelsForPanelOne, x_list, y_list, linestyle ="--")
            ax.plot(tValues[:u], mean[:u].real, label='Mean±1 Std Dev', color='k', linestyle ="-")
            ax.fill_between(tValues[:u], (mean - dev)[:u].real, (mean + dev)[:u].real, alpha=0.3, color='k')
            ax.legend()
        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/timeCorrelation/{getCategoryString(categoryDict)}_corrs.png", dpi = 600, bbox_inches="tight")
        plt.close()

    if boolSlice:
        dispersionSliceFormula = r"$\langle|h(q,\omega)|^2\rangle$"
        plotOptions = {'xlabel': r"Frequency $\omega$ [Hz]"}
        fig, axes = plt.subplots(2, 2, constrained_layout=True, figsize=(13, 13))
        for axInd, ax in enumerate(axes.flat):
            qInd = qIndicesForPlot[axInd]
            ax.set_title(f"Dispersion slice {dispersionSliceFormula} at $q = {qValues[qInd]:.2f}$ $m^{{-1}}$")
            x_list = []
            y_list = []
            for ind, string in enumerate(strings):
                x = sampledPoints[ind][qInd, :]
                y = x.reshape(len(x), 1).T
                dispersionSlice, frequenciesSorted = dispersionCalculation(y, samplingRate = 60, normalizeBy = 'max', fractionToTake = 0.3) #shape is (tMax, qMax)
                x_list.append(frequenciesSorted)
                y_list.append(dispersionSlice)
            addManyPlots(ax, labelsForPanelOne, x_list, y_list, linestyle ="--")
            dispersion, frequenciesSorted = dispersionCalculation(means, samplingRate = 60, normalizeBy = 'max', fractionToTake = 0.3) #shape is (tMax, qMax)
            plotDispersionSlice(ax, dispersion[:,qInd], frequenciesSorted, label = 'Mean', **plotOptions)
            ax.legend()
            ax.set_yscale('log')
        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/dispersion/{getCategoryString(categoryDict)}_slice.png", dpi = 600, bbox_inches="tight")
        plt.close()

    if boolDispersion:
        dispersion, frequenciesSorted = dispersionCalculation(means, samplingRate = 60, normalizeBy = 'area', fractionToTake = 0.3) #shape is (tMax, qMax)
        dispersionFormula = r"$\frac{\langle|h(q,\omega)|^2\rangle}{\sum_\omega \langle|h(q,\omega)|^2\rangle}$"
        plotOptions = {
                'title': f"Dispersion {dispersionFormula} for mean autocorrelation of {getCategoryString(categoryDict)}",
                'xlabel': r"Wave vector $q$ [$m^{-1}$]",
                'ylabel': r"Frequency $\omega$ [Hz]"}
        fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
        ax, im = plotDispersionPhysical(ax, dispersion, frequenciesSorted, waveNumbers = qValues, **plotOptions)
        ax.set_ylim(-2,2)
        ax.axvline(x = 4*np.pi, color='k', linestyle=':')
        fig.colorbar(im, ax=ax)
        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/dispersion/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")
        plt.close()
    
    if boolZeroes:
        zeroToLook = [1,2,3,4]
        fig, axes = plt.subplots(2, 2, constrained_layout=True, figsize=(13, 13))
        for axInd, ax in enumerate(axes.flat):
            z = zeroToLook[axInd]
            ax.set_title(f"Zero number {z}")
            x_list = [qValues]*len(strings) #same x values for all
            y_list = [zeroListMaker(sample, z) for sample in sampledPoints]
            addManyPlots(ax, strings, x_list, y_list, plotKind = "scatter")
            Y = np.array(y_list)
            mean = np.nanmean(Y, axis=0)
            std = np.nanstd(Y, axis=0)
            ax.plot(qValues, mean, label='Mean±1 Std Dev', color='k', linestyle ="-")
            ax.fill_between(qValues, mean - std, mean + std, alpha=0.3, color='k')
            mask = ~ np.isnan(mean)
            coef, power = fitPowerLaw(qValues[mask], mean[mask])
            ax.loglog(qValues, coef * qValues**(power), label = rf"{coef:.2e}$q^{{{power:.2f}}}$", linestyle=':', color='k')
            ax.legend()
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_ylabel(r"Inverse time [s$^{-1}$]")
            ax.set_xlabel(r"Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")
        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/zeros/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")
        plt.close()
    
    if boolSingleFit: 
        x_list = []
        y_lists = [[],[],[]]

        parameterNames = [r"$R$", r"$\omega$", r"$\lambda$"]
        fig, axes = plt.subplots(1, 3, constrained_layout=True, figsize = (18,6))
        fittingFormula = r"$R e^{{ (i\omega-\lambda) t }}$"
        fig.suptitle(f"Fit parameters for {fittingFormula} of category {getCategoryString(categoryDict)}")

        allFitParams = (params[2:] for params in complexExpFits) # remove first two sets of params for each video
        for ind, string in enumerate(strings):
            fitParams = complexExpFits[ind][2:]
            qArray = np.arange(2, fitParams.shape[0]+2)
            xs = qArray/radiiInMeters[ind]
            x_list.append(xs)
            for axInd in range(3):
                # axes[axInd].scatter(xs, fitParams[:,axInd], label = string)
                y_lists[axInd].append(fitParams[:,axInd])
        maxPoints = max(len(arr) for arr in x_list)

        for axInd in range(3):
            addManyPlots(axes[axInd], strings, x_list, y_lists[axInd], plotKind = "scatter")

        for ind, ax in enumerate(axes):
            if True:
                ax.set_yscale('log')
            ax.axvline(x = 4*np.pi, color='k', linestyle='--')
            ax.set_xscale('log')
            ax.set_xlabel("Wave vector $q$ [m$^{-1}$]")
            ax.set_ylabel(f"Fit parameter {parameterNames[ind]}")
            xCommon, Y = getCommonInterpolation(x_list, y_lists[ind], numPoints = 2*maxPoints)
            meanY = np.nanmean(Y, axis=0)
            stdY = np.nanstd(Y, axis=0)
            ax.plot(xCommon, meanY, label='Mean±1 Std Dev', color='k', linestyle ="-")
            ax.fill_between(xCommon, meanY - stdY, meanY + stdY, alpha=0.3, color='k')

            coef1, power1 = fitPowerLaw(xCommon[10:maxPoints//2], meanY[10:maxPoints//2])
            coef2, power2 = fitPowerLaw(xCommon[2*maxPoints//3:], meanY[2*maxPoints//3:])
            # coef2, power2 = fitPowerLaw(xCommon[2*numPoints // 3:-1], mean_y[2*numPoints // 3:-1])

            ax.plot(xCommon, coef1 * xCommon**(power1), label = rf"{coef1:.2e}$q^{{{power1:.2f}}}$", linestyle='--', color='r')
            if ind == 0 or ind ==2:
                ax.plot(xCommon, coef2 * xCommon**(power2), label = rf"{coef2:.2e}$q^{{{power2:.2f}}}$", linestyle='--', color='g')
            ax.legend()
        axes[2].set_ylim(10**(-3), 10)

        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/singleExpFit/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")
