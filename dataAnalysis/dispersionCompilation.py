import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import colorsys
from scipy.interpolate import interp1d, RegularGridInterpolator

from fishTools.fileManagement import SHARED_PATH
from fishTools.fitting import findNthZero2
from fishTools.correlation import dispersionCalculation
from fishTools.plotting import plotDispersionSlice, plotDispersion, plotDispersionPhysical
from dataAnalysis.experimentsTools import getCategoryString, getDictofInfos, addManyPlots, combinations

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

def timeCorrelationInterpolator(correlations, tSequence, radiusInMeters):
    modeMax = correlations.shape[0]
    qNumbers = np.arange(2, modeMax) 
    data = correlations[2:,:]  # Exclude the first two columns (q= 0, 1)
    dataNormalized = data/ data[:,[0]] # divide by t = 0 value
    qVals = qNumbers/radiusInMeters
    # Create the interpolation function
    interpFunc = RegularGridInterpolator(
        (qVals, tSequence),  # grid points
        dataNormalized, # data values
        bounds_error = True,  # raise error for out-of-bounds queries
        fill_value = np.nan            # or np.nan
    )
    return interpFunc

colors = ['#a6cee3','#1f78b4','#b2df8a','#33a02c','#fb9a99','#e31a1c','#fdbf6f','#ff7f00','#cab2d6','#6a3d9a','#ffff99','#b15928']

categoryDict = {
    'Year': 2022,
    'Month': 'March',
    'Day': 3  # None means all days
}

boolCorrelation = True
boolSlice = True
boolDispersion = True

categories = [categoryDict]
for categoryDict in combinations:
    print(f"At category {getCategoryString(categoryDict)}")
    df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/vortices.csv"), sep=';')
    infoDict = getDictofInfos(df, categoryDict, ['correlations', 'meanRadius', 'meanShape', 'tSequence'])
    strings = np.array(infoDict['labelStrings'])
    if len(strings) == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        continue
    gsds = np.array(infoDict['gsds'])
    radiiInMeters = gsds * np.array(infoDict['meanRadius'])
    totalCorrelations = [corrs for corrs in infoDict['correlations']]
    tSequences = infoDict['tSequence']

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
    tValues = np.linspace(0, min(durationList), int(min(durationList))*60) # 20 samples per second

    # Create meshgrid (note the order: meshgrid returns X and Y as matrices)
    X, Y = np.meshgrid(qValues, tValues, indexing='ij')  # shape (nQValues, nTValues)
    # Stack the coordinates to shape (nx*ny, 2) for the interpolator
    points = np.stack([X.ravel(), Y.ravel()], axis=-1)

    sampledPoints = []
    for ind, string in enumerate(strings):
        # Sample the interpolator at these points
        Z = interpolators[ind](points)
        # Reshape the output back to a 2D array
        Z = Z.reshape(X.shape)  # shape (nx, ny)
        # Now Z[i,j] gives the interpolated value at (qValues[i], tValues[j])
        sampledPoints.append(np.array(Z))
    
    stacked = np.stack(sampledPoints, axis=0)
    means = np.mean(stacked, axis=0)
    realDevs = np.std(stacked.real, axis=0)
    imagDevs = np.std(stacked.imag, axis=0)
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
            u = findNthZero2(tValues, mean, 6) #plot until 6th zero
            
            x_list = [tValues[:u]]*len(strings) #same x values for all
            y_list = [sample[qInd, :].real[:u] for sample in sampledPoints]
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
            dispersion, frequenciesSorted = dispersionCalculation(means, samplingRate = 60, normalizeBy = 'max', fractionToTake = 0.5) #shape is (tMax, qMax)
            plotDispersionSlice(ax, dispersion[:,qInd], frequenciesSorted, label = 'Mean', **plotOptions)
            ax.legend()
            ax.set_yscale('log')
        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/dispersion/{getCategoryString(categoryDict)}_slice.png", dpi = 600, bbox_inches="tight")
        plt.close()

    if boolDispersion:
        dispersion, frequenciesSorted = dispersionCalculation(means, samplingRate = 60, normalizeBy = 'area', fractionToTake = 0.5) #shape is (tMax, qMax)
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