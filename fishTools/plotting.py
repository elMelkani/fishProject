#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
import math
import seaborn as sns

def giveSecondAxis(ax, scalingFactor, xlabel = None, logScale = False):
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    if logScale:
        ax2.set_xscale("log")
    x_min, x_max = ax.get_xlim()

    # Define custom tick positions manually (within log space)
    ticks = ax.get_xticks()
    ticks = ticks[(ticks > x_min) & (ticks < x_max)]  # exclude boundaries
    if len(ticks) > 0:
        ticks = ticks[ticks != max(ticks)] # Remove the maximum element in ticks

    custom_tick = 4 * np.pi/scalingFactor #2 pi divided by a 50 cm fish
    if x_min < custom_tick < x_max:     # Add custom tick (if in range)
        ticks = np.append(ticks, custom_tick)
    ticks = np.unique(np.sort(ticks))
    ax2.set_xticks(ticks)
    labels = []
    for t in ticks:
        if np.isclose(t, custom_tick, rtol=1e-2):
            labels.append(r"$4\pi$")
        else:
            labels.append(f"{t * scalingFactor:.2f}")  # scientific for log scale
    ax2.set_xticklabels(labels)
    if xlabel is not None:
        ax2.set_xlabel(xlabel)
    return ax2

def getParameterNames(mode = 'doubleExp'):
    """
    Returns the names of the parameters for the given mode.
    """
    if mode == 'doubleExp':
        parameterNames = [r"$R_1$", r"$R_2$", r"I", r"$\omega_1$", r"$\lambda_1$", r"$\omega_2$", r"$\lambda_2$"]
        bag = [[0,1,2], [3,5], [4,6]] #indices of parameters to plot in each axis
    elif mode == 'normalizedDoubleExp':
        parameterNames = [r"$R$", r"I", r"$\omega_1$", r"$\lambda_1$", r"$\omega_2$", r"$\lambda_2$"]
        bag = [[0,1], [2,4], [3,5]]
    elif mode == 'singleExp':
        parameterNames = [r"$R$", r"$\omega$", r"$\lambda$"]
        bag = [[0], [1], [2]]
    elif mode == 'normalizedSingleExp':
        parameterNames = [r"$\omega$", r"$\lambda$"]
        bag = [[0], [1]]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return parameterNames, bag

def plotParams(axes, qRange, fitParams, **kwargs):
    """
    Plots the fit parameters of a sum of 2 exponential fit.

    Parameters:
        axes: Three axis objects one which to plot.
        qRange: Range of q values which may be mode numbers or wavevectors
        fitParams: fitting parameters
    Returns:
        axes for further manipulation
    """
    parameterNames = [r"$R_1$", r"$R_2$", r"I", r"$\omega_1$", r"$\lambda_1$", r"$\omega_2$", r"$\lambda_2$"]
    # colors = ['b', 'r', 'y']

    ax = axes.flat[0]
    ax.scatter(qRange, fitParams[:,0], label=parameterNames[0])
    ax.scatter(qRange, fitParams[:,1], label=parameterNames[1])
    ax.scatter(qRange, fitParams[:,2], label=parameterNames[2])
    ax.legend(scatterpoints=1, loc='upper right')

    ax = axes.flat[1]
    ax.scatter(qRange, fitParams[:,3], label=parameterNames[3])
    ax.scatter(qRange, fitParams[:,5], label=parameterNames[5])
    ax.legend(scatterpoints=1, loc='upper left')

    ax = axes.flat[2]
    ax.scatter(qRange, fitParams[:,4], label=parameterNames[4])
    ax.scatter(qRange, fitParams[:,6], label=parameterNames[6])
    ax.legend(scatterpoints=1, loc='upper left')

    for k, val in kwargs.items():
        if k == "xlabel":
            for outerind, ax in enumerate(axes.flat):
                ax.set_xlabel(val)
    return axes

def plotParams2(axes, qRange, fitParams, mode = 'doubleExp', **kwargs):
    """
    Plots the fitting parameters of fits on autocorrelations.

    Parameters:
        axes: Three axis objects one which to plot.
        qRange: Range of q values which may be mode numbers or wavevectors
        fitParams: fitting parameters
    Returns:
        axes for further manipulation
    """
    parameterNames, bag = getParameterNames(mode)

    for axInd, indicesForAxis in enumerate(bag):
        for paramInd in indicesForAxis:
            axes.flat[axInd].scatter(qRange, fitParams[:,paramInd], label=parameterNames[paramInd])

    for k, val in kwargs.items():
        if k == "xlabel":
            for outerind, ax in enumerate(axes.flat):
                ax.set_xlabel(val)
    return axes

def plotAutocorrelation(ax, tSequence, correlation, fittedTime = None, fitter = None, pointsToPlot = None, **kwargs):
    # I should put pointsToPlot default to 1000
    """
    Plots a single autocorrelation(t) array along with possible fits

    Parameters:
        ax: axis object on which to plot
        tSequence: np array of time points to be plotted on x axis
        correlation: complex-valued np array
        fittedTime: The point of time until which sequence was taken to be fitted
        pointsToPlot: Since correlation can be a very dense np array, we skip every pointsToPlot number of points making plotting faster without visible changes to plot.
    Returns:
        axis object for further manipulation
    """
    if pointsToPlot is not None:
        n = math.ceil(len(tSequence)/pointsToPlot)
        tSequence = tSequence[::n]
        correlation = correlation[::n]
        fitter = fitter[::n]
        if fittedTime is not None:
            fittedTime = int(fittedTime/n)

    if "deviations" in kwargs.keys():
        labelR = "Real part ±1 Std Dev of real part"
        labelI = "Imag part ±1 Std Dev of imag part"
    else:
        labelR = "Real part"
        labelI = "Imag part"
    ax.plot(tSequence, np.real(correlation), color='blue', label= labelR)
    ax.plot(tSequence, np.imag(correlation), color='red', label=labelI)
    if fitter is not None:
        ax.plot(tSequence, np.real(fitter), color='green', linestyle='--', label="Real fit")
        ax.plot(tSequence, np.imag(fitter), color='orange', linestyle='--', label="Imag fit")
        if fittedTime is not None:
            ax.axvline(tSequence[int(fittedTime)], color='green', alpha =.8,  lw=1.)
    ax.legend()
    
    for k, val in kwargs.items():
        if k == "xlabel":
            ax.set_xlabel(val)
        if k == "ylabel":
            ax.set_ylabel(val)
        if k == "title":
            ax.set_title(val)
        if k == "deviations":
            if pointsToPlot is not None:
                val = val[::n]
            ax.fill_between(tSequence, correlation.real - val.real, correlation.real + val.real, color="b", alpha=0.1, label="±1 Std Dev of real part")
            ax.fill_between(tSequence, correlation.imag - val.imag, correlation.imag + val.imag, color="r", alpha=0.1, label="±1 Std Dev of imag part")
        if k == "verticalLines": #plot vertical lines
            for xPoint, style in val:
                ax.axvline(xPoint, **style)
    return ax

#TODO: in the future provide only dt and not tSequence since correlations may be of different lengths.
def plotAutocorrelations(axes, dt, correlations, fittedTimes = None, fitters = None, plotUntils = None, pointsToPlot = None, deviations = None, **kwargs):
    """
    Plots many autocorrelation(t) arrays along with possible fits

    Parameters:
        axes: list of axis objects on which to plot
        See definition of plotAutocorrelation for more
    Returns:
        axes objects for further manipulation
    """
    for i, ax in enumerate(axes):

        if i >= len(correlations): #we were given more axes than we have data
            break
        end = -1 #temporary value of plotUntil
        k2 = kwargs.copy()

        if plotUntils is not None:
            end = plotUntils[i]
        if deviations is not None: #add deviations to the dict to be passed
            k2["deviations"] = deviations[i][:end]
        tS = np.linspace(0, correlations[i].shape[0]*dt, correlations[i].shape[0], endpoint = False) #array of time points will have same size as iterations
        if fittedTimes is None or fitters is None:
            ax = plotAutocorrelation(ax, tS[:end], correlations[i][:end], pointsToPlot, **k2)
        else:
            ax = plotAutocorrelation(ax, tS[:end], correlations[i][:end], fittedTimes[i], fitters[i][:end], pointsToPlot, **k2)

    return axes

def plotDispersion(ax, dispersion, frequenciesSorted, **kwargs):

    tMax = dispersion.shape[0] #ie the total number of iterations
    sns.heatmap(dispersion, cmap = 'plasma', cbar=True, ax=ax) #inferno and plasma is also a good choice

    xticks = ax.get_xticks()
    stride = max(len(xticks) // 6, 1)  # show ~6 x-ticks max
    ax.set_xticks(xticks[::stride])

    d = 30 # yRange would be -tMax//d to tMax//d
    mid = tMax // 2
    indices =  [mid, mid + tMax // d, mid - tMax // d, mid + tMax // (2*d), mid - tMax//(2*d)]
    y_labels = [f"{label:.2f}" for label in frequenciesSorted[indices]]
    ax.set_yticks(ticks = indices, labels = y_labels)
    plt.ylim(tMax//2 - tMax//d, tMax//2 + tMax//d)

    for k, val in kwargs.items():
        if k == "xlabel":
            ax.set_xlabel(val)
        if k == "ylabel":
            ax.set_ylabel(val)
        if k == "title":
            ax.set_title(val)
    return ax

def plotDispersionPhysical(ax, dispersion, frequenciesSorted, waveNumbers = None, **kwargs):
    if waveNumbers is None:
        modeMax = dispersion.shape[1]
        waveNumbers = np.arange(modeMax)
    extentArray = [waveNumbers[0], waveNumbers[-1], frequenciesSorted[0], frequenciesSorted[-1]]
    im = ax.imshow(dispersion, aspect='auto', origin='lower', extent = extentArray, cmap='plasma') #viridis
    for k, val in kwargs.items():
        if k == "xlabel":
            ax.set_xlabel(val)
        if k == "ylabel":
            ax.set_ylabel(val)
        if k == "title":
            ax.set_title(val)
    return ax, im

def getRelevantRange(slice, epsilon = 0.001):
    tMax = len(slice) #ie the total number of iterations
    peakCenter = np.argmax(slice)
    peak = slice[peakCenter]
    for i in range(tMax):
        if slice[i] > epsilon*peak:
            break
    start = i

    for i in range(tMax):
        if slice[-i] > epsilon*peak:
            break
    end = tMax - i
    return start, end - 1 

def plotDispersionSlice(ax, dispersionSlice, frequenciesSorted, label = None, plotstyle = 'k-', epsilon = 0.005, **kwargs):
    ax.plot(frequenciesSorted, dispersionSlice, plotstyle, label=label)
    start, end = getRelevantRange(dispersionSlice, epsilon)
    ax.set_xlim(frequenciesSorted[start], frequenciesSorted[end])
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.minorticks_on()
    for k, val in kwargs.items():
        if k == "xlabel":
            ax.set_xlabel(val)
        if k == "ylabel":
            ax.set_ylabel(val)
        if k == "title":
            ax.set_title(val)
    return ax, start, end

def addManyPlots(ax, labels, xs, ys, **kwargs):
    numUnique = len(set(labels))
    colorPalette = sns.color_palette("husl", numUnique)
    usedLabels = set()
    colorCounter = -1 # will become 0 with the first iteration

    # define default values for plotting options
    plotKind = 'plot'
    linestyle = '-'
    alpha = 1.0
    for k, val in kwargs.items():
        if k == "plotKind":
            plotKind = val
        elif k == "linestyle":
            linestyle = val
        elif k == 'alpha':
            alpha = val
        elif k == "xlabel":
            ax.set_xlabel(val)
        elif k == "ylabel":
            ax.set_ylabel(val)
        elif k == "colorPalette":
            colorPalette = val
    for i, label in enumerate(labels):
        if label not in usedLabels:
            colorCounter += 1
            usedLabels.add(label)
            plotLabel = label
        else:
            plotLabel = None  # no label
        if plotKind == 'plot':
            ax.plot(xs[i], ys[i], color = colorPalette[colorCounter % len(colorPalette)], label = plotLabel, linestyle = linestyle, alpha = alpha, zorder=-1) 
        elif plotKind == 'scatter':
            ax.scatter(xs[i], ys[i], color = colorPalette[colorCounter % len(colorPalette)], label = plotLabel, linestyle = linestyle, alpha = alpha, zorder=-1)

# colors = plt.cm.tab10.colors
# colors = ['#a6cee3','#1f78b4','#b2df8a','#33a02c','#fb9a99','#e31a1c','#fdbf6f','#ff7f00','#cab2d6','#6a3d9a','#ffff99','#b15928']
# colorsHUSL = sns.color_palette("husl", 20)

from fishTools.correlation import getCommonInterpolation
from scipy.interpolate import interp1d
from fishTools.correlation import getCommonInterpolation
from scipy.interpolate import interp1d

def plotPower(axis, infoDict, dataSpec, minSeries = 39, **kwargs):
    """
    Plots power spectra from infoDict on given axis.
    dataSpec: dictionary with specifications for data processing
        Possible keys:
            'yCutoff': float, cutoff value for y-axis (amplitude) in pixels (original data)
            'scaleToMeters': bool, whether to scale amplitudes to meters
            'qCutoff': float, cutoff value for x-axis (mode number / radius) in 1/meters
            'plotInWavenumbers'
            'shiftVertically': bool, whether to shift curves vertically to make them lie on top of each other
            'fitPowerLaw': bool, whether to fit a power law to the averaged data
    kwargs: Gets passed to addManyPlots for further customization
    """

    gsds = np.array(infoDict['gsds'])
    radiiInMeters = gsds * np.array(infoDict['meanRadius'])
    totalAmps = [corrs[2:,0].real for corrs in infoDict['correlations']]
    totalModeNumbers = [np.arange(2, amps.shape[0] + 2) for amps in totalAmps] #inhomogeneous lengths
    strings = np.array(infoDict['strings']) 

    dataToGiveBack = {}

    for k, val in dataSpec.items():
        if k == "yCutoff":
            cutoff = val
            for j, amps in enumerate(totalAmps):
                for i in range(len(amps)):
                    if amps[i] < cutoff: # signal less than half a pixel
                        totalAmps[j] = amps[:i]
                        totalModeNumbers[j] = totalModeNumbers[j][:i]
                        break
        elif k == 'scaleToMeters' and val: # scales amplitudes to meters.
            for j in range(len(totalAmps)):
                totalAmps[j] = totalAmps[j]*gsds[j]**2
        elif k == 'qCutoff':
            qCutoff = val # typically 2*pi for wavelengths of double the fish size and fish size being 50 cm.
            for j, amps in enumerate(totalAmps):
                maxModeNumber = int(np.ceil(qCutoff * radiiInMeters[j]))
                if maxModeNumber > len(amps):
                    continue
                else:
                    i = maxModeNumber - 1 # mode numbers start at 2; include the maxModeNumber
                    totalAmps[j] = amps[:i]
                    totalModeNumbers[j] = totalModeNumbers[j][:i]
            pass
        elif (k == 'plotInWavenumbers' and val) and not (k == 'shiftVertically' and val):
            x_list = []
            y_list = []
            for ind, string in enumerate(strings):
                xs = totalModeNumbers[ind]/radiiInMeters[ind]
                x_list.append(xs)
            totalModeNumbers = x_list ####################.    IMPORTANT: changing totalModeNumbers to x_list here
        elif k == 'shiftVertically' and val:
            x_list = []
            y_list = []
            for ind, string in enumerate(strings):
                xs = totalModeNumbers[ind]/radiiInMeters[ind]
                f = interp1d(xs, totalAmps[ind], kind='linear')  # or kind='cubic' for smooth curves
                y_at_1 = f(1.0)
                ys = totalAmps[ind]/y_at_1 # first do naive shift
                ys = totalAmps[ind]
                x_list.append(xs)
                y_list.append(ys)

            numPoints = 500
            xCommon, Y = getCommonInterpolation(x_list, y_list, numPoints = numPoints, minSeries = 1)
            mean_y = np.nanmean(Y, axis=0) # mean of everything
            iterFn = interp1d(xCommon, mean_y, kind = 'linear', bounds_error=False, fill_value = np.nan)

            scales = []
            for xs, ys in zip(x_list, y_list):
                logy = np.log(ys)

                y_ref = iterFn(xs) # to compare with and rescale towards
                logy_ref = np.log(y_ref)

                # Optimal multiplicative factor
                log_alpha = np.mean(logy_ref - logy)
                alpha = np.exp(log_alpha)

                scales.append(alpha)

            # Now rescale your curves
            totalModeNumbers = x_list ####################.    IMPORTANT: changing totalModeNumbers to x_list here
            totalAmps = [alpha * ys for ys, alpha in zip(y_list, scales)]
        elif k == 'fitPowerLaw' and val:
            numPoints = 500
            xCommon, Y = getCommonInterpolation(totalModeNumbers, totalAmps, numPoints = numPoints, minSeries = minSeries)
            mean_y = np.nanmean(Y, axis=0)
            std_y = np.nanstd(Y, axis=0)
            dataToGiveBack['xCommon'] = xCommon
            dataToGiveBack['mean_y'] = mean_y
            dataToGiveBack['std_y'] = std_y
    
    addManyPlots(axis, strings, totalModeNumbers, totalAmps, **kwargs)
    axis.set_xscale('log')
    axis.set_yscale('log')
    return axis, dataToGiveBack