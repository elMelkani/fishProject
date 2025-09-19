import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from scipy import fft

import sys
sys.path.append('/Volumes/Home Bartololab3/fishProject')

from fishTools.fileManagement import SHARED_PATH
from fishTools.fitting import fitPowerLaw, getFittingFunction
from fishTools.correlation import getCommonInterpolation
from fishTools.plotting import addManyPlots, getParameterNames
from dataAnalysis.experimentsTools import getCategoryString, getDictofInfos, getAllCategories, getLabelStrings

def getInformation(categoryDict: dict, list1: list[str], list2: list[str]) -> tuple[dict, dict, bool]:
    success = True
    dictAnalysisPath = f"anal_{whichContour}/analysis.npy"
    dictFitPath = f"anal_{whichContour}/{mode}/fit.npy"
    infoDict = getDictofInfos(df, categoryDict, list1, dictAnalysisPath)
    if len(list2) != 0:
        fitDict = getDictofInfos(df, categoryDict, list2, dictFitPath)
        if not infoDict['rowIndices'] == fitDict['rowIndices']:
            print(f"Mismatch between the two dicts, we have {infoDict['rowIndices']} and {fitDict['rowIndices']}")
            success = False
    else:
        fitDict = {}
    
    if len(infoDict['rowIndices']) == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        success = False

    return infoDict, fitDict, success

categoryDict = {
    'Year': 2022,
    'Month': 'March',
    'Day': 1  # None means all days
}

categoryDict = {
    'School_ID': 4
}

df = pd.read_csv(os.path.join(SHARED_PATH, "Abhijeet/csv_files/vorticesAbhijeetToUse.csv"), sep=';')
whichContour = 'raw_contours' # Options: 'raw', 'backgrounded'
mode = 'normalizedSingleExp' #Options: 'doubleExp', 'normalizedDoubleExp', 'singleExp', 'normalizedSingleExp'
combinationsDateWise, combinationsSchoolWise = getAllCategories()

boolPower = False
boolFit = True
boolShapes = False

categories = [categoryDict]
for categoryDict in combinationsSchoolWise: # use combinationsDateWise or combinationsSchoolWise or categories
    print(f"At category {getCategoryString(categoryDict)}")
    
    # POWER
    if boolPower:
        infoDict, _, success = getInformation(categoryDict, ['correlations', 'meanRadius', 'meanShape'], [])
        if not success:
            continue


        gsds = np.array(infoDict['gsds'])
        radiiInMeters = gsds * np.array(infoDict['meanRadius'])
        totalAmps = [corrs[2:,0].real for corrs in infoDict['correlations']]
        totalQArrays = [np.arange(2, amps.shape[0] + 2) for amps in totalAmps]
        strings = np.array(getLabelStrings(df, infoDict['rowIndices'], categoryDict))

        labelsForPanelOne = []
        if categoryDict.get('Day', None) is None and categoryDict.get('School_ID', None) is None: # 
            labelsForPanelOne = strings.copy()
        else: #include more information if category is a particular day
            for ind, string in enumerate(strings):
                plotLabel = f"{string} [$\\langle r_0 \\rangle = {radiiInMeters[ind]:.2f}\\,\\mathrm{{m}}$]"
                labelsForPanelOne.append(plotLabel)

        fig, axs = plt.subplots(1, 3, constrained_layout=True, figsize = (18, 6))
        fig.suptitle(f"Power function $C_n(0) = \\langle \\Delta_n(\\tau)\\Delta^*_n(\\tau) \\rangle_\\tau$ for {getCategoryString(categoryDict)}")

        addManyPlots(axs[0], labelsForPanelOne, totalQArrays, totalAmps, alpha = 0.7)
        # now make new data arrays which are scaled properly
        x_list = []
        y_list = []
        for ind, string in enumerate(strings):
            xs = totalQArrays[ind]/radiiInMeters[ind]
            f = interp1d(xs, totalAmps[ind], kind='linear')  # or kind='cubic' for smooth curves
            y_at_1 = f(1.0)
            ys = totalAmps[ind]/y_at_1
            x_list.append(xs)
            y_list.append(ys)

        addManyPlots(axs[1], strings, x_list, y_list, alpha = 0.7)

        numPoints = 500
        xCommon, Y = getCommonInterpolation(x_list, y_list, numPoints = numPoints)
        # Mean and std, ignoring NaNs (from possible extrapolation)
        mean_y = np.nanmean(Y, axis=0)
        std_y = np.nanstd(Y, axis=0)

        # print(xCommon[numPoints // 3])
        #adjust the ranges below to fit the data
        coef1, power1 = fitPowerLaw(xCommon[10:numPoints // 4], mean_y[10:numPoints // 4])
        coef2, power2 = fitPowerLaw(xCommon[2*numPoints // 3:-1], mean_y[2*numPoints // 3:-1])

        axs[2].loglog(xCommon, mean_y, label='Mean')
        axs[2].fill_between(xCommon, mean_y - std_y, mean_y + std_y, alpha=0.3, label='±1 Std Dev')
        axs[2].loglog(xCommon, coef1 * xCommon**(power1), label = rf"{coef1:.2e}$q^{{{power1:.2f}}}$", linestyle='--', color='r')
        axs[2].loglog(xCommon, coef2 * xCommon**(power2), label = rf"{coef2:.2e}$q^{{{power2:.2f}}}$", linestyle='--', color='g')

        axs[0].set_xscale('log')
        axs[0].set_yscale('log')
        axs[0].legend()
        axs[0].set_ylabel("$C_n(0)$")
        axs[0].set_xlabel("Mode number $n$")

        axs[1].axvline(x = 4*np.pi, color='k', linestyle=':')
        axs[1].set_xscale('log')
        axs[1].set_yscale('log')
        axs[1].legend()
        axs[1].set_ylabel(r"$C_q(0)/C_{1}(0)$")
        axs[1].set_xlabel(r"Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

        axs[2].axvline(x = 4*np.pi, color='k', linestyle=':')
        axs[2].legend()
        axs[2].set_ylabel(r"$\langle C_q(0)/C_{1}(0) \rangle$")
        axs[2].set_xlabel(r"Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/power/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")

    # FIT PARAMETERS
    if boolFit: 
        infoDict, fitDict, success = getInformation(categoryDict, ['meanRadius'], ['complexExpFit', 'fitParamsPowerLawCoefs', 'fitParamsPowers'])
        if not success:
            continue
        complexExpFits = fitDict['complexExpFit']
        gsds = np.array(infoDict['gsds'])
        radiiInMeters = gsds * np.array(infoDict['meanRadius'])
        strings = np.array(getLabelStrings(df, infoDict['rowIndices'], categoryDict))

        parameterNames, _ = getParameterNames(mode)
        nParams = len(parameterNames)
        _, fittingFormula = getFittingFunction([], mode, None) # unpack the list into a tuple

        x_list = []
        y_lists = [[] for _ in range(nParams)] #one list per parameter

        fig, axes = plt.subplots(1, nParams, constrained_layout=True, figsize = (18,6))
        fig.suptitle(f"Fit parameters for {fittingFormula} of category {getCategoryString(categoryDict)}")

        allFitParams = (params[2:] for params in complexExpFits) # remove first two modes for each video
        for ind, string in enumerate(strings):
            fitParams = complexExpFits[ind][2:]
            qArray = np.arange(2, fitParams.shape[0]+2)
            xs = qArray/radiiInMeters[ind]
            x_list.append(xs)
            for axInd in range(nParams):
                # axes[axInd].scatter(xs, fitParams[:,axInd], label = string)
                y_lists[axInd].append(fitParams[:,axInd])
        maxPoints = max(len(arr) for arr in x_list)

        for axInd in range(nParams):
            addManyPlots(axes[axInd], strings, x_list, y_lists[axInd], plotKind = "scatter", alpha = 0.7)

        for ind, ax in enumerate(axes):
            if False:
                ax.set_yscale('log')
            ax.axvline(x = 4*np.pi, color='k', linestyle='--')
            # ax.set_xscale('log')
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
        # axes[2].set_ylim(10**(-3), 10)

        plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/{mode}/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")

    # MEAN SHAPE
    if boolShapes: # not used anymore
        pass
        # fig, axs = plt.subplots(1, 3, constrained_layout=True, figsize = (18, 6))
        # fig.suptitle(f"Mean shape $ |\\langle r_n(\\tau) \\rangle_\\tau|^2 $ for {getCategoryString(categoryDict)}")

        # qAbsAll = []

        # for ind, string in enumerate(strings):
        #     meanShape = meanShapes[ind]
        #     meanShapeQs = fft.rfft(meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
        #     qAbs = np.abs(meanShapeQs)**2
        #     qAbsAll.append(qAbs)
        # totalQArrays2 = [np.arange(qAbs.shape[0]) for qAbs in qAbsAll] # start from zero

        # addManyPlots(axs[0], labelsForPanelOne, totalQArrays2, qAbsAll)

        # # now make new data arrays which are scaled properly
        # x_list = []
        # y_list = []
        # for ind, string in enumerate(strings):
        #     qAbs = qAbsAll[ind][2:]  # skip the first two modes (n=0,1)
        #     xs = np.arange(2, qAbs.shape[0] + 2)/radiiInMeters[ind]
        #     f = interp1d(xs, qAbs, kind='linear')  # or kind='cubic' for smooth curves
        #     y_at_1 = f(1.0)
        #     ys = qAbs/y_at_1
        #     x_list.append(xs)
        #     y_list.append(ys)
        
        # addManyPlots(axs[1], strings, x_list, y_list)

        # numPoints = 1000
        # xCommon, Y = getCommonInterpolation(x_list, y_list, numPoints = numPoints)
        # # Mean and std, ignoring NaNs (from possible extrapolation)
        # mean_y = np.nanmean(Y, axis=0)
        # std_y = np.nanstd(Y, axis=0)

        # idx1 = np.searchsorted(xCommon, 1, side='left') #find where largest q value is
        # idx2 = np.searchsorted(xCommon, 4*np.pi, side='left') #find where largest q value is

        # #adjust the ranges below to fit the data
        # coef1, power1 = fitPowerLaw(xCommon[idx1:idx2], mean_y[idx1:idx2])
        # # coef2, power2 = fitPowerLaw(xCommon[numPoints // 3:numPoints // 2], mean_y[numPoints // 3:numPoints // 2])

        # axs[2].loglog(xCommon, mean_y, label='Mean')
        # axs[2].fill_between(xCommon, mean_y - std_y, mean_y + std_y, alpha=0.3, label='±1 Std Dev')
        # axs[2].loglog(xCommon, coef1 * xCommon**(power1), label = rf"{coef1:.2e}$q^{{{power1:.2f}}}$", linestyle='--', color='r')
        # # axs[2].loglog(xCommon, coef2 * xCommon**(power2), label = rf"{coef2:.2e}$q^{{{power2:.2f}}}$", linestyle='--', color='g')

        # axs[0].legend()
        # axs[0].set_xscale('log')
        # axs[0].set_yscale('log')
        # axs[0].set_ylabel(r"$ |\langle r_n(\tau) \rangle_\tau|^2 $")
        # axs[0].set_xlabel("Mode number $n$")

        # axs[1].axvline(x = 4*np.pi, color='k', linestyle=':')
        # axs[1].set_xscale('log')
        # axs[1].set_yscale('log')
        # axs[1].legend()
        # axs[1].set_ylabel(r"$ \frac{|\langle r_q(\tau) \rangle_\tau|^2 }{ |\langle r_1(\tau) \rangle_\tau|^2 }$")
        # axs[1].set_xlabel(r"Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

        # axs[2].axvline(x = 4*np.pi, color='k', linestyle=':')
        # axs[2].legend()
        # axs[2].set_ylabel(r"Compilation")
        # axs[2].set_xlabel(r"Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

        # print("Now saving figure")
        # plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/shapes/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")
