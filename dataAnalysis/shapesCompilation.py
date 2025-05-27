import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from scipy import fft

from fishTools.fileManagement import SHARED_PATH
from fishTools.handler import VideoHandler
from fishTools.fitting import fitPowerLaw
from fishTools.correlation import getCommonInterpolation
from dataAnalysis.experimentsTools import getLabelString, getCategoryString, campaignChecker, combinations

categoryDict = {
    'Year': 2022,
    'Month': 'March',
    'Day': 1  # None means all days
}

categories = [categoryDict]
for categoryDict in combinations:
    print(f"At category {getCategoryString(categoryDict)}")
    strings = []
    gsds = []
    radii = []
    meanShapes = []

    df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/vortices.csv"), sep=';')
    for ind, row in df.iterrows():
        if not campaignChecker(row, categoryDict):
            continue
        print(f"Working on row {ind}: Day {row['Day']} {row['Month']} {row['Year']} video {row['Number']} version {row['Version']}")
        eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
        folder = eventX.path_to_save / 'dataAnalysisBackground'
        try:
            analysisDict = np.load(folder / 'analysis.npy', allow_pickle=True).item()
        except FileNotFoundError:
            print("No contours found")
            continue

        strings.append(getLabelString(row, category=categoryDict))
        gsds.append(row['GSD'])
        radii.append(analysisDict['meanRadius'])
        meanShapes.append(analysisDict['meanShape'])
        
    if len(strings) == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        continue

    radiiInMeters = np.array(radii) * np.array(gsds)
    colors = plt.cm.tab10.colors

    fig, axs = plt.subplots(1, 3, constrained_layout=True, figsize = (18, 6))
    fig.suptitle(f"Mean shape $ |\\langle r_n(\\tau) \\rangle_\\tau|^2 $ for {getCategoryString(categoryDict)}")

    # plot raw data
    used_labels = set()
    colorCounter = 0
    qAbsAll = []
    for ind, string in enumerate(strings):
        meanShape = meanShapes[ind]
        meanShapeQs = fft.rfft(meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
        qAbs = np.abs(meanShapeQs)**2
        qAbsAll.append(qAbs)
        if string not in used_labels:
            colorCounter += 1
            if categoryDict['Day'] is not None:
                plotLabel = f"{string} [$\\langle r_0 \\rangle = {radiiInMeters[ind]:.2f}\\,\\mathrm{{m}}$]"
            else:
                plotLabel = f"{string}"
            axs[0].loglog(qAbs, color=colors[colorCounter%len(colors)], label = plotLabel)
            used_labels.add(string)
        else:
            axs[0].loglog(qAbs, color=colors[colorCounter%len(colors)])  # no label

    # now make new data arrays which are scaled properly
    x_list = []
    y_list = []

    used_labels = set()
    colorCounter = 0
    for ind, string in enumerate(strings):
        qAbs = qAbsAll[ind][2:]  # skip the first two modes (n=0,1)
        xs = np.arange(2, qAbs.shape[0] + 2)/radiiInMeters[ind]
        f = interp1d(xs, qAbs, kind='linear')  # or kind='cubic' for smooth curves
        y_at_1 = f(1.0)
        ys = qAbs/y_at_1
        
        x_list.append(xs)
        y_list.append(ys)
        if string not in used_labels:
            colorCounter += 1
            axs[1].loglog(xs, ys, color=colors[colorCounter%len(colors)], label = string)
            used_labels.add(string)
        else:
            axs[1].loglog(xs, ys, color=colors[colorCounter%len(colors)])  # no label

    numPoints = 1000
    xCommon, Y = getCommonInterpolation(x_list, y_list, numPoints = numPoints)
    # Mean and std, ignoring NaNs (from possible extrapolation)
    mean_y = np.nanmean(Y, axis=0)
    std_y = np.nanstd(Y, axis=0)

    idx1 = np.searchsorted(xCommon, 1, side='left') #find where largest q value is
    print(idx1)
    idx2 = np.searchsorted(xCommon, 4*np.pi, side='left') #find where largest q value is
    print(idx2)

    #adjust the ranges below to fit the data
    coef1, power1 = fitPowerLaw(xCommon[idx1:idx2], mean_y[idx1:idx2])
    # coef2, power2 = fitPowerLaw(xCommon[numPoints // 3:numPoints // 2], mean_y[numPoints // 3:numPoints // 2])

    print("Done fitting")

    axs[2].loglog(xCommon, mean_y, label='Mean')
    axs[2].fill_between(xCommon, mean_y - std_y, mean_y + std_y, alpha=0.3, label='±1 Std Dev')
    axs[2].loglog(xCommon, coef1 * xCommon**(power1), label = rf"{coef1:.2e}$q^{{{power1:.2f}}}$", linestyle='--', color='r')
    # axs[2].loglog(xCommon, coef2 * xCommon**(power2), label = rf"{coef2:.2e}$q^{{{power2:.2f}}}$", linestyle='--', color='g')

    axs[0].legend()
    axs[0].set_ylabel(r"$ |\langle r_n(\tau) \rangle_\tau|^2 $")
    axs[0].set_xlabel("Mode number $n$")

    axs[1].axvline(x = 4*np.pi, color='k', linestyle=':')
    axs[1].legend()
    axs[1].set_ylabel(r"$ \frac{|\langle r_q(\tau) \rangle_\tau|^2 }{ |\langle r_1(\tau) \rangle_\tau|^2 }$")
    axs[1].set_xlabel(r"Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

    axs[2].axvline(x = 4*np.pi, color='k', linestyle=':')
    axs[2].legend()
    axs[2].set_ylabel(r"Compilation")
    axs[2].set_xlabel(r"Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

    print("Now saving figure")
    plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/shapes/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")