import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

from fishTools.fileManagement import SHARED_PATH
from fishTools.handler import VideoHandler
from fishTools.fitting import fitPowerLaw
from dataAnalysis.experimentsTools import getCategoryString, getDictofInfos, combinations

categoryDict = {
    'Year': None,
    'Month': None,
    'Day': None
}

categories = [categoryDict]
for categoryDict in categories:
    print(f"At category {getCategoryString(categoryDict)}")
    df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/vortices.csv"), sep=';')
    infoDict = getDictofInfos(df, categoryDict, ['rRaw', 'meanRadius', 'meanShape'], whichFit = 'single', labelOptions=['Year', 'Month']) 
    strings = np.array(infoDict['labelStrings'])
    if len(strings) == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        continue
    gsds = np.array(infoDict['gsds'])
    radii = np.array(infoDict['meanRadius'])
    radiiInMeters = gsds * radii
    meanShapes = infoDict['meanShape']
    rRaws = infoDict['rRaw']

    # r2ValuesTypical2 = []

    r2ValuesMean = []
    r2ValuesTypical = []
    for j, meanShape in enumerate(meanShapes):
        meanShapeQs = fft.rfft(meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
        qAbs = np.abs(meanShapeQs)
        r2ValuesMean.append(qAbs[2])
        rRaw = rRaws[j]
        movingTerms = 0
        for i in range(rRaw.shape[0]):
            rQs = fft.rfft(rRaw[i], norm='forward')
            # movingSumAbs += np.abs(rQs[2])**2
            movingTerms += np.abs(rQs[2])**2/ np.abs(rQs[0])**2
        r2ValuesTypical.append(movingTerms/rRaw.shape[0]) # divide by time to average


    r2ValuesMean = np.array(r2ValuesMean)
    # toPlot = r2ValuesMean/(radii)
    toPlot = np.sqrt(np.array(r2ValuesTypical))

    idx = np.argsort(radiiInMeters)
    x_sorted = radiiInMeters[idx]
    y_sorted = toPlot[idx]
    labels_sorted = np.array(strings)[idx]

    # Extract month prefixes
    months = [s for s in labels_sorted]
    unique_months = np.unique(months)

    # Assign colors
    cmap = plt.get_cmap("tab20", len(unique_months))  # tab20 or any other
    color_map = {m: cmap(i) for i, m in enumerate(unique_months)}

    # Plot
    fig, ax = plt.subplots(constrained_layout=True, figsize = (14, 9))
    fig.suptitle("Anisotropy")

    for m in unique_months:
        mask = np.array(months) == m
        ax.scatter(x_sorted[mask], y_sorted[mask], c=[color_map[m]], label=m)

    ax.set_xlabel(r"Radii $\langle r_0 \rangle$ [m]")
    # ax.set_ylabel(r"$|\langle r_2 \rangle|/\langle r_0 \rangle$")
    ax.set_ylabel(r"$ \sqrt{ \langle \frac{|r_2|^2}{|r_0|^2} \rangle }$")
    ax.legend(title="Campaign")

    plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/anisotropy2.png", dpi = 600, bbox_inches="tight")

