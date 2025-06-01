import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d, RegularGridInterpolator

from fishTools.fileManagement import SHARED_PATH
from fishTools.handler import VideoHandler
from fishTools.fitting import fitPowerLaw
from fishTools.correlation import getCommonInterpolation
from dataAnalysis.experimentsTools import getLabelString, getCategoryString, campaignChecker, combinations

# Interpolates in both q and time.
def getDictofInfos(categoryDict, queries):
    infoDict = {
        'labelStrings' = [],
        'gsds' = []
        }
    for query in queries:
        infoDict[query] = []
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

        infoDicts['labelStrings'].append(getLabelString(row, category=categoryDict))
        infoDicts['gsds'].append(row['GSD'])
        for query in queries:
            infoDict[query].append(analysisDict[query])
    return infoDict

def generatePastelColours(n, pastel_factor = 0.2):
    """
    Generate n visually distinct pastel colors.
    Args:
        n (int): Number of colors.
        pastel_factor (float): Between 0 and 1. Higher = lighter pastels.
    Returns:
        List of (R, G, B) tuples, each in [0, 1].
    """
    colours = []
    colours2 = ['#8dd3c7','#ffffb3','#bebada','#fb8072','#80b1d3','#fdb462','#b3de69','#fccde5','#d9d9d9','#bc80bd','#ccebc5','#ffed6f']
    colours3 = ['#a6cee3','#1f78b4','#b2df8a','#33a02c','#fb9a99','#e31a1c','#fdbf6f','#ff7f00','#cab2d6','#6a3d9a','#ffff99','#b15928']
    for i in range(n):
        hue = i / n  # Evenly spaced hues
        # Low saturation, high value (brightness)
        rgb = colorsys.hsv_to_rgb(hue, 0.4, 1.0)
        # Blend with white to get pastel
        pastel_rgb = tuple((1.0 - pastel_factor) * c + pastel_factor for c in rgb)
        colours.append(pastel_rgb)
    return colours3

def timeCorrelationInterpolator(correlations, tSequence, radiusInMeters):
    modeMax = correlations.shape[0]
    qNumbers = np.arange(2, modeMax) 
    data = correlations[2:,:]  # Exclude the first two columns (q= 0, 1)
    qVals = qNumbers/radiusInMeters
    # Create the interpolation function
    interpFunc = RegularGridInterpolator(
        (qVals, tSequence),  # grid points
        data, # data values
        bounds_error = True,  # raise error for out-of-bounds queries
        fill_value = np.nan            # or np.nan
    )
    return interpFunc

cmap = plt.get_cmap('hsv')  #'hsv', 'rainbow', 'nipy_spectral', 'plasma', etc.
categoryDict = {
    'Year': None,
    'Month': None,
    'Day': None  # None means all days
}

categories = [categoryDict]
for categoryDict in combinations:
    print(f"At category {getCategoryString(categoryDict)}")
    infoDict = getDictofInfos(categoryDict, ['correlations', 'meanRadius', 'tSequence'])
    strings = np.array(infoDict['labelStrings'])
    nSamples = len(strings)
    if nSamples == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        continue
    gsds = np.array(infoDict['gsds'])
    radiiInMeters = gsds * np.array(infoDict['meanRadius'])
    totalCorrelations = [corrs for corrs in infoDict['correlations']]
    tSequences = infoDict['tSequence']

    colors = [cmap(i/nSamples) for i in range(nSamples)]  # sample evenly across the colormap
    colours = getPastelColours(nSamples)

    interpolators = []
    minT = inf #smallest length of sequence
    maxT = 0 #largest length of sequence
    qStart = 0 #smallest value allowed for q where all interpolators are well defined. This is 2/radmin
    qEnd = inf #largest value allowed for q .... This is 2/radmax.
    for ind, string in enumerate(strings):
        tSequence = tSequences[index]
        corr = totalCorrelations[index]
        tt = corr.shape[1] #or length of tSequence
        modeMax = corr.shape[0]
        r = radiiInMeters[index]
        interpolator = timeCorrelationInterpolator(corr, tSequence, r)
        interpolators.append(interpolator)
        minT = min(minT, tt)
        maxT = max(maxT, tt)
        qStart = max(qStart, 2/r)
        qEnd = min(qEnd, modeMax/r)
    
    nQValues = 150
    nTValues = 3000
    qValues = np.linspace(qStart, qEnd, nQValues)  # q values to sample at
    tValues = np.linspace(0. minT, nTValues) # arbitrarily selected number of values.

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
    
    qIndicesForPlot = [0, nQValues//4, nQValues//2, 3*nQValues//4]
    qForPlot = [qValues[i] for i in qIndicesForPlot] # four qs taken for plotting

    fig, axes = plt.subplots(2, 2, constrained_layout=True, figsize=(13, 13))
    for axInd, ax in enumerate(axes.flat):
        qValue = qForPlot[axInd]
        ax.set_title(f"Time correlation at $q = {qValue:.2f}$ $m^{{-1}}$")
        #TODO: make a function of the below logic
        usedLabels = set()
        colourCounter = 0
        for ind, string in enumerate(strings):
            if string in usedLabels:
                ax.plot(tValues, sampledPoints[qIndicesForPlot[axInd], :].real, color = colors[colourCounter], alpha = 0.8, linestyle ="--")
            else:
                if categoryDict['Day'] is not None: #include more information if category is a particular day
                    plotLabel = f"{string} [$\\langle r_0 \\rangle = {radiiInMeters[ind]:.2f}\\,\\mathrm{{m}}$, T=0s]"
                else:
                    plotLabel = f"{string}"
                    ax.plot(tValues, sampledPoints[qIndicesForPlot[axInd], :].real, color = colors[c], label = f"{string} [T = {60:.1f} s, $\\langle r_0 \\rangle$ = {radiiInMeters[ind]:.1f} m]", alpha = 0.8, linestyle ="--")
                    colourCounter += 1
                    usedLabels.add(string)
        ax.plot(tValues, means.real, label='Mean±1 Std Dev', color='k', linestyle ="-")
        ax.fill_between(tValues, (means - devs).real, (means + devs).real, alpha=0.3, color='k')
        ax.legend()

    plt.savefig(f"{SHARED_PATH}Abhijeet/dataAnalysisResults/timeCorrelation/{getCategoryString(categoryDict)}.png", dpi = 600, bbox_inches="tight")

