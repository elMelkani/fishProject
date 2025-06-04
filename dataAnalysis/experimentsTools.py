from itertools import product
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

from fishTools.handler import VideoHandler

def getLabelString(row, category = None):
    if category is None:
        string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])+"_"+str(row['Number'])+"_"+str(row['Version'])
    elif category['Year'] is not None:
        if category['Month'] is not None:
            if category['Day'] is not None:
                string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])+"_"+str(row['Number'])+"_"+str(row['Version'])
            else:
                string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])
        else:
            string = str(row['Month'])[:3]+str(row['Year'])[-2:]
    else:
        # string = str(row['Year'])
        string = str(row['Month'])[:3]+str(row['Year'])[-2:]
    return string

def getCategoryString(category):
    string = ''
    if category['Year'] is not None:
        string += str(category['Year'])
    if category['Month'] is not None:
        string += '_' + str(category['Month'])[:3]
    if category['Day'] is not None:
        string += '_' + str(category['Day'])
    if string == '':
        string = 'all'
    return string

def campaignChecker(row, category):
    if category['Year'] is not None:
        if row['Year'] != category['Year']:
            return False
    if category['Month'] is not None:
        if row['Month'] != category['Month']:
            return False
    if category['Day'] is not None:
        if row['Day'] != category['Day']:
            return False
    return True

def isValidCombination(combination):
    if combination['Year'] is None and combination['Month'] is not None:
        return False
    if combination['Year'] is None and combination['Day'] is not None:
        return False
    if combination['Month'] is None and combination['Day'] is not None:
        return False
    return True

def getDictofInfos(df, categoryDict, queries, whichFit = 'double'):
    infoDict = {
        'labelStrings': [],
        'gsds': []
        }
    for query in queries:
        infoDict[query] = []
    for ind, row in df.iterrows():
        if not campaignChecker(row, categoryDict):
            continue
        print(f"Working on row {ind}: Day {row['Day']} {row['Month']} {row['Year']} video {row['Number']} version {row['Version']}")
        eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
        folder = eventX.path_to_save / 'dataAnalysisBackground'
        if whichFit == 'double':
            toLoad = folder / 'analysis.npy'
        elif whichFit == 'single':
            toLoad = folder / 'singleExp' / 'analysis.npy'
        else:
            print("Option not recognized")
            return 0
        try:
            analysisDict = np.load(toLoad, allow_pickle=True).item()
        except FileNotFoundError:
            print("No contours found")
            continue

        infoDict['labelStrings'].append(getLabelString(row, category=categoryDict))
        infoDict['gsds'].append(row['GSD'])
        for query in queries:
            infoDict[query].append(analysisDict[query])
    return infoDict

def addManyPlots(ax, labels, xs, ys, plotKind = 'plot', linestyle ="-"):
    usedLabels = set()
    colorCounter = 0
    for i, label in enumerate(labels):
        if label not in usedLabels:
            colorCounter += 1
            usedLabels.add(label)
            plotLabel = label
        else:
            plotLabel = None  # no label
        if plotKind == 'plot':
            ax.plot(xs[i], ys[i], color = colors[colorCounter], label = plotLabel, linestyle = linestyle) 
        elif plotKind == 'scatter':
            ax.scatter(xs[i], ys[i], color = colors[colorCounter], label = plotLabel, linestyle = linestyle)
            
def timeCorrelationInterpolator(correlations, tSequence, radiusInMeters):
    modeMax = correlations.shape[0]
    qNumbers = np.arange(2, modeMax) 
    data = correlations[2:,:]  # Exclude the first two columns (q= 0, 1)
    boolNormalize = True
    if boolNormalize:
        dataNormalized = data/ data[:,[0]] # divide by t = 0 value
    qVals = qNumbers/radiusInMeters
    # Create the interpolation function
    interpFunc = RegularGridInterpolator(
        (qVals, tSequence),  # grid points
        dataNormalized, # data values
        bounds_error = False,  # DO NOT raise error for out-of-bounds queries
        fill_value = np.nan            # or np.nan
    )
    return interpFunc

years = [2022, 2023, 2024, None]
months = ['February', 'March', 'November', 'December', None]
days = [1, 2, 3, 4, 5, None]
allProducts = [
    {'Year': y, 'Month': m, 'Day': d}
    for y, m, d in product(years, months, days)
]
combinations = [x for x in allProducts if isValidCombination(x)]

colors = plt.cm.tab10.colors
colors = ['#a6cee3','#1f78b4','#b2df8a','#33a02c','#fb9a99','#e31a1c','#fdbf6f','#ff7f00','#cab2d6','#6a3d9a','#ffff99','#b15928']