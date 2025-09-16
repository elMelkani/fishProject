from itertools import product
import numpy as np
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

def getLabelStrings(df, rowIndices, category = None):
    strings = []
    for ind in rowIndices:
        row = df.iloc[ind]
        string = getLabelString(row, category)
        strings.append(string)
    return strings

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

# def getDictofInfos(df, categoryDict, queries, whichFit = 'double', labelOptions = []):
#     infoDict = {
#         'labelStrings': [],
#         'gsds': []
#         }
#     for query in queries:
#         infoDict[query] = []
#     for ind, row in df.iterrows():
#         if not campaignChecker(row, categoryDict):
#             continue
#         print(f"Working on row {ind}: Day {row['Day']} {row['Month']} {row['Year']} video {row['Number']} version {row['Version']}")
#         eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
#         folder = eventX.path_to_save / 'dataAnalysisBackground'
#         if whichFit == 'double':
#             toLoad = folder / 'analysis.npy' #TODO: generalize this
#         elif whichFit == 'single':
#             toLoad = folder / 'singleExp' / 'analysis.npy'
#         else:
#             print("Option not recognized")
#             return 0
#         try:
#             analysisDict = np.load(toLoad, allow_pickle=True).item()
#         except FileNotFoundError:
#             print("No contours found")
#             continue

#         category = categoryDict.copy()
#         if 'Year' in labelOptions:
#             category['Year'] = row['Year']
#         if 'Month' in labelOptions:
#             category['Month'] = row['Month']
#         if 'Day' in labelOptions:
#             category['Day'] = row['Day']

#         infoDict['labelStrings'].append(getLabelString(row, category))
#         infoDict['gsds'].append(row['GSD'])
#         for query in queries:
#             infoDict[query].append(analysisDict[query])
#     return infoDict

def getDictofInfos(df, categoryDict, queries, loadFile, labelOptions = []):
    infoDict = {} 
    for query in queries:
        infoDict[query] = []
    infoDict['rowIndices'] = [] # default entries that will always be loaded
    infoDict['gsds'] = []
    for ind, row in df.iterrows():
        if not campaignChecker(row, categoryDict): # check if this row matches the category
            continue
        print(f"Collecting data from row {ind}: Day {row['Day']} {row['Month']} {row['Year']} video {row['Number']} version {row['Version']}")
        eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
        try:
            analysisDict = np.load(eventX.path_to_save / loadFile, allow_pickle=True).item()
        except FileNotFoundError:
            print("Dict not found")
            continue

        category = categoryDict.copy()
        if 'Year' in labelOptions:
            category['Year'] = row['Year']
        if 'Month' in labelOptions:
            category['Month'] = row['Month']
        if 'Day' in labelOptions:
            category['Day'] = row['Day']

        infoDict['rowIndices'].append(ind)
        infoDict['gsds'].append(row['GSD'])
        for query in queries:
            infoDict[query].append(analysisDict[query])
    return infoDict
            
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