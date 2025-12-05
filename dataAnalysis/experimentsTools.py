from itertools import product
import numpy as np
import os
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Polygon

from fishTools.handler import VideoHandler
from fishTools.fileManagement import createFolder
from simulations.analysisClass import shapeAnalysis

def getEvent(df, categoryDict = None, row = None, multiple = False):
    """
    Returns a list of eventX objects based on the provided categoryDict or row.
    """
    if row is not None:
        eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
    elif categoryDict is not None:
        dfFiltered = df.copy()
        for key, value in categoryDict.items():
            dfFiltered = dfFiltered[dfFiltered[key] == value]
        if len(dfFiltered) == 0:
            raise ValueError(f"No event found for {categoryDict}")
        elif len(dfFiltered) > 1:
            if not multiple:
                raise ValueError(f"Multiple events found for {categoryDict}, either activate 'multiple' flag or specify more details: {dfFiltered[['Year', 'Month', 'Day', 'Number', 'Version']]}")
    else:
        raise ValueError("Please provide either categoryDict or index")
    eventList = []
    for _, row in dfFiltered.iterrows(): 
        eventX = VideoHandler(year=row['Year'], month=row['Month'], day=row['Day'], number=row['Number'], version=row['Version'], N=10)
        eventX.creatorRow = row
        eventList.append(eventX)
    return eventList

def getInformation(df, whichContour, mode, categoryDict: dict, list1: list[str], list2: list[str]) -> tuple[dict, dict, bool]:
    """
    df: pandas DataFrame containing metadata of all events
    whichContour: str - type of contour to analyze (e.g., 'raw_contours')
    mode: str - analysis mode (e.g., 'normalizedSingleExp', 'normalizedDoubleExp')
    categoryDict: dict - dictionary specifying the category to filter events (e.g., {'Year': 2023, 'Month': 'March'})
    list1: list of str - list of information keys to retrieve from analysis
    list2: list of str - list of information keys to retrieve from fitting results
    """
    success = True
    dictAnalysisPath = f"anal_{whichContour}/analysis.npy"
    dictFitPath = f"anal_{whichContour}/{mode}/fit.npy"
    infoDict = getDictofInfos(df, categoryDict, list1, dictAnalysisPath)
    if len(list2) != 0:
        fitDict = getDictofInfos(df, categoryDict, list2, dictFitPath)
        if not infoDict['rowIndices'] == fitDict['rowIndices']:
            print(f"Mismatch between the two dicts, we have {infoDict['rowIndices']} and {fitDict['rowIndices']}")
            success = False
            return infoDict, fitDict, success
    else:
        fitDict = {}
    
    if len(infoDict['rowIndices']) == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        success = False

    return infoDict, fitDict, success

def campaignChecker(row, category):
    """ Checks if a row matches the category
    """
    if category.get('School_ID', None) is not None: # first check school ID if given
        if row['School_ID'] != category['School_ID']:
            return False
    if category.get('Year', None) is not None:
        if row['Year'] != category['Year']:
            return False
    if category.get('Month', None) is not None:
        if row['Month'] != category['Month']:
            return False
    if category.get('Day', None) is not None:
        if row['Day'] != category['Day']:
            return False
    return True

def getCategoryString(category): # string to label the category
    if category.get('School_ID', None) is not None: # first check school ID if given
        return '_School_' + str(category['School_ID'])
    string = ''
    if category.get('Year', None) is not None:
        string += str(category['Year'])
    if category.get('Month', None) is not None:
        string += '_' + str(category['Month'])[:3]
    if category.get('Day', None) is not None:
        string += '_' + str(category['Day'])
    if string == '':
        string = 'all'
    return string

def getAllCategories():
    def isValidCombination(combination):
        if combination['Year'] is None and combination['Month'] is not None:
            return False
        if combination['Year'] is None and combination['Day'] is not None:
            return False
        if combination['Month'] is None and combination['Day'] is not None:
            return False
        return True
    years = [2022, 2023, 2024, None]
    months = ['February', 'March', 'November', 'December', None]
    days = [1, 2, 3, 4, 5, None]
    allProducts = [
        {'Year': y, 'Month': m, 'Day': d}
        for y, m, d in product(years, months, days)
    ]
    combinationsDateWise = [x for x in allProducts if isValidCombination(x)]

    schoolIds = [0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 16, 17, 19, 22, 23, 27, 28, 29]
    combinationsSchoolWise = [
        {'School_ID': sid}
        for sid in schoolIds
    ]
    return combinationsDateWise, combinationsSchoolWise

def getLabelString(row, category = None):
    if category is None:
        string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])+"_"+str(row['Number'])+"_"+str(row['Version'])
    elif category.get('School_ID', None) is not None:
        string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])+"_"+str(row['Number'])+"_"+str(row['Version'])
    elif category.get('Year', None) is not None:
        if category.get('Month', None) is not None:
            if category.get('Day', None) is not None:
                string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])+"_"+str(row['Number'])+"_"+str(row['Version'])
            else:
                string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])
        else:
            string = str(row['Month'])[:3]+str(row['Year'])[-2:]
    else:
        string = str(row['Month'])[:3]+str(row['Year'])[-2:]
    return string

def getLabelStrings(df, rowIndices, category = None):
    strings = []
    for ind in rowIndices:
        row = df.iloc[ind]
        string = getLabelString(row, category)
        strings.append(string)
    return strings

def getDictofInfos(df, categoryDict, queries, loadFile, labelOptions = []):
    infoDict = {} 
    for query in queries:
        infoDict[query] = []
    infoDict['rowIndices'] = [] # default entries that will always be loaded
    infoDict['gsds'] = []
    infoDict['eventXs'] = []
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

        # category = categoryDict.copy()
        # if 'Year' in labelOptions:
        #     category['Year'] = row['Year']
        # if 'Month' in labelOptions:
        #     category['Month'] = row['Month']
        # if 'Day' in labelOptions:
        #     category['Day'] = row['Day']

        infoDict['rowIndices'].append(ind)
        infoDict['gsds'].append(row['GSD'])
        infoDict['eventXs'].append(eventX)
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

