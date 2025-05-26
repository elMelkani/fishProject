
from itertools import product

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

years = [2022, 2023, 2024, None]
months = ['February', 'March', 'November', 'December', None]
days = [1, 2, 3, 4, 5, None]
allProducts = [
    {'Year': y, 'Month': m, 'Day': d}
    for y, m, d in product(years, months, days)
]
combinations = [x for x in allProducts if isValidCombination(x)]