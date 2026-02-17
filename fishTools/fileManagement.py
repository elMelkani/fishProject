#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from sys import platform 
import getpass 
import csv
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Determine whether the code is run from local (Mac) or remote machine (Linux)
if platform == 'darwin':
    home_path = "/Volumes/Home Bartololab3/"
    SHARED_PATH = "/Volumes/Shared Bartololab3/"
    remoteBool = False
else:
    home_path = f"/partages/Bartololab3/Homes/{getpass.getuser()}/"
    SHARED_PATH = "/partages/Bartololab3/Shared/"
    remoteBool = True

REPO_PATH = os.path.join(home_path, "fishProject") # Absolute path to repository

def createFolder(path:str) -> None:
    try:
        os.makedirs(path)
        print(f"The following folder has been created : {path}")
    except FileExistsError:
        pass
    return

def writeRowsToCSV(filePath:str, rows, writeMode = 'w') -> None:
    with open(filePath, writeMode) as f:
        w = csv.writer(f)
        for row in rows:
            w.writerow(row)
    return

def loadDictFromCSV(filePath:str) -> dict:
    with open(filePath, 'r') as f:
        reader = csv.reader(f)
        keys = next(reader)  # Read the first row as keys
        values = next(reader)  # Read the second row as values
        return dict(zip(keys, values))

# def readSimulationPickle(filePath:str, endIter = np.inf) -> tuple:
#     poss= []
#     orients = []
#     shapes = []
#     counter = 0
#     with open(filePath, "rb") as f:
#         try:
#             while True:
#                 position, orient, shape = pickle.load(f)
#                 poss.append(position)
#                 orients.append(orient)
#                 shapes.append(shape)
#                 counter += 1
#                 if counter > endIter:
#                     break
#         except EOFError:
#             pass
#     return poss, orients, shapes

def readSimulationPickle(filePath:str, endIter = np.inf) -> tuple:
    if endIter == -1: #another way to specify that we want to read the whole file
        endIter = np.inf
    data = []
    counter = 0
    with open(filePath, "rb") as f:
        try:
            while True:
                data.append(pickle.load(f))
                counter += 1
                if counter > endIter:
                    break
        except EOFError:
            pass

    n = len(data[0])  # each row has n number of objects in tuple
    r = len(data) # number of rows

    lists = [[None] * r for _ in range(n)]
    for j, row in enumerate(data):
        for i, val in enumerate(row):
            lists[i][j] = val
    
    if n == 3:
        return (lists[0], lists[1], lists[2],) # typically poss, orients, shapes
    elif n == 4:
        return (lists[0], lists[1], lists[2], lists[3],)

def figureSaver(fig, axes, name):
    fig.savefig(name)
    plt.close(fig)