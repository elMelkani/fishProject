#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from sys import platform 
import getpass 
import csv

# Determine whether the code is run from local (Mac) or remote machine (Linux)
if platform=='darwin':
    home_path = "/Volumes/Home Bartololab3/"
    SHARED_PATH = "/Volumes/Shared Bartololab3/"
else:
    home_path = f"/partages/Bartololab3/Homes/{getpass.getuser()}/"
    SHARED_PATH = "/partages/Bartololab3/Shared/"

# Absolute path to repository
REPO_PATH = os.path.join(home_path, "fishProject")

def createFolder(path:str) -> None:
    try:
        os.makedirs(path)
        print(f"The following folder has been created : {path}")
    except FileExistsError:
        pass
    return

def writeRowsToCSV(filePath:str, rows) -> None:
    with open(filePath, 'w') as f:
        w = csv.writer(f)
        for row in rows:
            w.writerow(row)
    return