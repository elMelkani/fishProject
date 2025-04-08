#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
def createFolder(path:str) -> None:
    try:
        os.makedirs(path)
        print(f"The following folder has been created : {path}")
    except FileExistsError:
        pass
    return