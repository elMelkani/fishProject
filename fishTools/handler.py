from pathlib import Path
from typing import Union, Dict, Any
import numpy as np
# from .printing import *
import os
import pandas as pd
import re
import datetime
from typing import Union

from fishTools.fileManagement import createFolder
from simulations.analysisClass import shapeAnalysis

class VideoHandler:
    """Handles paths (video IO, metadata, contours, and analysis) for drone recordings."""

    def __init__(self, year: Union[int, float], month: str, day: Union[int, float], number: Union[int, float], version: Union[int, float], N: int, config: bool = True):
        """
        Carefull params must be strictly in the format:
        year: int - 20XX
        month: str - ["February", "March", "November", "December"]
        day: int - [1, 2, 3, ...]
        number: int - [from 0 to 9999]
        version: int - [0, 1, 2, ...]
        N: int - Number of frames used to average while removing the ripples
        """
        self.year = year
        self.month = month
        self.day = f"Day{int(float(day))}"
        self.number = str(int(float(number))).zfill(4)
        self.version = str(int(float(version)))
        self.N = int(float(N))

        self.event_name = Path(f"Abaco_{self.month}_{self.year}")
        # self.path_to_raw_videos = Path("Fish/Data")
        self.path_to_corrected_videos = Path("Maxime/Corrected")

        self.creatorRow = None

        if config:
            self._configure_paths()

    def _configure_paths(self):
        import sys
        # Detect if the user is on a Mac or Linux system to adapt the path
        if sys.platform == "darwin":
            # MacOS
            main_path = Path("/Volumes/Shared Bartololab3/")
        elif sys.platform.startswith("linux"):
            # Linux
            main_path = Path("/partages/Bartololab3/Shared/")
        else:
            raise EnvironmentError("Unsupported operating system. This code is designed for MacOS or Linux. If you are using Windows it's still time to upgrade ;)")
        
        """Configure file paths based on parameters."""
        # path_to_raw_videos = main_path / self.path_to_raw_videos
        path_to_corrected_videos = main_path / self.path_to_corrected_videos
 
        # Configure video path and output directory
        # self.path_to_video = path_to_raw_videos / self.event_name / self.day / f"DJI_{self.number}.MOV"
        self.path_to_save = path_to_corrected_videos / self.event_name / self.day / f"DJI_{self.number}_{self.version}"

    def getDescriptor(self) -> str:
        """Get a string descriptor for the video based on its metadata."""
        return f"{self.year}_{self.month}_{self.day}_Num{self.number}_Ver{self.version}_N{self.N}"
    
    def getShapeObject(self, whichContour): #almost always 'raw_contours'
        """Load contour data and create a shapeAnalysis object."""
        from shapely.geometry import Polygon
        try:
            contourPoints = np.load(self.path_to_save / f"{whichContour}.npy", allow_pickle=True) #shape is (nFrames, nPoints, 2)
            whereToSaveAnalysis = self.path_to_save / f"anal_{whichContour}" 
        except FileNotFoundError:
            print("No contours found")
            return None, None
        createFolder(whereToSaveAnalysis)
        # contourPoints = contourPoints[:, ::-1, :] #reverse the order of points to make it counter-clockwise
        shapes = []
        for contour in contourPoints:
            if contour is None:
                continue
            shapes.append(Polygon(contour))
        shapeObject = shapeAnalysis(shapes = np.array(shapes), correlationData = None, analysisDictionary = None, dt = 1.0/60)
        whereToSaveAnalysis =  str(whereToSaveAnalysis) + "/" #we use it as a string in other places
        return shapeObject, whereToSaveAnalysis

    # def getPlotPath(self, whichContour: str, plotName : str, mode : str | None = None) -> str:
    #     """Get the path to save a specific type of plot."""
    #     if mode is None:
    #         return self.path_to_save / ('anal_' + whichContour) / plotName
    #     else:
    #         return self.path_to_save / ('anal_' + whichContour) / mode / plotName

    # def get_contours(self) -> np.ndarray:
    #     contours = np.load(self.path_to_save / f"raw_contours.npy", allow_pickle=True)
    #     if contours is None:
    #         raise FileNotFoundError(f"Contours file not found: {self.path_to_save / f'raw_contours.npy'}")
    #     return contours

    def get_GSD(self) -> float:
        gsd = np.load(self.path_to_save / "GSD" / f"gsd_mean.npy", allow_pickle=True)
        if gsd is None:
            raise FileNotFoundError(f"GSD file not found: {self.path_to_save / 'GSD' / 'GSD_mean.npy'}")
        return gsd
    
    def save_data(self, filename):
        data = {"year": self.year,
                "month": self.month,
                "day": self.day,
                "number": self.number,
                "version": self.version,
                "N": self.N}
        np.save(filename, data)
        print_success(f"Data saved to {filename}")