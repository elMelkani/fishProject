#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
import matplotlib as mpl

colors = [
    "#aec6cf", "#ffb347", "#77dd77", "#cfcfc4", "#f49ac2",
    "#b39eb5", "#ff6961", "#c23b22", "#fdfd96", "#836953",
    "#779ecb", "#03c03c", "#f19cbb", "#ffb7ce", "#dea5a4",
    "#cb99c9", "#cbaacb", "#b2fba5", "#ffdac1", "#e0bbe4"
]
pastel20 = ListedColormap(colors, name="pastel20")

# other palettes
husl5  = ListedColormap(sns.color_palette("husl", 5), name="husl5")
husl15 = ListedColormap(sns.color_palette("husl", 15), name="husl15")

# put them into a list; add more here if needed
palettes = [pastel20, husl5, husl15]

singleColumnWidth = 3.375 # in inches
doubleColumnWidth = 7.0 # in inches

def setPlotPaper():
    mpl.rcParams["mathtext.fontset"] = "dejavusans" #stix, stixsans, cm

    sns.set_theme(
        style = "ticks", # "whitegrid",
        context = "paper",  # larger fonts for talk etc
        font_scale=1.2,  
        rc={
            "font.family": "DejaVu Sans", # "sans-serif", "DejaVu Sans"

            "axes.titlesize": 20,
            "axes.labelsize": 8,
            "legend.fontsize": 8,

            "axes.xmargin": 0.03,
            "axes.ymargin": 0.03,

            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            
            "axes.linewidth": 1.0, # edge line width,
            "axes.spines.top": False,
            "axes.spines.right": False,

            "xtick.major.size": 4,
            "ytick.major.size": 2,
            "xtick.minor.size": 2,
            # "ytick.minor.size": 0,
            "ytick.minor.left": False
        }
    )