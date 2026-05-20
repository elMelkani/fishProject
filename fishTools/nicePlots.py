#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np
import matplotlib.colors as mcolors
from cycler import cycler
# from IPython.display import display_html, HTML
from pathlib import Path

# --------------------------------------------------------------

class myColorObject: # random stuff that may be useful
    
    def __init__(self):
        colors = [
            "#aec6cf", "#ffb347", "#77dd77", "#cfcfc4", "#f49ac2",
            "#b39eb5", "#ff6961", "#c23b22", "#fdfd96", "#836953",
            "#779ecb", "#03c03c", "#f19cbb", "#ffb7ce", "#dea5a4",
            "#cb99c9", "#cbaacb", "#b2fba5", "#ffdac1", "#e0bbe4"
        ]
        self.pastel20 = mcolors.ListedColormap(colors, name="pastel20")

        # other palettes
        self.husl5  = mcolors.ListedColormap(sns.color_palette("husl", 5), name="husl5")
        self.husl15 = mcolors.ListedColormap(sns.color_palette("husl", 15), name="husl15")

        self.singleColumnWidth = 3.375 # in inches
        self.doubleColumnWidth = 7.0 # in inches

# --------------------------------------------------------------
def get_cmap_categories():
    cmap_categories = {
        "Perceptually Uniform Sequential": ['viridis', 'plasma', 'inferno', 'magma', 'cividis'],
        "Sequential": ['Greys', 'Purples', 'Blues', 'Greens', 'Oranges', 'Reds',
                       'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu',
                       'GnBu', 'PuBu', 'YlGnBu', 'PuBuGn', 'BuGn', 'YlGn'],
        "Sequential (2)": ['binary', 'gist_yarg', 'gist_gray', 'gray', 'bone',
                           'pink', 'spring', 'summer', 'autumn', 'winter', 'cool',
                           'Wistia', 'hot', 'afmhot', 'gist_heat', 'copper'],
        "Diverging": ['PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu', 'RdYlBu',
                      'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic'],
        "Cyclic": ['twilight', 'twilight_shifted', 'hsv'],
        "Qualitative": ['Pastel1', 'Pastel2', 'Paired', 'Accent', 'Dark2', 'Set1',
                        'Set2', 'Set3', 'tab10', 'tab20', 'tab20b', 'tab20c'],
        "Miscellaneous": ['flag', 'prism', 'ocean', 'gist_earth', 'terrain',
                          'gist_stern', 'gnuplot', 'gnuplot2', 'CMRmap',
                          'cubehelix', 'brg', 'gist_rainbow', 'rainbow',
                          'jet', 'turbo', 'nipy_spectral', 'gist_ncar'],
        "Seaborn": ['rocket', 'mako', 'icefire', 'vlag', 'flare', 'crest'],
        "Denis": ['denis_cyc', 'denis_seq', 'denis_div', 'francois', 'camille', 'stephane', 'maxime']
    }
    return cmap_categories

def create_cyclic_colormap(num_colors=256):
    name = 'denis_cyc'
    if not name in mpl.colormaps:
        colors_rgb = np.array([
            [92,  81, 163],  # blue
            [20, 226, 133],  # green
            [254, 220, 135], # yellow
            [241,  18,  71], # red
            [92,  81, 163]   # back to blue
        ]) / 255.0
        colormap = np.array([np.interp(np.linspace(0, 1, num_colors),
                                       np.linspace(0, 1, len(colors_rgb)),
                                       colors_rgb[:, i])
                                       for i in range(3)]).T
        # shift it, from green to green here
        colormap = np.roll(colormap, shift=-int(0.25*num_colors), axis=0)
        # register it
        cmap=mcolors.ListedColormap(colormap, name=name)
        mpl.colormaps.register(cmap=cmap)


def create_diverging_colormap(num_colors=256):
    name = 'denis_div'
    if not name in mpl.colormaps:

        cmap = plt.get_cmap('RdBu')
        cmap.resampled(7)
        cmap
        colors_rgb = np.array([
            [103,   0,  31],
            [187,  42,  51],
            [229, 131, 104],
            [250, 206, 182],
            [237, 230, 230], # not light
            [191, 220, 235],
            [104, 170, 207],
            [ 40, 111, 176],
            [  5,  48,  97]
        ]) / 255.0
        colormap = np.array([np.interp(np.linspace(0, 1, num_colors),
                                       np.linspace(0, 1, len(colors_rgb)),
                                       colors_rgb[:, i])
                                       for i in range(3)]).T
        cmap=mcolors.ListedColormap(colormap, name=name)
        mpl.colormaps.register(cmap=cmap)


def create_sequential_colormap(num_colors=256):
    name = 'denis_seq'
    if not name in mpl.colormaps:
        colors_rgb = np.array([
            [0, 125, 100],    # green_forest
            [55, 155, 102],   # green
            [113, 184, 102],  # light_green
            [169, 212, 102],  # light_light_green
            [227, 241, 102],  # lime
            [255, 219, 18],   # light_orange
            [252, 128, 0]     # orange
        ]) / 255.0
        colormap = np.array([np.interp(np.linspace(0, 1, num_colors),
                                       np.linspace(0, 1, len(colors_rgb)),
                                       colors_rgb[:, i])
                                       for i in range(3)]).T
        cmap = mcolors.ListedColormap(colormap, name=name)
        mpl.colormaps.register(cmap=cmap)


def set_default_colors(name='francois'):

    if name=='francois':
        colors = [[246, 203, 101],
                  [ 26,  54,  98],
                  [212,  57,  91],
                  [115, 171, 146]]
    elif name=='camille':
        colors = [[213, 107, 152],
                  [188, 118, 178],
                  [153, 136, 220],
                  [131, 149, 248],
                  [148, 220, 153],
                  [ 95, 188, 166],
                  [245, 193,  90]]
    elif name=='stephane':
        colors = [[226,  62, 131],
                  [ 96,  21, 162],
                  [111, 196, 234],
                  [ 82, 143, 133]]
    elif name=='maxime':
        colors = [[157,  47,  47],
                  [192,  90,  76],
                  [223, 149, 120],
                  [242, 202, 178],
                  [247, 235, 226],
                  [231, 239, 243],
                  [193, 217, 232]]
    
    color = []
    for index, rgb in enumerate(colors):
        color.append(mcolors.to_rgb([v/255 for v in rgb]))
        mcolors.ColorConverter.colors[name[0] + str(index+1)] = tuple(v/255 for v in rgb)
    plt.rcParams['axes.prop_cycle'] = cycler(color=color)

    if not name in mpl.colormaps:
        cmap = mcolors.ListedColormap(np.array(colors)/255, name=name)
        mpl.colormaps.register(cmap=cmap)



# def display_single_colormap(name):

#     cmap = plt.get_cmap(name)
#     n=256
#     height, width = 30, 300
#     colors = [plt.cm.colors.to_hex(cmap(i / (n - 1))) for i in range(n)]
#     gradient = ", ".join(colors)
#     html = f"""
#     <div style="font-family:monospace; font-weight:bold; color:#D3D3D3; margin-bottom:0px;">
#         {name}
#     </div>
#     <div style="background: linear-gradient(to right, {gradient});
#                 width:{width}px; height:{height}px; border:1px solid #333;">
#     </div>
#     """
#     display_html(HTML(html))



# def display_all_possible_colormaps():
#     cats = get_cmap_categories()
#     for cat, cmaps in cats.items():
#         display_html(HTML(f"<div style='font-size:20px; font-weight:bold; color:#ffffff;'>====== {cat} ======</div>"))
#         for name in cmaps:
#             display_single_colormap(name)



def mkcopy(file_path: Path) -> Path:
    """
    Returns a new Path object with '_copy' appended before the extension,
    if the original file exists.
    """
    while file_path.is_file():
        new_name = f"{file_path.stem}_copy{file_path.suffix}"
        file_path = file_path.with_name(new_name)
    return file_path


def format_latex(n, ndec=2):
    s = f"{n:.{ndec}e}"
    s = "{:.1e}".format(n)
    if "e" in s:
        base, exp = s.split("e")
        exp = int(exp)
        if exp == 0:
            return base
        else:
            return fr"{base} \times 10^{{{exp}}}"
    return s


# ------------------------------------------
def set_mpl_parameters():
    
    sns.set_theme(style="ticks")
    # sns.set_style({"axes.facecolor": "#fffcf6", "figure.facecolor": "#fffcf6"})
    sns.set_context("talk")

    mpl.rc('axes', titlesize=18, titleweight='bold')
    mpl.rc('font', family='sans-serif', weight='normal')
    mpl.rcParams['grid.color'] = 'gray'
    mpl.rcParams['grid.alpha'] = 0.15
    mpl.rcParams['grid.linestyle'] = '-'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['xtick.major.width'] = 1
    mpl.rcParams['ytick.major.width'] = 1
    mpl.rcParams['axes.grid'] = False
    
    mpl.rcParams['animation.embed_limit'] = 2**128



def initialize():
    set_mpl_parameters()
    create_cyclic_colormap()
    create_diverging_colormap()
    create_sequential_colormap()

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

def setPlotTalk():
    mpl.rcParams.update(mpl.rcParamsDefault)

    # mpl.rcParams["font.family"] = "serif"
    # mpl.rcParams["font.serif"] = "STIX"
    mpl.rcParams["mathtext.fontset"] = "dejavusans" #stix, stixsans, cm

    sns.set_theme(
    style="ticks", # "whitegrid",
    context="talk",  # larger fonts etc
    font_scale=1.3,  
    rc={
        "font.family": "DejaVu Sans", # "sans-serif", "DejaVu Sans"

        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "legend.fontsize": 14,

        "axes.xmargin": 0.03,
        "axes.ymargin": 0.03,

        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        
        "axes.linewidth": 1.0, # edge line width,
        # "axes.spines.top": False,
        # "axes.spines.right": False,

        "xtick.major.size": 7,
        "ytick.major.size": 7,
        "xtick.minor.size": 5,
        # "ytick.minor.size": 0,
        "ytick.minor.left": False,

        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 1.0,
        "ytick.minor.width": 1.0
    }
)