---
layout: default
title: Color Map Effects on Face Images
description: Compare grayscale, jet, and other Matplotlib color maps on the same face images.
section: blog
---

# Color Map Effects on Face Images

[Original Jupyter notebook](https://github.com/ddfabbro/ipython_tutorial/blob/master/my_notebooks/colormap_effects.ipynb)

The code and plots come from the original notebook. The code uses Python 2 and older library APIs.

A color map assigns a color to each numeric value. I used to favor Matplotlib’s `jet` because its bright colors made highs and lows easy to spot. After reading [Jake VanderPlas’s comparison of color maps](https://jakevdp.github.io/blog/2014/10/16/how-bad-is-your-colormap/), I tried plotting the same faces in grayscale and `jet`. Faces make a good test because we notice small changes in familiar features.

## Import the libraries

Use NumPy to sample images, Pillow to load them, and Matplotlib to render each color map.

~~~python
%matplotlib inline
import numpy as np #as always
import matplotlib.pyplot as plt #to visualize things
import urllib #to download our dataset
from PIL import Image #to manipulate images
from StringIO import StringIO # these libraries are used to unzip
from zipfile import ZipFile   # and store images in memory
from pylab import rcParams #just so I can resize my resulting images
import warnings #ignore warnings
warnings.filterwarnings('ignore')
rcParams['figure.figsize'] = 15, 15
~~~

## Download the face images

Load the two archives of spatially normalized images from the [FEI face database](https://fei.edu.br/~cet/facedatabase.html).

~~~python
url1 = 'http://fei.edu.br/~cet/frontalimages_spatiallynormalized_part1.zip'
url2 = 'http://fei.edu.br/~cet/frontalimages_spatiallynormalized_part2.zip'
zip_files  = [urllib.urlretrieve(url1)[0],urllib.urlretrieve(url2)[0]]
archive = [ZipFile(zip_files[0],'r'),ZipFile(zip_files[1],'r')]

face_db = []
for name in archive[0].namelist()+archive[1].namelist():
   try:
      face = Image.open(StringIO(archive[0].read(name)))
   except:
      face = Image.open(StringIO(archive[1].read(name)))
   face_db.append(np.array(face))

face_db = np.array(face_db)
~~~

## Plot the faces in grayscale

Grayscale maps low values to dark tones and high values to light tones. The ordering follows the original intensities. Set a random seed so the next plot can use the same five images.

~~~python
np.random.seed(16)
f, axarr = plt.subplots(1,5)
for i in range(5):
    axarr[i].imshow(face_db[np.random.randint(face_db.shape[0])],cmap='gray')
    axarr[i].axis('off')
~~~

![Five sample faces displayed in grayscale]({{ '/assets/images/notebooks/colormap-effects/figure-1.png' | relative_url }})

## Plot the same faces with `jet`

Reuse the seed and switch only the color map. The brightness of `jet` varies unevenly as the numeric values increase, so some changes in intensity stand out more than others.

~~~python
np.random.seed(16)
f, axarr = plt.subplots(1,5)
for i in range(5):
    axarr[i].imshow(face_db[np.random.randint(face_db.shape[0])],cmap='jet')
    axarr[i].axis('off')
~~~

![The same five faces displayed with the jet color map]({{ '/assets/images/notebooks/colormap-effects/figure-2.png' | relative_url }})

## Compare more color maps

Look at the wrinkles and small marks in the two rows. Some become harder to see with `jet`, while other areas draw more attention. To compare a wider set of maps, apply each one to a single face and look for where the apparent contrast changes.

~~~python
np.random.seed(16)
face = np.random.randint(199)

cmaps = [cmap for cmap in plt.colormaps() if not cmap.endswith("_r")]

k=0
f, axarr = plt.subplots(7,12)
for j in range(7):
    for i in range(12):
        axarr[j,i].set_title(cmaps[k], fontsize=10)
        axarr[j,i].imshow(face_db[face],cmap=cmaps[k])
        axarr[j,i].axis('off')
        k+=1
~~~

![One face shown with a grid of Matplotlib color maps]({{ '/assets/images/notebooks/colormap-effects/figure-3.png' | relative_url }})
