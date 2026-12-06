---
layout: default
title: Automatic Facial Landmarks Annotation
description: Use dlib to detect faces and overlay 68 predicted landmark coordinates on FEI face images.
section: blog
---

# Automatic Facial Landmarks Annotation

[Original Jupyter notebook](https://github.com/ddfabbro/ipython_tutorial/blob/master/my_notebooks/facial_landmarks.ipynb)

Facial landmarks are pixel coordinates for features such as the eyes, nose, mouth, and jawline. The angle between the eye centers tells you how far to rotate a face for alignment. Their distance tells you how much to scale it to match a reference. This tutorial uses dlib to predict landmarks automatically and plots them on sample images.

The predictor uses a [68-point landmark layout](https://ibug.doc.ic.ac.uk/resources/facial-point-annotations/).

![Diagram showing the numbering of the 68 facial landmarks](https://ibug.doc.ic.ac.uk/media/uploads/images/annotpics/figure_68_markup.jpg){: width="400"}

## Import the libraries

Use NumPy for image and coordinate arrays, Pillow to decode the images, and Matplotlib to plot the results.

~~~python
import numpy as np #as always
import dlib #machine learning library
import matplotlib.pyplot as plt #to visualize things
from PIL import Image #to manipulate images

from urllib.request import urlretrieve #to download our dataset
from io import BytesIO        # these libraries are used to unzip
from zipfile import ZipFile   # and store images in memory
import bz2                    # including .bz2 file extensions

from pylab import rcParams #just so I can resize my resulting images
rcParams['figure.figsize'] = 20, 15
~~~

## Load the face images

Download the two archives of spatially normalized images from the [FEI face database](https://fei.edu.br/~cet/facedatabase.html). Decode each image and store the pixels in a NumPy array.

~~~python
url_list = [
    'http://fei.edu.br/~cet/frontalimages_spatiallynormalized_part1.zip',
    'http://fei.edu.br/~cet/frontalimages_spatiallynormalized_part2.zip',
]

archive = [ZipFile(urlretrieve(url)[0], 'r') for url in url_list]
images = [image for zipfile in archive for image in zipfile.namelist()]

face_db = []
for image in images:
    try:
        face = Image.open(BytesIO(archive[0].read(image)))
    except:
        face = Image.open(BytesIO(archive[1].read(image)))

    face_db.append(np.array(face))

face_db = np.array(face_db)
~~~

## Download the landmark predictor

Download dlib’s pretrained 68-point model and decompress it to a temporary file that `dlib.shape_predictor` can open.

~~~python
url = 'http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2'
filepath  = urlretrieve(url)[0]
data = bz2.BZ2File(filepath).read()
with open(filepath, 'wb') as f:
    f.write(data)

print(filepath)
~~~

## Detect faces and extract coordinates

The frontal face detector returns a bounding rectangle. The landmark predictor uses that rectangle and the corresponding image to estimate the 68 points. This example takes the first detection in each image and stores the result as an array of `(x, y)` pairs.

~~~python
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(filepath)

landmarks_db = []
for face in face_db:
    rect = detector(face)[0]
    shape = predictor(face, rect)
    landmarks = np.array([[p.x, p.y] for p in shape.parts()])
    landmarks_db.append(landmarks)

landmarks_db = np.array(landmarks_db)
~~~

## Plot the results

Sample 15 images and overlay the landmark coordinates as white crosses. Check how closely the points follow the eyes, nose, lips, and face outline.

~~~python
def plot_landmarks(image,vtk):
    plt.imshow(image,cmap='gray',origin="lower")
    plt.scatter(vtk[:,0],vtk[:,1],marker='+',color='w')
    plt.xlim([0,image.shape[1]])
    plt.ylim([0,image.shape[0]])
    plt.gca().invert_yaxis()
    plt.axis('off')

np.random.seed(1)
fig = plt.figure(figsize=(20.,14.7))
fig.subplots_adjust(hspace=0, wspace=0)
for i in range(15):
    k = np.random.randint(0,face_db.shape[0])
    plt.subplot(3,5,i+1)
    plot_landmarks(face_db[k],landmarks_db[k])
~~~

![Fifteen FEI face images with predicted landmarks drawn as white crosses]({{ '/assets/images/notebooks/facial-landmarks/figure-1.png' | relative_url }})

## Reference

Davis E. King, [Dlib-ml: A Machine Learning Toolkit](https://jmlr.org/papers/v10/king09a.html), *Journal of Machine Learning Research*, 10, 1755–1758 (2009).
