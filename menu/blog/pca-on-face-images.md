---
layout: default
title: Visualizing PCA on Face Images
description: See how principal components capture variation in face images, then reconstruct faces with fewer components.
section: blog
---

# Visualizing PCA on Face Images

[Original Jupyter notebook](https://github.com/ddfabbro/ipython_tutorial/blob/master/my_notebooks/faces_data_analysis.ipynb)

The code and plots come from the original notebook. The code uses Python 2 and older library APIs.

I wrote this tutorial to give a fellow engineering student an intuition for dimensionality reduction. Each grayscale face image starts with 75,000 pixel values. Principal component analysis (PCA) lets us describe the main variations in those images with far fewer numbers and see what those variations look like.

## Import the libraries

NumPy handles the image arrays, Matplotlib plots them, and scikit-learn fits PCA.

~~~python
%matplotlib inline
import numpy as np #as always
import matplotlib.pyplot as plt #to visualize things
import urllib #to download our dataset
from PIL import Image #to manipulate images
from StringIO import StringIO # these libraries are used to unzip
from zipfile import ZipFile   # and store images in memory
from sklearn.decomposition import PCA # PCA itself. There's quite a theory behind this, but we'll skip it in this tutorial
from pylab import rcParams #just so I can resize my resulting images
rcParams['figure.figsize'] = 15, 5
~~~

## Download the dataset

The [FEI face database](https://fei.edu.br/~cet/facedatabase.html) provides two images per person, one neutral and one smiling. This example loads both spatially normalized archives and uses all 400 images from 200 people.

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

## Flatten the images

PCA expects one row per sample and one column per variable. Use `ravel()` to turn each 300 × 250 image into a row with 75,000 columns.

~~~python
face_db = np.array([np.ravel(face_db[i]) for i in range(face_db.shape[0])])
~~~

Inspect the shape to confirm the number of images and pixel variables.

~~~python
print face_db.shape
~~~

~~~text
(400, 75000)
~~~

The shape is 400 × 75,000. NumPy abbreviates the printed array, which contains 30 million values.

~~~python
print face_db
~~~

~~~text
[[189 188 189 ...,  17  14  17]
 [183 181 184 ...,  96 110 122]
 [ 23  23  22 ..., 122 124 125]
 ...,
 [193 197 198 ...,   7   7   9]
 [200 200 199 ...,  15  22  26]
 [198 193 191 ...,  16  15  16]]
~~~

To look at a few samples, reshape their rows back into 300 × 250 images.

~~~python
np.random.seed(4)
f, axarr = plt.subplots(1,5)
for i in range(5):
    axarr[i].imshow(face_db[np.random.randint(face_db.shape[0])].reshape(300,250),cmap='gray')
    axarr[i].axis('off')
~~~

![Five face images reshaped from flattened rows]({{ '/assets/images/notebooks/pca-on-face-images/figure-1.png' | relative_url }})

## Look for correlated pixels

Plot the first two pixel values against each other across all images.

~~~python
plt.scatter(face_db[:,0],face_db[:,1])
plt.xlim([0, 255])
plt.ylim([0, 255])
plt.xlabel('1st pixel')
plt.ylabel('2nd pixel')
plt.grid()
~~~

![Scatter plot showing positive association between the first two pixel values]({{ '/assets/images/notebooks/pca-on-face-images/figure-2.png' | relative_url }})

The points show a positive association. Adjacent pixels often brighten and darken together, so they carry some of the same information. PCA looks for directions that capture shared variation across all the pixels.

## Center the data and fit PCA

Compute the average face and subtract it from each row. Scikit-learn’s `PCA` also centers its input, but doing this explicitly gives us the mean image to display and reuse during reconstruction.

~~~python
mean_face = np.mean(face_db,0)
centered_face_db = face_db - mean_face
~~~

Reshape the mean row to see the average face.

~~~python
plt.imshow(mean_face.reshape(300,250),cmap='gray')
plt.axis('off')
~~~

![Mean face across the dataset]({{ '/assets/images/notebooks/pca-on-face-images/figure-3.png' | relative_url }})

Fit PCA on the centered rows. With 400 samples, this fit returns 400 directions, though the last can have effectively zero variance because the data are centered.

~~~python
pca = PCA().fit(centered_face_db)
~~~

## Explore the eigenfaces

PCA finds orthogonal directions of decreasing variance in the centered data. The projected scores are uncorrelated. Each direction has one coefficient per pixel, so we can reshape it into an image. These images are called eigenfaces.

~~~python
eigenvectors = pca.components_
f, axarr = plt.subplots(1,5)
for i in range(5):
    axarr[i].imshow(eigenvectors[i].reshape(300,250),cmap='gray')
    axarr[i].set_title(r'$x_' + str(i+1)+'$')
    axarr[i].axis('off')
~~~

![First five principal components displayed as eigenfaces]({{ '/assets/images/notebooks/pca-on-face-images/figure-4.png' | relative_url }})

To see what one component changes, add its eigenface to the mean face at several weights. Each row below varies a single component from a negative weight to a positive one.

### First component

~~~python
f, axarr = plt.subplots(1,7)
for i,w in enumerate([1000*k for k in range(-6,7,2)]):
    axarr[i].imshow((mean_face+w*eigenvectors[0]).reshape(300,250),cmap='gray')
    axarr[i].axis('off')
~~~

![Effect of changing the first component’s weight]({{ '/assets/images/notebooks/pca-on-face-images/figure-5.png' | relative_url }})

### Second component

~~~python
f, axarr = plt.subplots(1,7)
for i,w in enumerate([1000*k for k in range(-6,7,2)]):
    axarr[i].imshow((mean_face+w*eigenvectors[1]).reshape(300,250),cmap='gray')
    axarr[i].axis('off')
~~~

![Effect of changing the second component’s weight]({{ '/assets/images/notebooks/pca-on-face-images/figure-6.png' | relative_url }})

### Third component

~~~python
f, axarr = plt.subplots(1,7)
for i,w in enumerate([1000*k for k in range(-6,7,2)]):
    axarr[i].imshow((mean_face+w*eigenvectors[2]).reshape(300,250),cmap='gray')
    axarr[i].axis('off')
~~~

![Effect of changing the third component’s weight]({{ '/assets/images/notebooks/pca-on-face-images/figure-7.png' | relative_url }})

## Reconstruct a face

Project each centered image onto the eigenfaces to obtain its component scores.

~~~python
pca_face_db = pca.transform(centered_face_db)
~~~

To reconstruct an image, multiply each eigenface by its score, add the weighted eigenfaces together, and add the mean face back.

### Reconstruction with 400 components

~~~python
orthonormal_face = mean_face + np.sum(np.asarray([eigenvectors[i]*pca_face_db[2,i] for i in range(400)]),0)
plt.imshow(orthonormal_face.reshape(300,250),cmap='gray')
plt.axis('off')
~~~

![Face reconstructed with all 400 components]({{ '/assets/images/notebooks/pca-on-face-images/figure-8.png' | relative_url }})

The first 110 components account for about 95% of the variance across the dataset. Compute that share by summing the first 110 entries of `explained_variance_ratio_`.

~~~python
print np.sum(pca.explained_variance_ratio_[0:110])*100
~~~

~~~text
95.0473453587
~~~

### Reconstruction with 110 components

~~~python
orthonormal_face = mean_face + np.sum(np.asarray([eigenvectors[i]*pca_face_db[2,i] for i in range(110)]),0)
plt.imshow(orthonormal_face.reshape(300,250),cmap='gray')
plt.axis('off')
~~~

![Face reconstructed with 110 components]({{ '/assets/images/notebooks/pca-on-face-images/figure-9.png' | relative_url }})

The reduced reconstruction retains the broad structure of the original face while discarding some detail.

## Generate a synthetic face

Use the first 110 eigenfaces again, this time multiplying the selected image’s scores by random weights before reconstructing the result.

~~~python
np.random.seed(4)
orthonormal_face = mean_face + np.sum(np.asarray([(eigenvectors[i]*pca_face_db[2,i]*np.random.normal()) for i in range(110)]),0)
plt.imshow(orthonormal_face.reshape(300,250),cmap='gray')
plt.axis('off')
~~~

![Synthetic face generated by varying the component scores]({{ '/assets/images/notebooks/pca-on-face-images/figure-10.png' | relative_url }})
