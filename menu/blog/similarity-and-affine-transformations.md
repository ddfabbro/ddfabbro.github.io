---
layout: default
title: Similarity and Affine Transformations of 2D Face Images
description: Compare face alignment with two eye centers, then add the nose or mouth as a third landmark.
section: blog
---

# Similarity and Affine Transformations of 2D Face Images

[Original Jupyter notebook](https://github.com/ddfabbro/face-registration/blob/master/examples/notebook_example.ipynb)

I use facial landmarks to compare two ways of registering face images. A similarity transform uses the eye centers to set translation, rotation, and uniform scale. An affine transform adds a third point and can adjust scale along different axes and shear. I start with one face, then compare the mean images for neutral and smiling faces.

## Set up the experiment

The original example uses `AffineFace` from the [face-registration repository](https://github.com/ddfabbro/face-registration) and [its sample image](https://github.com/ddfabbro/face-registration/blob/master/examples/face.png). Run the cells from the repository’s `examples` directory to use those relative paths.

~~~python
import sys; sys.path.append('../')
from AffineFace import Image
import numpy as np
import matplotlib.pyplot as plt
import dlib
from urllib.request import urlretrieve
import bz2
from zipfile import ZipFile
from io import BytesIO
~~~

## Find the landmarks on one face

Load dlib’s five-point model. It returns two points per eye and one for the nose.

~~~python
url = 'http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2'
filepath  = urlretrieve(url)[0]
data = bz2.BZ2File(filepath).read()
with open(filepath, 'wb') as f:
    f.write(data)

predictor = dlib.shape_predictor(filepath)
detector = dlib.get_frontal_face_detector()
~~~

~~~python
face = Image('face.png')

face_array = np.array(face.im)
frame = detector(face_array)[0]
sp = predictor(face_array, frame)

landmarks = np.array([[sp.part(i).x, sp.part(i).y] for i in range(5)])

plt.scatter(landmarks[:,0], landmarks[:,1], color='blue')
plt.imshow(face.im, cmap='gray')
~~~

![Five detected landmarks on the sample face]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-1.png' | relative_url }})

Average each eye’s pair of points to get its center, then compute the midpoint between the eyes. Keep the nose for the affine example.

~~~python
eye1 = np.mean(landmarks[0:2], axis=0)
eye2 = np.mean(landmarks[2:4], axis=0)
mid_eye = np.mean([eye1, eye2], axis=0)
nose = landmarks[-1]

landmarks = np.stack([eye1, eye2, mid_eye, nose])

plt.scatter(landmarks[:,0], landmarks[:,1], color='blue')
plt.imshow(face.im, cmap='gray')
~~~

![Eye centers, their midpoint, and the nose on the sample face]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-2.png' | relative_url }})

## Align the sample face

Set the target eye spacing, offsets, and output size. First align using the two eye centers. Apply the returned matrix to the original landmarks to see where they land in the output.

~~~python
kwargs = {
    'eyes_distance': 100,
    'x_offset': 50,
    'y_offset': 50,
    'size': (200, 250),
}
~~~

~~~python
similarity_im, similarity_matrix = face.align((eye2, eye1), **kwargs)
~~~

~~~python
warp = lambda mat, x: mat.dot(np.append(x, 1).reshape(-1, 1))[:2].ravel()
similarity_landmarks = np.array([warp(similarity_matrix, landmark) for landmark in landmarks])

plt.scatter(similarity_landmarks[:,0], similarity_landmarks[:,1], color='blue')
plt.imshow(similarity_im, cmap='gray')
~~~

![Sample face and landmarks after a similarity transform]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-3.png' | relative_url }})

Now pass the nose as an auxiliary point and compare the resulting affine warp.

~~~python
kwargs['aux'] = nose
kwargs['aux_distance'] = 100

affine_im, affine_matrix = face.align((eye2, eye1), **kwargs)
affine_landmarks = np.array([warp(affine_matrix, landmark) for landmark in landmarks])

plt.scatter(affine_landmarks[:,0], affine_landmarks[:,1], color='blue')
plt.imshow(affine_im, cmap='gray')
~~~

![Sample face and landmarks after a nose-based affine transform]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-4.png' | relative_url }})

## Build neutral and smiling templates

Download the [manually aligned FEI face images](https://fei.edu.br/~cet/facedatabase.html), detect the five landmarks on each face, and group the images by expression. Average the images and landmarks separately within each group.

~~~python
url_list = [
    'https://fei.edu.br/~cet/frontalimages_manuallyaligned_part1.zip',
    'https://fei.edu.br/~cet/frontalimages_manuallyaligned_part2.zip',
]

archive = [ZipFile(urlretrieve(url)[0], 'r') for url in url_list]
images = [image for zipfile in archive for image in zipfile.namelist()]
~~~

~~~python
neutral = {'filename': [], 'obj': [], 'face': [], '5_landmarks':[]}
smiling = {'filename': [], 'obj': [], 'face': [], '5_landmarks':[]}

for image in images:
    try:
        face = Image(BytesIO(archive[0].read(image)))
    except:
        face = Image(BytesIO(archive[1].read(image)))

    face_array = np.array(face.im)
    frame = detector(face_array)[0]
    sp = predictor(face_array, frame)
    landmarks = np.array([[sp.part(i).x, sp.part(i).y] for i in range(5)])

    if 'a' in image:
        neutral['filename'].append(image)
        neutral['obj'].append(face)
        neutral['face'].append(face_array)
        neutral['5_landmarks'].append(landmarks)

    if 'b' in image:
        smiling['filename'].append(image)
        smiling['obj'].append(face)
        smiling['face'].append(face_array)
        smiling['5_landmarks'].append(landmarks)
~~~

~~~python
for image in [neutral, smiling]:
    image['mean'] = {}
    image['mean']['face'] = np.mean(image['face'], axis=0)
    image['mean']['5_landmarks'] = np.mean(image['5_landmarks'], axis=0)
    image['mean']['eye1'] = np.mean(image['mean']['5_landmarks'][2:4], axis=0)
    image['mean']['eye2'] = np.mean(image['mean']['5_landmarks'][0:2], axis=0)
    image['mean']['mid_eye'] = (image['mean']['eye1'] + image['mean']['eye2']) / 2
    image['mean']['nose'] = image['mean']['5_landmarks'][-1]
    image['mean']['landmarks'] = np.stack(list(image['mean'].values())[-4:])
~~~

~~~python
plt.subplot(1, 2, 1)
plt.imshow(neutral['mean']['face'].astype(np.uint8))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(smiling['mean']['face'].astype(np.uint8))
plt.axis('off')
~~~

![Unwarped average neutral and smiling faces]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-5.png' | relative_url }})

~~~python
plt.subplot(1, 2, 1)
plt.scatter(neutral['mean']['landmarks'][:,0], neutral['mean']['landmarks'][:,1], c='b')
plt.imshow(neutral['mean']['face'].astype(np.uint8))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.scatter(smiling['mean']['landmarks'][:,0], smiling['mean']['landmarks'][:,1], c='b')
plt.imshow(smiling['mean']['face'].astype(np.uint8))
plt.axis('off')
~~~

![Landmarks overlaid on the unwarped group averages]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-6.png' | relative_url }})

Read the target eye spacing, nose distance, and offsets from the mean landmarks in each group.

~~~python
for image in [neutral, smiling]:
    image['kwargs'] = {}
    image['kwargs']['eyes_distance'] = image['mean']['eye2'][0] - image['mean']['eye1'][0]
    image['kwargs']['aux_distance'] = image['mean']['nose'][1] - image['mean']['mid_eye'][1]
    image['kwargs']['x_offset'] = image['mean']['eye1'][0]
    image['kwargs']['y_offset'] = image['mean']['eye1'][1]

print('Neutral kwargs:')
for key, value in neutral['kwargs'].items():
    print('%s = %d pixels' %(key, value))

print('\nSmiling kwargs:')
for key, value in smiling['kwargs'].items():
    print('%s = %d pixels' %(key, value))
~~~

~~~text
Neutral kwargs:
eyes_distance = 89 pixels
aux_distance = 63 pixels
x_offset = 91 pixels
y_offset = 177 pixels

Smiling kwargs:
eyes_distance = 90 pixels
aux_distance = 62 pixels
x_offset = 90 pixels
y_offset = 178 pixels
~~~

## Compare the group averages after alignment

Align each face twice. Use only the eyes for the similarity transform, then add the nose for the affine transform. The resulting averages show how the two choices affect the alignment of facial features.

~~~python
for image in [neutral, smiling]:
    image['similarity_face'] = []
    image['affine_face'] = []
    for face, landmarks in zip(image['obj'], image['5_landmarks']):
        eye1 = np.mean(landmarks[2:4], axis=0)
        eye2 = np.mean(landmarks[0:2], axis=0)
        nose = landmarks[-1]

        similarity_im, _ = face.align((eye1, eye2), **image['kwargs'])
        affine_im, _ = face.align((eye1, eye2), aux=nose, **image['kwargs'])

        image['similarity_face'].append(np.array(similarity_im))
        image['affine_face'].append(np.array(affine_im))

    image['mean']['similarity_face'] = np.mean(image['similarity_face'], axis=0)
    image['mean']['affine_face'] = np.mean(image['affine_face'], axis=0)
~~~

~~~python
plt.subplot(1, 2, 1)
plt.imshow(neutral['mean']['similarity_face'].astype(np.uint8))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(smiling['mean']['similarity_face'].astype(np.uint8))
plt.axis('off')
~~~

![Average neutral and smiling faces after similarity alignment]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-7.png' | relative_url }})

~~~python
plt.subplot(1, 2, 1)
plt.imshow(neutral['mean']['affine_face'].astype(np.uint8))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(smiling['mean']['affine_face'].astype(np.uint8))
plt.axis('off')
~~~

![Average neutral and smiling faces after nose-based affine alignment]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-8.png' | relative_url }})

## Try the mouth as the third point

Switch to the 68-point model to estimate mouth position. Average selected points from each eye and the inner lip, then use the resulting eye centers and mouth center to define a new affine target for each expression.

~~~python
url = 'http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2'
filepath  = urlretrieve(url)[0]
data = bz2.BZ2File(filepath).read()
with open(filepath, 'wb') as f:
    f.write(data)

predictor = dlib.shape_predictor(filepath)
~~~

~~~python
neutral['68_landmarks'] = []
smiling['68_landmarks'] = []

for i, image in enumerate([neutral, smiling]):
    for face_array in image['face']:
        frame = detector(face_array)[0]
        sp = predictor(face_array, frame)
        landmarks = np.array([[sp.part(i).x, sp.part(i).y] for i in range(68)])

        if i == 0:
            neutral['68_landmarks'].append(landmarks)

        if i == 1:
            smiling['68_landmarks'].append(landmarks)
~~~

~~~python
for image in [neutral, smiling]:
    image['mean'] = {}
    image['mean']['face'] = np.mean(image['face'], axis=0)
    image['mean']['68_landmarks'] = np.mean(image['68_landmarks'], axis=0)
    image['mean']['eye1'] = np.mean(image['mean']['68_landmarks'][[37,38,40,41]], axis=0)
    image['mean']['eye2'] = np.mean(image['mean']['68_landmarks'][[43,44,46,47]], axis=0)
    image['mean']['mid_eye'] = (image['mean']['eye1'] + image['mean']['eye2']) / 2
    image['mean']['mouth'] = np.mean(image['mean']['68_landmarks'][[61,62,63,65,66,67]], axis=0)
    image['mean']['landmarks'] = np.stack(list(image['mean'].values())[-4:])
~~~

~~~python
plt.subplot(1, 2, 1)
plt.scatter(neutral['mean']['landmarks'][:,0], neutral['mean']['landmarks'][:,1], c='b')
plt.imshow(neutral['mean']['face'].astype(np.uint8))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.scatter(smiling['mean']['landmarks'][:,0], smiling['mean']['landmarks'][:,1], c='b')
plt.imshow(smiling['mean']['face'].astype(np.uint8))
plt.axis('off')
~~~

![Eye and mouth landmarks overlaid on the group averages]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-9.png' | relative_url }})

~~~python
for image in [neutral, smiling]:
    image['kwargs'] = {}
    image['kwargs']['eyes_distance'] = image['mean']['eye2'][0] - image['mean']['eye1'][0]
    image['kwargs']['aux_distance'] = image['mean']['mouth'][1] - image['mean']['mid_eye'][1]
    image['kwargs']['x_offset'] = image['mean']['eye1'][0]
    image['kwargs']['y_offset'] = image['mean']['eye1'][1]

print('Neutral kwargs:')
for key, value in neutral['kwargs'].items():
    print('%s = %d pixels' %(key, value))

print('\nSmiling kwargs:')
for key, value in smiling['kwargs'].items():
    print('%s = %d pixels' %(key, value))
~~~

~~~text
Neutral kwargs:
eyes_distance = 90 pixels
aux_distance = 95 pixels
x_offset = 91 pixels
y_offset = 176 pixels

Smiling kwargs:
eyes_distance = 91 pixels
aux_distance = 93 pixels
x_offset = 90 pixels
y_offset = 176 pixels
~~~

Apply the mouth-based transform to each image and compare the resulting averages with the nose-based results above.

~~~python
for image in [neutral, smiling]:
    image['affine_face'] = []
    for face, landmarks in zip(image['obj'], image['68_landmarks']):
        eye1 = np.mean(landmarks[[37,38,40,41]], axis=0)
        eye2 = np.mean(landmarks[[43,44,46,47]], axis=0)
        mouth = np.mean(landmarks[[61,62,63,65,66,67]], axis=0)

        affine_im, _ = face.align((eye1, eye2), aux=mouth, **image['kwargs'])
        image['affine_face'].append(np.array(affine_im))

    image['mean']['affine_face'] = np.mean(image['affine_face'], axis=0)
~~~

~~~python
plt.subplot(1, 2, 1)
plt.imshow(neutral['mean']['affine_face'].astype(np.uint8))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(smiling['mean']['affine_face'].astype(np.uint8))
plt.axis('off')
~~~

![Average neutral and smiling faces after mouth-based affine alignment]({{ '/assets/images/notebooks/similarity-and-affine-transformations/figure-10.png' | relative_url }})
