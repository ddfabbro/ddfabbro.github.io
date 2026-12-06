---
layout: default
title: Blog
description: Tutorials on face alignment, dimensionality reduction, and scientific visualization by Davi A D Fabbro.
permalink: /menu/blog/
redirect_from: /menu/notebooks.html
---

# Blog

## [Nonrigid Registration of 2D Face Images]({{ '/menu/blog/nonrigid-face-registration.html' | relative_url }})

{% include blog-date.html url='/menu/blog/nonrigid-face-registration.html' %}

This notebook aligns neutral and smiling face images to templates built from average landmark positions. It warps each triangle of the face mesh separately so local features can move independently.

![Example of nonrigid face registration]({{ '/assets/images/notebooks/nonrigid.jpg' | relative_url }})

## [Similarity and Affine Transformations of 2D Face Images]({{ '/menu/blog/similarity-and-affine-transformations.html' | relative_url }})

{% include blog-date.html url='/menu/blog/similarity-and-affine-transformations.html' %}

This notebook compares similarity and affine transformations for aligning face images using facial landmarks. It shows how the two methods change the average images for neutral and smiling faces.

![Example of alignment between face images]({{ '/assets/images/notebooks/alignment.jpg' | relative_url }})

## [Automatic Facial Landmarks Annotation]({{ '/menu/blog/facial-landmarks.html' | relative_url }})

{% include blog-date.html url='/menu/blog/facial-landmarks.html' %}

Facial landmarks describe where features such as the eyes, nose, and mouth are in an image. Their coordinates help estimate rotation and align images.

![Face images annotated with facial landmarks]({{ '/assets/images/notebooks/landmarks.jpg' | relative_url }})

## [Plotting 3D Search Spaces]({{ '/menu/blog/plotting-3d-search-spaces.html' | relative_url }})

{% include blog-date.html url='/menu/blog/plotting-3d-search-spaces.html' %}

I used contour surfaces to visualize functions of three variables while working on my master’s thesis. This notebook shows the Python implementation.

![Contour surfaces in a three-dimensional search space]({{ '/assets/images/notebooks/3dspace.jpg' | relative_url }})

## [Color Map Effects on Face Images]({{ '/menu/blog/colormap-effects.html' | relative_url }})

{% include blog-date.html url='/menu/blog/colormap-effects.html' %}

This notebook compares how different color maps communicate information from the same images.

![Face images displayed with different color maps]({{ '/assets/images/notebooks/colormaps.jpg' | relative_url }})

## [Visualizing PCA on Face Images]({{ '/menu/blog/pca-on-face-images.html' | relative_url }})

{% include blog-date.html url='/menu/blog/pca-on-face-images.html' %}

I wrote this tutorial to introduce dimensionality reduction using face images with 75,000 dimensions.

![Eigenfaces derived from a collection of face images]({{ '/assets/images/notebooks/eigenfaces.jpg' | relative_url }})
