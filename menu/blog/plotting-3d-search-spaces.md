---
layout: default
title: Plotting 3D Search Spaces
description: Use Matplotlib contour slices to show the interior of a three-variable optimization search space.
section: blog
---

# Plotting 3D Search Spaces

[Original Jupyter notebook](https://github.com/ddfabbro/ipython_tutorial/blob/master/my_notebooks/plot3d_seach_space.ipynb)

The code and plots come from the original notebook. The code uses older Matplotlib APIs.

While working on my master’s thesis, I wanted to see how a function changes across three input variables. Plotting its value as another axis would require a fourth dimension. I used Matplotlib to draw contours on the boundary of the search space and cut away a corner to show slices through the interior.

## Import the libraries

NumPy supplies the sample grids and Matplotlib draws the plots.

~~~python
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
~~~

## Plot a one-variable function

For `f(x) = x²`, a line plot can show both the search domain and the function value. Sample the function from −5 to 5.

~~~python
x = np.linspace(-5,5,50)
fun = x**2

plt.grid()
plt.plot(x,fun)
~~~

![Line plot of the one-variable quadratic]({{ '/assets/images/notebooks/plotting-3d-search-spaces/figure-1.png' | relative_url }})

## Plot a two-variable function

For `f(x₁, x₂) = x₁² + x₂²`, we can draw contour lines on the domain or use a third axis for the function value. Both plots below use the same grid.

~~~python
x = np.linspace(-5, 5, 100)
x1, x2 = np.meshgrid(x, x)
fun = x1**2 + x2**2

fig = plt.figure(figsize=(12,3))

ax = fig.add_subplot(1, 2, 1)
ax.contour(x1,x2,fun,cmap='jet')

ax = fig.add_subplot(1, 2, 2, projection='3d')
ax.plot_surface(x1, x2, fun, cmap='jet')
~~~

![Contour lines and a surface plot for the two-variable quadratic]({{ '/assets/images/notebooks/plotting-3d-search-spaces/figure-2.png' | relative_url }})

With a third input variable, the domain itself occupies all three axes. Contours can encode the function values within that domain.

## Plot a three-variable function

Start with the quadratic `f(x₁, x₂, x₃) = x₁² + x₂² + x₃²`. Equal values form nested spheres. To see inside the plotted volume, draw contours on selected outer faces and on the three planes exposed by cutting away a corner.

~~~python
def fun(x1,x2,x3):
   return x1**2+x2**2+x3**2
~~~

This example is also known as the [Sphere Function](https://www.sfu.ca/~ssurjano/spheref.html).

### Draw the cross section

`cross_section_3d()` evaluates the function on grids parallel to the coordinate planes. It places each contour plot at the coordinate where the function was evaluated and draws the edges of the cutaway box.

~~~python
def cross_section_3d(ax,fun,levels,xlim,ylim,zlim,mid,style='contour',colors='gray',res=61):

    levels = np.linspace(levels[0],levels[1],levels[2]).tolist()
    cset = [[],[],[],[]]

    range_ = [[xlim[0],mid[0],ylim[0],mid[1],mid[2]],[mid[0],xlim[1],ylim[0],mid[1],zlim[1]],
             [xlim[0],mid[0],mid[1],ylim[1],zlim[1]],[mid[0],xlim[1],mid[1],ylim[1],zlim[1]]]
    for key, i in enumerate(range_):
        x1 = np.linspace(i[0],i[1],int((float(i[1]-i[0]))/(xlim[1]-xlim[0])*res))
        x2 = np.linspace(i[2],i[3],int((float(i[3]-i[2]))/(ylim[1]-ylim[0])*res))
        X1,X2 = np.meshgrid(x1,x2)
        y = fun(X1,X2,i[4])
        if style == 'contour':
            cset[key] = ax.contour(X1, X2, y, zdir='z',levels=levels, offset=i[4],cmap=colors,
                                                              linewidths=1,linestyles='solid')
        else:
            cset[key] = ax.contourf(X1, X2, y, zdir='z',levels=levels, offset=i[4],cmap=colors)

    range_ = [[ylim[0],mid[1],mid[2],zlim[1],mid[0]],[mid[1],ylim[1],zlim[0],mid[2],xlim[0]],
             [ylim[0],mid[1],zlim[0],mid[2],xlim[0]],[mid[1],ylim[1],mid[2],zlim[1],xlim[0]]]
    for key, i in enumerate(range_):
        x2 = np.linspace(i[0],i[1],int((float(i[3]-i[2]))/(ylim[1]-ylim[0])*res))
        x3 = np.linspace(i[2],i[3],int((float(i[3]-i[2]))/(zlim[1]-zlim[0])*res))
        X2,X3 = np.meshgrid(x2,x3)
        y = fun(i[4],X2,X3)
        if style == 'contour':
            cset[key] = ax.contour(y, X2, X3, zdir='x',levels=levels, offset=i[4],cmap=colors,
                                                              linewidths=1,linestyles='solid')
        else:
            cset[key] = ax.contourf(y, X2, X3, zdir='x',levels=levels, offset=i[4],cmap=colors)

    range_ = [[xlim[0],mid[0],mid[2],zlim[1],mid[1]],[mid[0],xlim[1],mid[2],zlim[1],ylim[0]],
             [xlim[0],mid[0],zlim[0],mid[2],ylim[0]],[mid[0],xlim[1],zlim[0],mid[2],ylim[0]]]
    for key, i in enumerate(range_):
        x1 = np.linspace(i[0],i[1],int((float(i[1]-i[0]))/(xlim[1]-xlim[0])*res))
        x3 = np.linspace(i[2],i[3],int((float(i[3]-i[2]))/(zlim[1]-zlim[0])*res))
        X1,X3 = np.meshgrid(x1,x3)
        y = fun(X1,i[4],X3)
        if style == 'contour':
            cset[key] = ax.contour(X1, y, X3, zdir='y',levels=levels, offset=i[4],cmap=colors,
                                                              linewidths=1,linestyles='solid')
        else:
            cset[key] = ax.contourf(X1, y, X3, zdir='y',levels=levels, offset=i[4],cmap=colors)

    #z-axis lines
    ax.plot([xlim[0],xlim[0]],[ylim[0],ylim[0]],[zlim[0],mid[2]],c='k',lw=1,zorder=1e+99)
    ax.plot([mid[0],mid[0]],[ylim[0],ylim[0]],[mid[2],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[1],xlim[1]],[ylim[0],ylim[0]],[zlim[0],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],xlim[0]],[mid[1],mid[1]],[mid[2],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],xlim[0]],[ylim[1],ylim[1]],[zlim[0],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([mid[0],mid[0]],[mid[1],mid[1]],[mid[2],zlim[1]],c='k',lw=1,zorder=1e+99)

    #x-axis lines
    ax.plot([xlim[0],mid[0]],[ylim[0],ylim[0]],[mid[2],mid[2]],c='k',lw=1,zorder=1e+99)
    ax.plot([mid[0],xlim[1]],[ylim[0],ylim[0]],[zlim[1],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],xlim[1]],[ylim[0],ylim[0]],[zlim[0],zlim[0]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],xlim[1]],[ylim[1],ylim[1]],[zlim[1],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],mid[0]],[mid[1],mid[1]],[zlim[1],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],mid[0]],[mid[1],mid[1]],[mid[2],mid[2]],c='k',lw=1,zorder=1e+99)

    #y-axis lines
    ax.plot([xlim[0],xlim[0]],[ylim[0],mid[1]],[mid[2],mid[2]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],xlim[0]],[mid[1],ylim[1]],[zlim[1],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[0],xlim[0]],[ylim[0],ylim[1]],[zlim[0],zlim[0]],c='k',lw=1,zorder=1e+99)
    ax.plot([xlim[1],xlim[1]],[ylim[0],ylim[1]],[zlim[1],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([mid[0],mid[0]],[ylim[0],mid[1]],[zlim[1],zlim[1]],c='k',lw=1,zorder=1e+99)
    ax.plot([mid[0],mid[0]],[ylim[0],mid[1]],[mid[2],mid[2]],c='k',lw=1,zorder=1e+99)

    ax.set_xlim3d(xlim[0]*.97,xlim[1]*.97)
    ax.set_ylim3d(ylim[0]*.97,ylim[1]*.97)
    ax.set_zlim3d(zlim[0]*.97,zlim[1]*.97)

    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.set_zlabel('x3')

    ax.w_xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.w_yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.w_zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

    ax.w_xaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.w_yaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.w_zaxis.line.set_color((1.0, 1.0, 1.0, 0.0))

    ax.grid(False)
~~~

### Slice through the origin

Set `mid` to `[0, 0, 0]` to show slices through the minimum of the quadratic.

~~~python
fig = plt.figure()
ax = Axes3D(fig, azim = -120, elev = 40)

cross_section_3d(ax,fun,levels=[0,75,10],xlim=[-5,5],ylim=[-5,5],zlim=[-5,5],mid=[0,0,0],
                 style='contourf',colors='jet',res=61)
~~~

![Filled contours on a cutaway cube for the three-variable quadratic]({{ '/assets/images/notebooks/plotting-3d-search-spaces/figure-3.png' | relative_url }})

Pass a Matplotlib 3D axes object as `ax` and a three-variable callable as `fun`. The `levels` argument gives the lowest contour value, highest value, and number of levels. Set the domain with `xlim`, `ylim`, and `zlim`, then choose the cut coordinates with `mid`. Use `style` to switch between contour lines and filled contours, `colors` to choose the colormap, and `res` to set the sampling resolution.

Move the cut to see how the same function looks through different slices.

~~~python
fig = plt.figure(figsize=(20,15))

for i in range(9):
    ax = fig.add_subplot(3,3,i+1, projection = '3d', azim = -120, elev = 40)

    mid = [np.random.rand()*4,np.random.rand()*4,np.random.rand()*-4]
    cross_section_3d(ax,fun,levels=[0,75,10],xlim=[-5,5],ylim=[-5,5],zlim=[-5,5],mid=mid,
                       style='contourf',colors='jet',res=61)
~~~

![Nine cutaway views of the quadratic with different slice positions]({{ '/assets/images/notebooks/plotting-3d-search-spaces/figure-4.png' | relative_url }})

## Try a sum of cosines

Use `f(x₁, x₂, x₃) = cos(x₁) + cos(x₂) + cos(x₃)` to see how the cutaway works with a periodic function.

~~~python
def fun2(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)
~~~

Vary the cut coordinates again to expose different parts of the periodic pattern.

~~~python
fig = plt.figure(figsize=(20,15))

for i in range(9):
    ax = fig.add_subplot(3,3,i+1, projection = '3d', azim = -120, elev = 40)

    mid = [np.random.rand()*4,np.random.rand()*4,np.random.rand()*-4]
    cross_section_3d(ax,fun2,levels=[-3,3,11],xlim=[-5,5],ylim=[-5,5],zlim=[-5,5],mid=mid,
                       style='contourf',colors='jet',res=61)
~~~

![Nine cutaway views of the sum of cosines with different slice positions]({{ '/assets/images/notebooks/plotting-3d-search-spaces/figure-5.png' | relative_url }})
