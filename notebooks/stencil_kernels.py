import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numba as nb
    import numpy as np
    from PIL import Image

    return Image, mo, nb, np


@app.cell
def _(mo):
    img_file = mo.ui.file_browser(label="Path to PIL supported image")
    img_file
    return (img_file,)


@app.cell
def _(Image, img_file, mo, np):
    mo.stop(len(img_file.value) == 0)
    img = np.array(Image.open(img_file.value[0].id).convert("L")) 
    mo.image(img)
    return (img,)


@app.cell
def _(nb):
    @nb.stencil
    def box_blur(a):
        return 0.25 * (a[0, 1] + a[1, 0] + a[0, -1] + a[-1, 0])

    @nb.stencil
    def sobel_h(a):
        return a[0,1] + a[-1,1] + a[1,1] - a[0,-1] - a[1,-1] - a[-1,-1]

    @nb.stencil
    def sobel_v(a):
        return a[-1,0] + a[-1,1] + a[-1,-1] - a[1,-1] - a[1,0] - a[1,1]
    
    @nb.stencil(neighborhood = ((-2,2),(-2,2)))
    def kuwahara(a):
        pass

    return box_blur, sobel_h, sobel_v


@app.cell
def _(box_blur, img, sobel_h, sobel_v):
    boxed = box_blur(img)
    sobelh = sobel_h(img)
    sobelv = sobel_v(img)
    return boxed, sobelh, sobelv


@app.cell
def _(box_blur, nb):
    @nb.njit
    def jit_box(arr):
        return box_blur(arr)

    return


@app.cell
def _(boxed, mo, sobelh, sobelv):
    mo.carousel(
        [
            mo.image(boxed, width=500),
            mo.image(sobelh, width=500),
            mo.image(sobelv, width=500),

        ]
    )
    return


if __name__ == "__main__":
    app.run()
