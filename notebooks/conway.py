import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import numba as nb

    return mo, nb, np


@app.cell(hide_code=True)
def _(nb):
    @nb.stencil()
    def b3s23(window):
        population = window[-1,0] + window[-1,-1] + window[-1,1] + \
            window[1,0] + window[1,1] + window[1,-1] + \
            window[0,1] +  window[0,-1]

        if window[0,0] == 1:
            if population != 2 and population != 3:
                return 0
        if population == 3:
            return  1
        return 0
    @nb.stencil
    def b2d(window):
        population = window[-1,0] + window[-1,-1] + window[-1,1] + \
            window[1,0] + window[1,1] + window[1,-1] + \
            window[0,1] +  window[0,-1]
        if window[0,0] == 0:
            if population == 2:
                return 1
        return 0
    
    @nb.njit
    def cgol(arr, method:str = "conway"):
        if method == "conway": return b3s23(arr)
        elif method == "seeds": return b2d(arr)


    return (cgol,)


@app.cell(hide_code=True)
def _(mo):
    canvas_size = (1000,1000)
    methods = ["conway", "seeds"]
    method = mo.ui.dropdown(methods, "conway", label="Birth Rule to Use")
    nsteps = mo.ui.slider(1,1000, value = 5,label="Number of Steps to Play")
    t = mo.ui.slider(0,1,step=0.01, value=0.5, label="Threshold to Use for Seed Generation")
    simulate = mo.ui.run_button(label="Simulate!")
    mo.md(f"""
    # Stencil Conway's
    ## Conway's Game of Life 
    The hello world of Cellular Automata the setup is simple. For every 8-connected neighbourhood around a pixel. 
        if the pixel is on and 2 or 3 of it's neighbours are on it stays on. else it's set to 0. Pixels that are off only come on again if they have exactly 3 neighbours.  Looking up [conway's game of life](https://www.google.com/search?q=conways+game+of+life) give a good intuition on how it should look. 
    ## Numba Stencils
    Are functions defined on a window. The indexes you apply to the window are relative to you're center pixel. They're very nice ways to implement different windowed operations.  Bounds checks and strides are handled for you which is a treat.

    ## Anyway, Let's Play!
    {nsteps}
    {t} \n
    {method} \n
    {simulate}



    """)
    return canvas_size, method, nsteps, simulate, t


@app.cell(hide_code=True)
def _(canvas_size, cgol, method, mo, np, nsteps, simulate, t):
    mo.stop(not simulate.value)
    canvas = np.zeros(shape = (nsteps.value + 1,*canvas_size))
    canvas[0,...] = np.random.uniform(size = canvas.shape[1:]) > t.value
    for i in mo.status.progress_bar(range(1,nsteps.value), title="Simulating Life!", total=nsteps.value - 1):
        canvas[i,...] = cgol(canvas[i-1, ...], method = method.value)
    return (canvas,)


@app.cell(hide_code=True)
def _(mo, nsteps):
    view = mo.ui.slider(1, nsteps.value - 1,label="View Step")
    view
    return (view,)


@app.cell(hide_code=True)
def _(canvas, mo, view):
    mo.hstack([
        mo.image(canvas[0,...], width=400,caption="Seed"),
        mo.image(canvas[view.value, ...],width=400,caption=f"Step {view.value}")
    ])
    return


if __name__ == "__main__":
    app.run()
