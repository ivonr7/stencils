import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import scipy.ndimage as ndi
    import numba as nb
    import numpy as np
    from skimage import data

    return data, mo, nb, np


@app.cell
def _(mo):
    mo.md("""
    # Image Segmenation with Cellular Automata
    This notebooks is interested in classic image segmentation approaches that leverage cellular automata.
    Specifically these papers:
    * [Image segmentation with Cellular Automata](https://pmc.ncbi.nlm.nih.gov/articles/PMC11112328/#abs0010)
    *

    We'll work through the articles 1 by 1
    """)
    return


@app.cell(hide_code=True)
def _(nb, np):
    @nb.stencil(neighborhood = ((-2, 2),(-2, 2)))
    def denoise(window, lower:int = -1, higher = 1):
        state = 0
        for i in range(lower, higher + 1):
            for j in range(lower, higher + 1):
                if i != 0 and j != 0:
                    if window[0,0] < window[i,j]: state -= 1
                    elif window[0,0] > window[i,j]: state += 1
        if state > 0: 
            return window[0,0] + 1
        elif state < 0: 
            return window[0,0] - 1
        return window[0,0]

    @nb.stencil(neighborhood = ((-1, 1),(-1, 1)))
    def assign_state(window, n_states):
        return int(np.round(window[0,0] / n_states))

    @nb.guvectorize(
        [
            # image       iter1     iter2     iter3     n_states  out
            (nb.u8[:,:], nb.int64, nb.int64, nb.int64, nb.int64, nb.int8[:,:])
        ],
        "(n,m),(),(),(),() -> (n,m)",
        nopython=True, # Always good practice to enforce nopython mode
        target = "parallel"
    )
    def ca_segmentation(
        image, 
        iter1:int = 8, 
        iter2:int = 8, 
        iter3:int = 8, 
        n_states:int = 16,
        out = None):
        arr = denoise(image,-1,1)

        for _ in range(1,iter1):
            arr = denoise(arr,-1,1)

        for _ in range(iter2):
            arr = denoise(arr, -2,2)
        states = assign_state(arr, n_states)
    
        for _ in range(iter3):
            states = assign_state(states,n_states)
        
        out[:] = states

    return (ca_segmentation,)


@app.cell(hide_code=True)
def _(mo):
    iter1 = mo.ui.slider(0, 100,value = 8, label  = "Denoising iteration 8 connected")
    iter2 = mo.ui.slider(0,100, value=8, label="Denoising Iteration 25 connected")
    state_range = list(range(1,20))
    n_state = mo.ui.dropdown(state_range, value=16, label="number of States in Image") 
    mo.md(f"""
    ## [Image segmentation with Cellular Automata](https://pmc.ncbi.nlm.nih.gov/articles/PMC11112328/#abs0010)
    {iter1} \n
    {iter2} \n
    {n_state}
    """)
    return iter1, iter2, n_state


@app.cell(hide_code=True)
def _(ca_segmentation, data, iter1, iter2, mo, n_state):
    image = data.cell()
    segmented = ca_segmentation(
        image,
        iter1.value,iter2.value,
        1,n_state.value
    )
    mo.center(
        mo.image_compare(
            image, 
            segmented
        )
    )
    return


if __name__ == "__main__":
    app.run()
