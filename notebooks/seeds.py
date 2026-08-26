import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import numba as nb

    return mo, np


@app.cell
def _(mo, np):
    img_size = (512,512)
    seed = np.random.uniform(size = img_size) > 0.9

    mo.image(seed)
    return


app._unparsable_cell(
    r"""
    def 
    """,
    name="_"
)


if __name__ == "__main__":
    app.run()
