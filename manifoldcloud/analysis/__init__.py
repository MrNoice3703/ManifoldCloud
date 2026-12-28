"""The comparison of k-means, the SOM, UMAP and t-SNE on Diffsky.

features.py builds the 27 photometric features and scales them with one set of constants.
split.py divides Diffsky into training, validation and held-out galaxies.
maps.py fits a SOM, a UMAP or a t-SNE and places new galaxies.
fits.py fits any of the four algorithms and saves the fit with its feature scaling.
scoring.py predicts redshifts from groups and computes the metrics of the comparison.
trials.py runs one configuration of an algorithm and records it in a trial sheet.
"""
