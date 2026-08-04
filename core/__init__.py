"""ManiDEM core training package.

Contains the network definitions, configuration, physics forward model, data
loading, losses and the Stage-1 / Stage-2 training entry points.  The modules
import each other by their plain names (``import config``, ``from model import
...``), so this directory is also added to ``sys.path`` by the top-level
scripts.  Running the training entry points directly from this directory works
out of the box (``cd core && python train_stage2.py ...``); the required data
roots are passed via CLI flags.
"""
