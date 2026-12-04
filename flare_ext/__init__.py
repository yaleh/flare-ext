"""Installable inference extensions for the pinned FLARE repository.

Heavy model dependencies are imported only by their runtime modules, so `import
flare_ext` is safe in environments that do not install PyTorch.
"""
__version__ = '0.1.0'

__all__ = ['__version__']
