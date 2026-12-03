# ==================================================================================================

# `__init__.py` files are required in every directory, even if the directory contains no Python 
# files or is not intended to be a Python-importable module. They are necessary for Cython to 
# properly resolve package paths and locate `.pxd` files during compilation. Without them, Cython 
# fails to recognize the directory hierarchy as a package and incorrectly resolve module paths, 
# resulting in errors such as `pxd file not found`.

# ==================================================================================================
