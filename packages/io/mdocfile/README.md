# mdocfile

[![License](https://img.shields.io/pypi/l/mdocfile.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/io/mdocfile/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/mdocfile.svg?color=green)](https://pypi.org/project/mdocfile)
[![Python Version](https://img.shields.io/pypi/pyversions/mdocfile.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

SerialEM mdoc files as pandas dataframes.

<p align="center" width="100%">
    <img width="70%" src="https://user-images.githubusercontent.com/7307488/205445941-8db4ad0e-648a-446e-812d-bd1b81ec19b8.png"> 
</p>

*mdocfile* is Python package for working with [SerialEM](https://bio3d.colorado.edu/SerialEM/) mdoc files.

---

# Quickstart

`mdocfile.read()` will return the contents of an mdoc file as a pandas 
dataframe.

```python

import mdocfile

df = mdocfile.read('my_mdoc_file.mdoc')
```

For writing valid mdoc files, please see 
[writing mdoc files](https://teamtomo.org/mdocfile/writing/).

## Montages and frame sets

There is one row per image (`ZValue` section). In montage and frame set files,
images belong to a `MontSection` or `FrameSet` section with data of its own.
Those values are repeated on the row of every image they apply to, in columns
prefixed with the type of section:

```python
df = mdocfile.read('my_frame_set.mdoc')
df["TiltAngle"]           # of each image
df["FrameSet"]            # number of the frame set
df["FrameSet_TiltAngle"]  # of the frame set
```

A `FrameSet` without images, as in the mdoc file SerialEM saves next to a single
movie, gets a row of its own with only prefixed columns.

# Installation

pip:

```shell
pip install mdocfile
```

# Parsing from text

`Mdoc.from_string().to_dataframe()` will return the contents of string mdoc data as a pandas dataframe. 
This is useful for mdoc data that is not stored in a file (e.g. from a database or a web request). 

```python
from mdocfile.data_models import Mdoc

mdoc_data = ...

mdoc = Mdoc.from_string(mdoc_data).to_dataframe()
```
