"""Type-hints for held attributes not intended for serialization."""

from typing import Annotated

import numpy as np
import pandas as pd
import torch
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

# Pydantic type-hint to exclude tensor from JSON schema/model dump methods
ExcludedTensor = SkipJsonSchema[
    Annotated[torch.Tensor | None, Field(default=None, exclude=True)]
]

# Pydantic type-hint to exclude numpy array from JSON schema/model dump methods
ExcludedNumpyArray = SkipJsonSchema[
    Annotated[np.ndarray | None, Field(default=None, exclude=True)]
]

# Pydantic type-hint to exclude pandas DataFrame from JSON schema/model dump methods
ExcludedDataFrame = SkipJsonSchema[
    Annotated[pd.DataFrame | None, Field(default=None, exclude=True)]
]
