from __future__ import annotations

from typing import TypeAlias

import pandas as pd

DataBlock: TypeAlias = pd.DataFrame | dict[str, str | int | float]
