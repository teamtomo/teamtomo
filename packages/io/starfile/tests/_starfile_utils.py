import numpy as np
import pandas as pd

import starfile


def generate_large_star_file(path):
    df = pd.DataFrame(np.random.randint(0, 100, size=(100000, 4)), columns=list("ABCD"))
    starfile.write(df, path)
