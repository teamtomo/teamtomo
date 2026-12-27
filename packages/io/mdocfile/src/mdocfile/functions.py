from os import PathLike

import pandas as pd

from .data_models import Mdoc


def read(filename: PathLike) -> pd.DataFrame:
    """Read an mdoc file as a pandas dataframe.

    Parameters
    ----------
    filename : PathLike
        SerialEM mdoc file to read

    Returns
    -------
    df : pd.DataFrame
        dataframe with one row per ZValue section of the mdoc file. The values of
        the FrameSet or MontSection it belongs to are repeated on each of its rows,
        in columns prefixed with 'FrameSet_' or 'MontSection_'. A FrameSet or
        MontSection without ZValue sections gets a row of its own.
    """
    return Mdoc.from_file(filename).to_dataframe()


def write(df: pd.DataFrame, filename: PathLike) -> None:
    """Write a pandas dataframe to an mdoc file.

    FrameSet and MontSection sections are written from the columns `read` puts them
    in, once for each run of consecutive rows that share one.

    Parameters
    ----------
    df : pd.DataFrame
        dataframe containing info from mdoc file
    filename : PathLike
        path of file to be written
    """
    mdoc = Mdoc.from_dataframe(df)
    with open(filename, "w") as file:
        file.write(mdoc.to_string())
