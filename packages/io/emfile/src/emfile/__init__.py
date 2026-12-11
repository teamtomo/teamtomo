from importlib.metadata import PackageNotFoundError, version

from .read import read as read
from .write import write as write

try:
    __version__ = version("emfile")
except PackageNotFoundError:
    __version__ = "uninstalled"
