"""
Agentic-friendly wrapper for DFCleaner.
"""
from .core import DFCleaner
from typing import Union

def clean(
    data: Union[str, dict],
    delimiter: str = ",",
    time_col: str = None,
    clean_values: bool = True,
) -> dict:
    """
    Clean a dataset and return JSON-suitable results.
    """
    cleaner = DFCleaner()
    return cleaner.clean(
        data, 
        delimiter=delimiter, 
        time_col=time_col, 
        clean_values=clean_values
    )
