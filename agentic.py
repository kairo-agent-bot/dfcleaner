from dfcleaner.core import DFCleaner

def run_clean_pipeline(data_string, **kwargs):
    """
    Agentic-friendly wrapper. 
    Takes a raw string (CSV/TSV/JSON) and returns structured JSON.
    """
    cleaner = DFCleaner()
    return cleaner.clean(data_string, **kwargs)
