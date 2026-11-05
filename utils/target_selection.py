import pandas as pd
import numpy as numpy

def main_sample(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('subset_no >= 0 and invalid_label != "invalid"')
    return selection

def main_sample_good(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('subset_no >= 0 and main_label != "poor_quality" and invalid_label != "invalid"')
    return selection

def DESIDR1_sample(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('in_DESIDR1 == True')
    return selection

def good_z_sample(df: pd.DataFrame) -> pd.DataFrame:
    selection = main_sample(df)
    selection = DESIDR1_sample(selection)
    selection = selection.query('DESIDR1_ZERR < 0.0001 and DESIDR1_Z < 0.6 and DESIDR1_ZWARN == 0')
    return selection

def pure_sample(df: pd.DataFrame) -> pd.DataFrame:
    selection = main_sample(df)
    selection = selection.query('main_label == secondary_label')
    return selection

def merging_sample(df: pd.DataFrame) -> pd.DataFrame:
    selection = main_sample(df)
    selection = selection.query('secondary_label == "mergers"')
    return selection

def group_sample(df: pd.DataFrame) -> pd.DataFrame:
    selection = main_sample(df)
    selection = selection.query('secondary_label == "pair/group"')
    return selection

def hybrid_sample(df: pd.DataFrame) -> pd.DataFrame:
    selection = main_sample_good(df)
    selection = selection.query('main_label != secondary_label')
    selection = selection.query('secondary_label != "pair/group"')
    selection = selection.query('secondary_label != "mergers"')
    return selection

    