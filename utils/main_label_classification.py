import pandas as pd

def class_barred_spirals(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('main_label == "barred_spirals"')
    return selection

def class_unbarred_spirals(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('main_label == "unbarred_spirals"')
    return selection

def class_edge_on_with_bulge(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('main_label == "edge_on_with_bulge"')
    return selection

def class_edge_on_no_bulge(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('main_label == "edge_on_no_bulge"')
    return selection

def class_smooth(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('main_label == "smooth"')
    return selection

def class_irregular(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('main_label == "irregular"')
    return selection

def class_poor_quality(df: pd.DataFrame) -> pd.DataFrame:
    selection = df.query('main_label == "poor_quality"')
    return selection

# Return dict mapping each main_label to its corresponding classification function
def get_main_label_classifications():
    return {
        "barred_spirals": class_barred_spirals,
        "unbarred_spirals": class_unbarred_spirals,
        "edge_on_with_bulge": class_edge_on_with_bulge,
        "edge_on_no_bulge": class_edge_on_no_bulge,
        "smooth": class_smooth,
        "irregular": class_irregular,
        "poor_quality": class_poor_quality,
    }

# Get unique set of all main_labels in the dataset
def get_unique_main_labels(df: pd.DataFrame) -> list:
    return df['main_label'].unique().tolist() 