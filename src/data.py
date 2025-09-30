import pandas as pd

def load_dataframes(train_path: str, test_path: str):
    return pd.read_csv(train_path), pd.read_csv(test_path)

def infer_id_column(train: pd.DataFrame, test: pd.DataFrame) -> str:
    for cand in ["id", "wine_id", "ID", "Id"]:
        if cand in train.columns and cand in test.columns:
            return cand

    if "id" in test.columns and "id" not in train.columns:
        train.insert(0, "id", range(1, len(train) + 1))
        return "id"

    if "id" not in train.columns:
        train.insert(0, "id", range(1, len(train) + 1))
    if "id" not in test.columns:
        test.insert(0, "id", range(1, len(test) + 1))
    return "id"

def basic_schema_checks(train: pd.DataFrame, test: pd.DataFrame, id_col: str, target_col: str):
    assert target_col in train.columns, "Thiếu cột target 'quality' trong train.csv"
    assert id_col in train.columns and id_col in test.columns, "Thiếu cột ID"
    assert train[id_col].is_unique and test[id_col].is_unique, "ID không unique"
