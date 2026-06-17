
def find_column(df, prefix):
    cols = [col for col in df.columns if col.startswith(prefix)]
    if not cols:
        raise KeyError(f"No column found starting with '{prefix}'")
    return cols[0]

def find_columns(df, prefix):
    return [col for col in df.columns if col.startswith(prefix)]