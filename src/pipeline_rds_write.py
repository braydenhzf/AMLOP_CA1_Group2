"""Insert prepared new records without overwriting database history."""

from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

from src.data_cleaning import (
    CUSTOMER_COLUMNS,
    ORDER_COLUMNS,
    LABEL_COLUMNS,
)


TABLE_COLUMNS = {
    "customers": CUSTOMER_COLUMNS,
    "orders": ORDER_COLUMNS,
    "labels": LABEL_COLUMNS,
}

TABLE_KEYS = {
    "customers": ["country_code", "customer_id"],
    "orders": ["country_code", "order_id"],
    "labels": ["country_code", "order_id"],
}

MONEY_COLUMNS = {
    "total_payment_last_50days",
    "order_value",
    "refund_value",
}


def _database_rows(frame, columns):
    """Convert cleaned pandas values into database-compatible values."""
    rows = []

    for values in frame.loc[:, columns].itertuples(
        index=False,
        name=None,
    ):
        row = []

        for column, value in zip(columns, values):
            if pd.isna(value):
                value = None

            elif column in MONEY_COLUMNS:
                value = Decimal(str(value)).quantize(
                    Decimal("0.000001"),
                    rounding=ROUND_HALF_UP,
                )

                if not Decimal("0") <= value <= Decimal(
                    "999999999999.999999"
                ):
                    raise ValueError(
                        f"{column}: outside the RDS money range."
                    )

            elif isinstance(value, pd.Timestamp):
                value = (
                    value.date()
                    if column == "order_date"
                    else value.to_pydatetime()
                )

            elif hasattr(value, "item"):
                value = value.item()

            row.append(value)

        rows.append(tuple(row))

    return rows


def insert_new_records(connection, new_tables, batch_size=500):
    """Insert already identified new rows using a fresh write connection.

    The caller supplies and closes the connection. This function owns the
    transaction and never updates or replaces existing records.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    if set(new_tables) != set(TABLE_COLUMNS):
        raise ValueError(
            "Supply customers, orders and labels tables."
        )

    counts = {}

    for name, columns in TABLE_COLUMNS.items():
        frame = new_tables[name]

        if not frame.columns.is_unique:
            raise ValueError(f"{name}: duplicate column names.")

        missing = sorted(set(columns) - set(frame.columns))
        if missing:
            raise ValueError(f"{name}: missing columns: {missing}")

        keys = TABLE_KEYS[name]

        if frame[keys].isna().any().any():
            raise ValueError(f"{name}: missing record keys.")

        if frame.duplicated(subset=keys).any():
            raise ValueError(f"{name}: duplicate record keys.")

        counts[name] = len(frame)

    if not any(counts.values()):
        return counts

    try:
        connection.begin()

        with connection.cursor() as cursor:
            for name, columns in TABLE_COLUMNS.items():
                columns = list(columns)

                selected_columns = ", ".join(
                    f"`{column}`" for column in columns
                )
                placeholders = ", ".join(
                    ["%s"] * len(columns)
                )

                query = (
                    f"INSERT INTO `{name}` ({selected_columns}) "
                    f"VALUES ({placeholders})"
                )

                frame = new_tables[name]

                for start in range(0, len(frame), batch_size):
                    chunk = frame.iloc[start:start + batch_size]

                    cursor.executemany(
                        query,
                        _database_rows(chunk, columns),
                    )

        connection.commit()

    except BaseException:
        try:
            connection.rollback()
        except Exception:
            # Preserve the original error if the connection also failed.
            pass
        raise

    return counts

def select_new_records(history, incoming, keys):
    """Return incoming rows whose record keys do not exist in history."""
    keys = list(keys)

    if not keys:
        raise ValueError("At least one record key is required.")

    if set(history.columns) != set(incoming.columns):
        raise ValueError(
            "Historical and incoming columns must match."
        )

    for name, frame in (("history", history), ("incoming", incoming)):
        if not frame.columns.is_unique:
            raise ValueError(f"{name}: duplicate column names.")

        missing = sorted(set(keys) - set(frame.columns))
        if missing:
            raise ValueError(
                f"{name}: missing key columns: {missing}"
            )

        if frame[keys].isna().any().any():
            raise ValueError(f"{name}: missing record keys.")

        if frame.duplicated(subset=keys).any():
            raise ValueError(f"{name}: duplicate record keys.")

    historical_keys = pd.MultiIndex.from_frame(history[keys])
    incoming_keys = pd.MultiIndex.from_frame(incoming[keys])

    is_new = ~incoming_keys.isin(historical_keys)

    return incoming.loc[is_new].copy().reset_index(drop=True)