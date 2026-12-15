import logging
import os
import struct

import numpy as np
import pandas as pd

try:
    import tqdm
except ImportError:
    tqdm = None

LOGGER = logging.getLogger("csiio")

BASEDATE = pd.Timestamp(
    year=1990,
    month=1,
    day=1,
    hour=0,
    second=0,
    microsecond=0,
)


def _emit(message, level="info", quiet=False):
    log_func = getattr(LOGGER, level, LOGGER.info)
    log_func(message)
    if quiet and level == "info":
        return
    if not LOGGER.hasHandlers():
        print(message)


def _resolve_parallel_workers(task_count, max_workers=None):
    if task_count <= 0:
        return 1
    cpu_count = os.cpu_count() or 1

    if max_workers is not None:
        if not isinstance(max_workers, int):
            raise TypeError("max_workers must be an integer")
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if max_workers > cpu_count:
            raise ValueError(f"max_workers must be <= available CPU count ({cpu_count})")
        return min(max_workers, task_count)

    default_workers = max(1, cpu_count // 4)
    return max(1, min(default_workers, task_count))


def _emit(message, level="info", quiet=False):
    log_func = getattr(LOGGER, level, LOGGER.info)
    log_func(message)
    if quiet and level == "info":
        return
    if not LOGGER.hasHandlers():
        print(message)


def get_csi_formats():
    return {
        "FP2": ">H",
        "IEEE4": "f",
        "IEEE4B": ">f",
        "UINT2": ">H",
        "INT4": ">i",
        "UINT4": ">L",
        "String": "s",
        "Boolean": "?",
        "Bool8": "8?",
        "Bool4": "4?",
        "LONG": "=L",
        "ULONG": "=L",
    }


def read_csi_formats(csformat):
    pyformat = []
    knownformats = get_csi_formats()
    for fmt in csformat:
        if fmt.startswith("ASCII"):
            n_string = fmt.replace(")", "").split("(")
            pyformat.append(n_string[1] + "s")
        elif fmt in knownformats:
            pyformat.append(knownformats[fmt])
        else:
            _emit(
                "Warning: The format code " + fmt + " is not known \n"
                "please adapt the known formats (a dictionary) "
                "using the correct identifier from "
                "https://docs.python.org/3/library/struct.html",
                level="warning",
            )

    return pyformat


def meta2binary_csiformats(meta, columns=None):
    """Field name -> binary type from normalized TOB1/TOB3 meta (row 4); untyped fields are omitted."""
    if not meta or not meta[0] or meta[0][0] not in ("TOB1", "TOB3") or len(meta) < 5:
        return None
    return {
        name: fmt
        for name, fmt in zip(meta[1], meta[4], strict=False)
        if fmt and (columns is None or name in columns)
    }


def _split_name_and_unit(label):
    """Split ``"name (unit)"``; units may contain parentheses, e.g. ``"x (mV / (W / m2))"``."""
    if not label.endswith(")"):
        return label, ""
    depth = 0
    for pos in range(len(label) - 1, -1, -1):
        if label[pos] == ")":
            depth += 1
        elif label[pos] == "(":
            depth -= 1
            if depth == 0:
                if pos == 0:
                    return label, ""
                return label[:pos].strip(), label[pos + 1 : -1].strip()
    return label, ""


def _ensure_datetime_index(dataframe):
    if "TIMESTAMP" in dataframe.columns:
        return dataframe.set_index("TIMESTAMP")
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index or a TIMESTAMP column")
    return dataframe


def _is_csi_file(filepath):
    if not os.path.exists(filepath):
        return False
    prefix_map = {"TOA5", "TOACI1", "TOB1", "TOB3", "CSIXML"}
    try:
        with open(filepath, "rb") as fobj:
            head = fobj.read(64).decode("utf-8", errors="ignore").lstrip()
    except (OSError, UnicodeDecodeError):
        return False
    if head.startswith('"'):
        head = head.lstrip('"').lstrip()

    if head.startswith("<?xml"):
        return "<csixml" in head.lower()

    if head.startswith("<csixml"):
        return True

    return any(head.startswith(prefix) for prefix in prefix_map)


def _merge_dataframes(existing, new, update_record_numbers=False):
    existing = _ensure_datetime_index(existing).copy()
    new = _ensure_datetime_index(new)

    overlapping = existing.index.intersection(new.index)
    if not overlapping.empty:
        existing = existing.drop(overlapping)

    merged = pd.concat([existing, new], join="outer").sort_index()
    if "RECORD (RN)" in merged.columns and update_record_numbers:
        merged["RECORD (RN)"] = range(1, len(merged) + 1)
    return merged


def _is_csv_file(filepath):
    if not os.path.exists(filepath):
        return False
    try:
        with open(filepath, encoding="utf-8") as fobj:
            head = fobj.read(1024)
    except (OSError, UnicodeDecodeError):
        return False
    return "," in head or "\t" in head


def _prepare_output_for_existing(
    output_file, dataframe, exists_action, update_record_numbers=False, quiet=True
):
    if exists_action == "overwrite":
        return dataframe

    if exists_action == "skip" and os.path.exists(output_file):
        _emit(f"Skipping existing output file {output_file}", quiet=quiet)
        return None

    if exists_action == "merge":
        if not os.path.exists(output_file):
            return dataframe

        if _is_csi_file(output_file):
            existing, _ = __import__(
                "csiio.read_csi_files", fromlist=["read_csi_files"]
            ).read_csi_files(output_file, quiet=quiet)
            _emit(
                f"Merging {len(dataframe)} rows and {len(dataframe.columns)} columns with existing "
                f"CSI file {output_file} containing {len(existing)} rows and {len(existing.columns)} columns. "
                f"Record numbers will be updated if present.",
                quiet=quiet,
            )
            return _merge_dataframes(
                existing, dataframe, update_record_numbers=update_record_numbers
            )

        if _is_csv_file(output_file):
            existing = pd.read_csv(output_file, parse_dates=["TIMESTAMP"], index_col="TIMESTAMP")
            _emit(
                f"Merging {len(dataframe)} rows and {len(dataframe.columns)} columns with existing "
                f"CSV file {output_file} containing {len(existing)} rows and {len(existing.columns)} columns. "
                f"Record numbers will be updated if present.",
                quiet=quiet,
            )
            return _merge_dataframes(
                existing, dataframe, update_record_numbers=update_record_numbers
            )

        raise ValueError(
            f"Cannot merge existing output because '{output_file}' is neither a CSI nor a CSV file"
        )

    raise ValueError("exists_action must be one of overwrite, skip, or merge")


def _resolve_split_group_freq(split_window, quiet=True):
    _emit(f"Resolving split_window: {split_window}", quiet=quiet)
    if isinstance(split_window, pd.Timedelta):
        if split_window <= pd.Timedelta(0):
            raise ValueError("split_window must be a positive duration")
        return split_window
    if isinstance(split_window, str):
        freq = pd.Timedelta(split_window.lower())
        if freq <= pd.Timedelta(0):
            raise ValueError("split_window must be a positive duration")
        return freq
    if isinstance(split_window, int):
        if split_window <= 0:
            raise ValueError("split_window must be a positive duration")
        return pd.Timedelta(f"{split_window}D")
    raise ValueError("split_window must be a pandas offset alias string or integer number of days")


def _timestamped_output_path(output_file, start_ts, end_ts):
    stem, ext = os.path.splitext(output_file)
    start_str = start_ts.strftime("%Y%m%d_%H%M%S")
    end_str = end_ts.strftime("%Y%m%d_%H%M%S")
    return f"{stem}_{start_str}_{end_str}{ext}"


# positions in the normalized header row (CSI TOA5/TOB1 layout):
# [filetype, station, logger, serial, os, program, signature, table]
_HEADER_FIELD_INDEX = {
    "station": 1,
    "logger": 2,
    "serial": 3,
    "osversion": 4,
    "program": 5,
    "signature": 6,
    "table": 7,
}


def _resolve_meta_header_value(meta, field, value):
    """Return ``value`` if given explicitly (not None), else the meta header value, else None."""
    if value is not None:
        return value
    col_index = _HEADER_FIELD_INDEX[field]
    if meta and len(meta) > 0 and len(meta[0]) > col_index:
        meta_value = meta[0][col_index]
        if meta_value not in (None, ""):
            return meta_value
    return None


def _resolve_meta_header(meta, defaults, **explicit):
    """Resolve all header fields: explicit argument > meta header > writer default."""
    resolved = {}
    for field in _HEADER_FIELD_INDEX:
        value = _resolve_meta_header_value(meta, field, explicit.get(field))
        resolved[field] = str(value if value is not None else defaults[field])
    return resolved


def _with_cpu_prefix(program):
    return program if program.startswith("CPU:") else f"CPU:{program}"


def _resolve_meta_field_values(meta, row_index, names, default):
    """Look up per-field meta values (e.g. processing) by field name."""
    lookup = {}
    if meta and len(meta) > max(1, row_index):
        lookup = {
            name: value
            for name, value in zip(meta[1], meta[row_index], strict=False)
            if value not in (None, "")
        }
    return [lookup.get(name, default) for name in names]


def _iter_split_chunks(dataframe, split_window, closed="left", label="left", quiet=True):
    group_freq = _resolve_split_group_freq(split_window, quiet=quiet)
    grouped = dataframe.groupby(pd.Grouper(freq=group_freq, closed=closed, label=label))
    for _, chunk in grouped:
        if chunk.empty:
            continue
        yield chunk, chunk.index.min(), chunk.index.max()


def _prepare_export_dataframe(dataframe, columns=None):
    export_df = dataframe.copy()
    export_df = _ensure_datetime_index(export_df)
    if columns is not None:
        export_df = export_df[columns]
    if "RECORD (RN)" not in export_df.columns:
        export_df.insert(0, "RECORD (RN)", range(1, len(export_df) + 1))
    return export_df


def fp22float(fp2integer):
    from .read_csi_files import fp22float as _fp22float

    return _fp22float(fp2integer)


def _to_float_if_possible(value):
    from .read_csi_files import _to_float_if_possible as _read_to_float_if_possible

    return _read_to_float_if_possible(value)


def _coerce_timestamp_index(values):
    from .read_csi_files import _coerce_timestamp_index as _read_coerce_timestamp_index

    return _read_coerce_timestamp_index(values)


def _data_to_dataframe(data, meta, filetype, sortindex=True):
    from .read_csi_files import _data_to_dataframe as _read_data_to_dataframe

    return _read_data_to_dataframe(data, meta, filetype, sortindex=sortindex)


def _normalize_output_path(output_file, output_format):
    outdir = os.path.dirname(output_file)
    base = os.path.basename(output_file)
    stem, _ = os.path.splitext(base)
    prefix = output_format.upper() + "_"
    if not stem.upper().startswith(prefix):
        stem = prefix + stem
    ext = ".csv" if output_format.upper() == "CSV" else ".dat"
    return os.path.join(outdir, stem + ext)


def _infer_struct_format(series, tob3=False):
    non_null = series.dropna()
    if non_null.empty:
        if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            return "ASCII(1)"
        return "IEEE4B" if tob3 else "IEEE4"

    if pd.api.types.is_bool_dtype(non_null):
        return "Boolean"

    if pd.api.types.is_integer_dtype(non_null):
        minv, maxv = int(non_null.min()), int(non_null.max())
        if minv >= 0:
            if maxv <= 2**16 - 1:
                return "UINT2"
            return "UINT4"
        return "INT4"

    numeric_values = pd.to_numeric(non_null, errors="coerce")
    if numeric_values.notna().all():
        return "IEEE4B" if tob3 else "IEEE4"

    if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        max_length = max(len(str(value).encode("utf-8")) for value in non_null)
        return f"ASCII({max(1, max_length)})"

    return "IEEE4B" if tob3 else "IEEE4"


_STRUCT_TO_NUMPY = {
    "f": "f4",
    "d": "f8",
    "h": "i2",
    "H": "u2",
    "i": "i4",
    "I": "u4",
    "l": "i4",
    "L": "u4",
    "?": "?",
}


def _numpy_dtype_for_struct(fmt):
    """numpy dtype with the same byte layout as ``struct.pack(fmt, ...)``, or None."""
    order, code = ("=", fmt) if fmt[:1] not in "<>=!@" else (fmt[0], fmt[1:])
    order = {"!": ">", "@": "="}.get(order, order)
    if code.endswith("s") and code[:-1].isdigit():
        return np.dtype(f"S{int(code[:-1])}")
    if code not in _STRUCT_TO_NUMPY:
        return None
    dtype = np.dtype(order + _STRUCT_TO_NUMPY[code])
    # native "@"/no-prefix formats may have a different size (e.g. "L" is 8 bytes on LP64)
    return dtype if struct.calcsize(fmt) == dtype.itemsize else None


def _column_to_numpy(values, dtype):
    """Vectorized equivalent of ``_pack_value`` for a whole column."""
    series = pd.Series(values)
    if dtype.kind == "S":
        n = dtype.itemsize
        encoded = [b"" if pd.isna(v) else str(v).encode("utf-8")[:n] for v in series]
        return np.array(encoded, dtype=dtype)
    if dtype.kind == "b":
        return np.array([False if pd.isna(v) else bool(v) for v in series], dtype=dtype)
    numbers = pd.to_numeric(series, errors="raise").to_numpy(dtype="float64", na_value=np.nan)
    if dtype.kind in "ui":
        numbers = np.trunc(np.where(np.isnan(numbers), 0.0, numbers))
        info = np.iinfo(dtype)
        if numbers.size and (numbers.min() < info.min or numbers.max() > info.max):
            raise struct.error(f"value out of range for {dtype}")
        return numbers.astype(dtype)
    finite = np.isfinite(numbers)
    if np.any(np.abs(numbers[finite]) > np.finfo(dtype).max):
        raise OverflowError(f"float too large to pack with {dtype}")
    # canonical NaN like _pack_value (logger NaNs such as 0xFFFFFFFF keep their payload otherwise)
    numbers = np.where(np.isnan(numbers), np.nan, numbers)
    return numbers.astype(dtype)


def _pack_records(pyformats, columns):
    """Pack equally long columns as consecutive fixed-size records.

    Returns the bytes of all records (field order = ``pyformats``) or None if a
    format has no numpy equivalent; callers then fall back to ``_pack_value``.
    """
    dtypes = [_numpy_dtype_for_struct(fmt) for fmt in pyformats]
    if any(dtype is None for dtype in dtypes):
        return None
    nrows = len(columns[0]) if columns else 0
    records = np.empty(nrows, dtype=[(f"f{i}", dtype) for i, dtype in enumerate(dtypes)])
    for i, (dtype, values) in enumerate(zip(dtypes, columns, strict=True)):
        records[f"f{i}"] = _column_to_numpy(values, dtype)
    return records.tobytes()


def _pack_value(fmt, value):
    if pd.isna(value):
        if fmt.endswith("s"):
            n = int(fmt[:-1])
            return b"\x00" * n
        if fmt in ["?", "4?", "8?"]:
            value = False
        elif fmt[-1] in ["H", "L", "I", "l", "i"]:
            value = 0
        else:
            value = float("nan")

    if fmt.endswith("s"):
        n = int(fmt[:-1])
        txt = str(value).encode("utf-8")[:n]
        txt = txt + b"\x00" * max(0, n - len(txt))
        return struct.pack(fmt, txt)

    if fmt in ["?", "4?", "8?"]:
        return struct.pack(fmt, bool(value))

    if fmt[-1] in ["H", "L", "I", "l", "i"]:
        return struct.pack(fmt, int(value))

    return struct.pack(fmt, float(value))
