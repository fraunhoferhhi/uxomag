"""Readers for the measurement formats used in the paper.

* HHI hand-held probe export (`FieldData_*.csv`): semicolon-separated, decimal comma, one row per sample with
  sensor and track ids, the reading in nT, global and local positions (m) and rotations (deg). Rows end with a
  separator, so the file must be read with `index_col=False`.
* SENSYS MAGNETO point-cloud export (`*.asc`): tab-separated, no header; columns easting, northing, height,
  reading (nT), file, track, channel, ...
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def read_hhi_fielddata(path, remove_background="median"):
    """Return a DataFrame with SensorID, Track, value (nT), X, Y (local horizontal, m), H (sensor height, m),
    RotationX/Y/Z (local, deg) and the global position columns.

    In this export RotationX is the pitch of the probe (a tilt), RotationZ its roll (a tilt) and RotationY the heading
    about the vertical axis (0-360 deg, changing with the walking direction)."""
    raw = pd.read_csv(path, sep=";", decimal=",", encoding="latin1", index_col=False, low_memory=False)
    df = pd.DataFrame({
        "SensorID": raw["SensorID"].astype(int), "Track": raw["TrackID"].astype(int), "value": raw["TeslaValue"].astype(float),
        "X": raw["LocalSensorPositionX"].astype(float), "Y": raw["LocalSensorPositionZ"].astype(float), "H": raw["LocalSensorPositionY"].astype(float),
        "RotationX": raw["LocalSensorRotationX"].astype(float), "RotationY": raw["LocalSensorRotationY"].astype(float), "RotationZ": raw["LocalSensorRotationZ"].astype(float),
        "GlobalX": raw["GlobalSensorPositionX"].astype(float), "GlobalY": raw["GlobalSensorPositionZ"].astype(float), "GlobalH": raw["GlobalSensorPositionY"].astype(float)})
    if remove_background == "median":
        df["value"] -= float(df.value.median())
    elif remove_background == "mean":
        df["value"] -= float(df.value.mean())
    return df


def read_sensys_asc(path, n_columns=9):
    """Return a DataFrame with X, Y (UTM easting/northing), Z, value (nT), Track (one source file per track), Channel.

    Column order of the MAGNETO point-cloud export: easting, northing, height, reading, source file (one per track),
    channel number, and three further fields that are not used here."""
    df = pd.read_csv(path, sep="\t", header=None, decimal=".", usecols=range(n_columns))
    df.columns = ["X", "Y", "Z", "value", "Track", "Channel", "c6", "c7", "c8"][:n_columns]
    return df


def read_object_list(path):
    """Object ground truth as exported for a test field (semicolon-separated, decimal comma)."""
    return pd.read_csv(path, sep=";", decimal=",")


def read_hhi_sensordata(path, remove_background=None):
    """Older HHI probe export (`SensorData_*.csv`): SensorID, TrackID, TeslaValue, PositionX/Y/Z, RotationX/Y/Z, ...
    Returns SensorID, Track, value (nT), X, Y (horizontal, m), H (height, m), RotationX/Y/Z (deg)."""
    raw = pd.read_csv(path, sep=";", decimal=",", encoding="latin1", index_col=False, low_memory=False)
    df = pd.DataFrame({
        "SensorID": raw["SensorID"].astype(int), "Track": raw["TrackID"].astype(int), "value": raw["TeslaValue"].astype(float),
        "X": raw["PositionX"].astype(float), "Y": raw["PositionZ"].astype(float), "H": raw["PositionY"].astype(float),
        "RotationX": raw["RotationX"].astype(float), "RotationY": raw["RotationY"].astype(float), "RotationZ": raw["RotationZ"].astype(float)})
    if remove_background == "median":
        df["value"] -= float(df.value.median())
    return df
