"""Reading files, the panel structure and derived variables."""
import io
import re
import numpy as np
import pandas as pd

TYPES = ["csv", "txt", "tsv", "xlsx", "xls", "xlsm", "xlsb", "ods", "dta", "sav", "parquet", "json", "rds", "rdata"]


class DataError(Exception):
    pass


def sheets(raw):
    return pd.ExcelFile(io.BytesIO(raw)).sheet_names


def _csv(raw, sep, dec):
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if sep is None:
        head = txt[:20000].splitlines()[:20]
        sep = max([";", "\t", "|", ","], key=lambda s: (min([l.count(s) for l in head if l.strip()] or [0]), s == ","))
    if dec is None:
        dec = "," if sep != "," and re.search(r"\d,\d", txt[:20000]) and not re.search(r"\d\.\d", txt[:20000]) else "."
    return pd.read_csv(io.StringIO(txt), sep=sep, decimal=dec)


def read(name, raw, sheet=0, sep=None, dec=None):
    ext = name.rsplit(".", 1)[-1].lower()
    b = io.BytesIO(raw)
    try:
        if ext in ("csv", "txt", "tsv"):
            d = _csv(raw, sep, dec)
        elif ext in ("xlsx", "xls", "xlsm", "xlsb", "ods"):
            d = pd.read_excel(b, sheet_name=sheet)
        elif ext == "dta":
            try:
                d = pd.read_stata(b)
            except ValueError:      # repeated value labels
                d = pd.read_stata(io.BytesIO(raw), convert_categoricals=False)
        elif ext == "parquet":
            d = pd.read_parquet(b)
        elif ext == "json":
            d = pd.read_json(b)
        else:
            import os, tempfile
            f = tempfile.NamedTemporaryFile(delete=False, suffix="." + ext)
            try:
                f.write(raw)
                f.close()
                if ext == "sav":
                    d = pd.read_spss(f.name)
                else:
                    import pyreadr
                    d = next(iter(pyreadr.read_r(f.name).values()))
            finally:
                os.unlink(f.name)
    except ImportError as e:
        raise DataError(f"Reading .{ext} files needs the Python package '{e.name}'. Install it, or save the file as Excel or CSV.")
    except Exception as e:
        raise DataError(f"The file could not be read as .{ext}: {e}")
    d.columns = [str(c).strip() for c in d.columns]
    d = d.loc[:, ~d.columns.duplicated()].dropna(how="all")
    for c in d.columns:             # numbers stored as text
        if d[c].dtype == object or pd.api.types.is_string_dtype(d[c]):
            s = d[c].astype(str).str.strip().replace({"": None, "..": None, "NA": None, "N/A": None, "nan": None, "None": None, "<NA>": None, ".": None})
            x = pd.to_numeric(s.str.replace(r"(?<=\d)[ \u00a0](?=\d{3})", "", regex=True), errors="coerce")
            if s.notna().any() and x.notna().sum() == s.notna().sum():
                d[c] = x
        elif pd.api.types.is_bool_dtype(d[c]):
            d[c] = d[c].astype(float)
    return d.reset_index(drop=True)


def _dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = s.astype(str).str.strip()
    m = t.str.extract(r"^(\d{4})\s*[-:/ ]?\s*[qQtT]\s*([1-4])$")
    if m.notna().all(axis=1).mean() > .95:
        return pd.to_datetime(dict(year=m[0].astype(float), month=(m[1].astype(float) - 1) * 3 + 1, day=1), errors="coerce")
    m = t.str.extract(r"^[qQtT]\s*([1-4])\s*[-:/ ]?\s*(\d{4})$")
    if m.notna().all(axis=1).mean() > .95:
        return pd.to_datetime(dict(year=m[1].astype(float), month=(m[0].astype(float) - 1) * 3 + 1, day=1), errors="coerce")
    m = t.str.extract(r"^(\d{4})\s*[mM]\s*(\d{1,2})$")
    if m.notna().all(axis=1).mean() > .95:
        return pd.to_datetime(dict(year=m[0].astype(float), month=m[1].astype(float), day=1), errors="coerce")
    return pd.to_datetime(t, errors="coerce", format="mixed", dayfirst=bool(t.str.match(r"^\d{1,2}/\d{1,2}/\d{4}").mean() > .5))


class Panel:
    """A panel with integer unit and time codes; labels are kept for tables and figures."""

    def __init__(self, df, idv, tv):
        if idv == tv:
            raise DataError("The unit and the time variable must be different columns.")
        d = df[df[idv].notna() & df[tv].notna()].copy()
        if d.empty:
            raise DataError("The unit or the time variable is empty.")
        self.idv, self.tv = idv, tv
        ids = pd.Series(d[idv].unique())
        try:
            ids = ids.sort_values()
        except TypeError:
            ids = ids.astype(str).sort_values()
            d[idv] = d[idv].astype(str)
        self.ids = [int(x) if isinstance(x, (float, np.floating)) and x == int(x) else x for x in ids]
        code = pd.Series(range(1, len(ids) + 1), index=list(ids))
        t = d[tv]
        self.freq = "n"
        if pd.api.types.is_numeric_dtype(t):
            v = t.to_numpy(float)
            u = np.unique(v)
            self.t0, self.step = u[0], (np.diff(u).min() if len(u) > 1 else 1.)
            c = (v - self.t0) / self.step
            if np.abs(c - np.round(c)).max() > .01:
                self.freq, self.levels = "rank", np.r_[u, u[-1] + np.median(np.diff(u)) * np.arange(1, 401)]
                c = np.searchsorted(u, v)
            k = np.round(c)
        else:
            x = _dates(t)
            if x.isna().mean() > .05:
                raise DataError(f"'{tv}' is not a time variable: use years, dates, or forms such as 2001q1 and 2001m3.")
            d, x = d[x.notna().to_numpy()], x[x.notna()]
            u = np.sort(x.unique())
            g = np.median(np.diff(u).astype("timedelta64[D]").astype(float)) if len(u) > 1 else 365
            self.freq = "Y" if g > 300 else "Q" if 80 < g < 100 else "M" if 27 < g < 32 else "W" if g == 7 else "rank"
            if self.freq == "rank":     # days, with weekends and holidays closed up
                k = np.searchsorted(u, x.to_numpy())
                self.levels = np.concatenate([u, u[-1] + np.median(np.diff(u).astype("int64")).astype("int64").astype(np.diff(u).dtype) * np.arange(1, 401)])
            else:
                o = x.dt.to_period(self.freq).map(lambda p: p.ordinal).to_numpy(float)
                self.t0 = o.min()
                k = o - self.t0
        num = [c for c in d.columns if c not in (idv, tv) and pd.api.types.is_numeric_dtype(d[c])]
        self.df = pd.concat([pd.DataFrame({"_id": d[idv].map(code).astype(int).to_numpy(), "_t": np.asarray(k, int)}),
                             d[num].astype(float).replace([np.inf, -np.inf], np.nan).reset_index(drop=True)], axis=1).sort_values(["_id", "_t"]).reset_index(drop=True)
        n = int(self.df.duplicated(["_id", "_t"]).sum())
        if n:
            raise DataError(f"{n} observations repeat a unit-period pair. Check that '{idv}' and '{tv}' identify each row.")
        self.vars = num
        self.sample = (int(self.df._t.min()), int(self.df._t.max()))

    # ------------------------------------------------------------- labels
    def time(self, k):
        """Codes to plot positions: numbers or dates."""
        k = np.asarray(k, float)
        if self.freq == "n":
            return np.round(self.t0 + self.step * k, 6)
        if self.freq == "rank":
            return self.levels[np.clip(k.astype(int), 0, len(self.levels) - 1)]
        return pd.PeriodIndex.from_ordinals((k + self.t0).astype(int), freq=self.freq).to_timestamp().to_numpy()

    def tlab(self, k):
        if self.freq == "n":
            return f"{self.t0 + self.step * k:g}"
        if self.freq == "rank":
            v = self.levels[int(k)]
            return str(pd.Timestamp(v).date()) if isinstance(v, np.datetime64) else str(v)
        p = pd.Period(ordinal=int(k + self.t0), freq=self.freq)
        return f"{p.year}q{p.quarter}" if self.freq == "Q" else f"{p.year}m{p.month:02d}" if self.freq == "M" else str(p.year) if self.freq == "Y" else str(p.start_time.date())

    def unit(self, code):
        return str(self.ids[int(code) - 1])

    # ---------------------------------------------------- derived variables
    def lagged(self, v, l=1):
        s = self.df.set_index(["_id", "_t"])[v]
        i = pd.MultiIndex.from_arrays([self.df._id, self.df._t - l])
        return s.reindex(i).to_numpy()

    def derive(self, v, op, l=1):
        x = self.df[v].to_numpy(float)
        g = self.df.groupby("_id")[v]
        with np.errstate(all="ignore"):
            if op == "ln":
                n, y = f"ln_{v}", np.where(x > 0, np.log(x), np.nan)
            elif op == "d":
                n, y = f"d_{v}", x - self.lagged(v)
            elif op == "dln":
                y = self.lagged(v)
                n, y = f"dln_{v}", 100 * np.where((x > 0) & (y > 0), np.log(x / y), np.nan)
            elif op == "yoy":
                y = self.lagged(v, l)
                n, y = f"g{l}_{v}", 100 * (x / y - 1)
            elif op == "lag":
                n, y = f"L{l}_{v}", self.lagged(v, l)
            elif op == "std":
                n, y = f"z_{v}", ((x - g.transform("mean")) / g.transform("std")).to_numpy()
            elif op == "dm":
                n, y = f"dm_{v}", (x - g.transform("mean")).to_numpy()
            elif op == "cdm":
                n, y = f"cdm_{v}", (x - self.df.groupby("_t")[v].transform("mean")).to_numpy()
            elif op == "det":
                n, y = f"dt_{v}", np.full(len(x), np.nan)
                for _, ix in self.df.groupby("_id").indices.items():
                    ok = ix[np.isfinite(x[ix])]
                    if len(ok) > 2:
                        t = self.df._t.to_numpy()[ok]
                        y[ok] = x[ok] - np.polyval(np.polyfit(t, x[ok], 1), t)
        y = np.where(np.isfinite(y), y, np.nan)
        if np.isnan(y).all():
            raise DataError(f"'{n}' would be empty (for logarithms, the variable must be positive).")
        self.df[n] = y
        if n not in self.vars:
            self.vars.append(n)
        return n

    def unit_const(self, v):
        r = self.df.groupby("_id")[v].agg(["min", "max"])
        return bool((r["max"] - r["min"]).max() <= 1e-9 * (1 + r.abs().max().max()))

    def common(self, v):
        r = self.df.groupby("_t")[v].agg(["min", "max"])
        return bool((r["max"] - r["min"]).max() <= 1e-9 * (1 + r.abs().max().max()))

    def restrict(self, units, t0, t1):
        self.df = self.df[self.df._id.isin(units) & self.df._t.between(t0, t1)].reset_index(drop=True)
        return self


OPS = {"ln": "Logarithm", "d": "First difference", "dln": "Growth rate: 100 × change in logs", "yoy": "Growth over the last l periods, %", "lag": "Lag l",
       "std": "Standardise within units", "dm": "Demean within units", "cdm": "Demean within periods", "det": "Remove a linear trend per unit"}
