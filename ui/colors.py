"""Colour maps and figure styles."""
import numpy as np

_PARULA = """352a87 363093 3637a0 353dad 3243ba 2c4ac7 2053d4 0f5cdd 0363e1 0268e1 046de0 0871de 0d75dc 1079da 127dd8 1481d6 1485d4 1389d3 108ed2 0c93d2
0998d1 079ccf 06a0cd 06a4ca 06a7c6 07a9c2 0aacbe 0faeb9 15b1b4 1db3af 25b5a9 2eb7a4 38b99e 42bb98 4dbc92 59bd8c 65be86 71bf80 7cbf7b 87bf77 92bf73 9cbf6f
a5be6b aebe67 b7bd64 c0bc60 c8bc5d d1bb59 d9ba56 e1b952 e9b94e f1b94a f8bb44 fdbe3d ffc337 fec832 fcce2e fad32a f7d826 f5de21 f5e41d f5eb18 f6f313 f9fb0e""".split()


def _ramp(stops, n):
    a = np.array([[int(s[i:i + 2], 16) for i in (0, 2, 4)] for s in stops], float)
    x = np.linspace(0, len(a) - 1, n)
    return ["#%02x%02x%02x" % tuple(int(round(np.interp(v, range(len(a)), a[:, c]))) for c in range(3)) for v in x]


def parula_colors(n):
    """MATLAB R2014b Parula, interpolated from its 64 stops."""
    return _ramp(_PARULA, n)


def matlab_jet_colors(n):
    return _ramp("00007f 0000ff 007fff 00ffff 7fff7f ffff00 ff7f00 ff0000 7f0000".split(), n)


def turbo_colors(n):
    return _ramp("30123b 4145ab 4675ed 39a2fc 1bcfd4 24eca6 61fc6c a4fc3b d1e834 f3c63a fe9b2d f36315 d93806 b11901 7a0402".split(), n)


def bluered_colors(n):
    return _ramp("053061 2166ac 4393c3 92c5de d1e5f0 f7f7f7 fddbc7 f4a582 d6604d b2182b 67001f".split(), n)


def sinha_colors(n):
    return _ramp("0000a8 0050ff 00c8ff 60ffb0 ffff40 ffa000 ff3000 900000".split(), n)


def sun_colors(n):
    return _ramp("fffbe6 ffeeb0 ffd970 fdbf3a f59f14 e07a00 b95400 853800".split(), n)


SCALES = {"Parula": parula_colors, "Sun": sun_colors, "Jet": matlab_jet_colors, "Turbo": turbo_colors, "Blue-red": bluered_colors, "Sinha": sinha_colors}


def resolve_colorscale(name="Parula", n=64):
    c = SCALES[name](n)
    return [[i / (n - 1), h] for i, h in enumerate(c)]


# fixed categorical order, checked for colour-vision deficiency on a light surface
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = {  # main line, band, second line
    "Sunny": ("#c75b00", "rgba(246,170,28,.30)", "#257de0"),
    "Navy (journal)": ("#003e78", "rgba(120,160,205,.35)", "#c84619"),
    "Greyscale (print)": ("#111111", "rgba(110,110,110,.25)", "#777777"),
}
