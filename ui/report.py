"""Tables and figures on the page, and their export to Excel, Word, LaTeX and image files."""
import copy
import html
import io
import re
import zipfile
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
from . import plots as pl

DEV = "Dr Merwan Roudane"
MAIL = "merwanroudane920@gmail.com"
GIT = "https://github.com/merwanroudane"
APP = "PanelVAR Studio"


def stars(p):
    return "" if not np.isfinite(p) else "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""


def cell(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        a = abs(v)
        return f"{v:.3g}" if a and (a >= 1e6 or a < .5 * 10 ** -d) and d >= 3 else f"{v:.{d}f}"
    return str(v)


def coef_table(b, se, eqs, regs, z=False):
    """Journal layout (equations in columns, standard errors below) and the numbers. b: equations x regressors."""
    from scipy.stats import norm
    b, se = np.asarray(b, float), np.asarray(se, float)
    with np.errstate(all="ignore"):
        t = np.where(se > 0, b / se, np.nan)
    p = 2 * norm.sf(np.abs(t))
    rows = []
    for j, r in enumerate(regs):
        rows.append([r] + [cell(b[i, j]) + stars(p[i, j]) for i in range(len(eqs))])
        rows.append([""] + [f"({cell(se[i, j])})" for i in range(len(eqs))])
    num = pd.DataFrame([dict(Equation=eqs[i], Regressor=regs[j], Coefficient=b[i, j], SE=se[i, j], z=t[i, j], p=p[i, j]) for i in range(len(eqs)) for j in range(len(regs))])
    return pd.DataFrame(rows, columns=["Regressor"] + list(eqs)), num


class Report:
    def __init__(self, key, title, meta):
        self.key, self.title, self.meta, self.items = key, title, meta, []

    # -------------------------------------------------------------- on screen
    def table(self, d, title, note="", digits=4, numbers=None, show=True):
        """numbers: numeric version for Excel when d holds formatted text."""
        d = d.reset_index(drop=True)
        self.items.append(("table", title, d, note, digits, numbers))
        if not show:
            return
        st.markdown(f"**{title}**")
        if len(d) > 45:
            st.dataframe(d, hide_index=True, width="stretch", height=420)
        else:
            st.html(self._html(d, digits))
        if note:
            st.caption(note)

    @staticmethod
    def _html(d, digits):
        h = "".join(f"<th>{html.escape(str(c))}</th>" for c in d.columns)
        b = "".join("<tr>" + "".join(f"<td>{html.escape(cell(v, digits))}</td>" for v in r) + "</tr>" for r in d.itertuples(index=False))
        return f"<div class='pv-tab'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"

    def fig(self, f, title, note="", data=None):
        """data: the numbers behind the figure; they go to Excel."""
        self.items.append(("fig", title, f, note))
        n = sum(i[0] == "fig" for i in self.items)
        st.markdown(f"**{title}**")
        name = re.sub(r"\W+", "_", title)[:50]
        st.plotly_chart(f, width="stretch", theme=None, key=f"{self.key}_fig{n}",
                        config=dict(displaylogo=False, modeBarButtonsToRemove=["select2d", "lasso2d"], toImageButtonOptions=dict(format="png", scale=4, filename=name)))
        if note:
            st.caption(note)
        if data is not None:
            data = data.reset_index(drop=True)
            self.items.append(("table", "Numbers: " + title, data, "", 4, None))
            with st.expander("Numbers behind the figure"):
                st.dataframe(data, hide_index=True, width="stretch", height=min(320, 60 + 35 * len(data)))

    def note(self, text, kind="info"):
        self.items.append(("note", text))
        getattr(st, kind)(text)

    def cards(self, d):
        self.items.append(("table", "Summary", pd.DataFrame([(k, v if isinstance(v, str) else cell(v)) for k, v in d.items()], columns=["Item", "Value"]), "", 4, None))
        h = "".join(f"<div class='pv-card'><span>{html.escape(k)}</span><b>{html.escape(v if isinstance(v, str) else cell(v))}</b></div>" for k, v in d.items())
        st.html(f"<div class='pv-cards'>{h}</div>")

    # ----------------------------------------------------------------- files
    def _name(self, ext):
        return re.sub(r"\W+", "_", f"{self.title}").strip("_") + "." + ext

    def excel(self, images=None):
        bio = io.BytesIO()
        with pd.ExcelWriter(bio, engine="xlsxwriter", engine_kwargs=dict(options=dict(nan_inf_to_errors=False))) as w:
            wb = w.book
            F = lambda **k: wb.add_format(dict(font_name="Calibri", font_size=11) | k)
            ttl, sub, hd = F(bold=True, font_size=15, font_color="#A84A00"), F(italic=True, font_color="#6f624c", text_wrap=False), F(bold=True, bg_color="#FFE3A3", top=2, bottom=1, border_color="#A84A00", text_wrap=True, valign="vcenter")
            txt, num, lnk = F(), F(num_format="0.0000"), F(font_color="#C75B00", underline=1)
            idx = wb.add_worksheet("Contents")
            idx.hide_gridlines(2)
            idx.set_column(0, 0, 8)
            idx.set_column(1, 1, 90)
            idx.write(0, 0, self.title, ttl)
            idx.write(1, 0, f"{APP}, developed by {DEV} ({MAIL}, {GIT}). {date.today():%d %B %Y}", sub)
            r = 3
            for k, v in self.meta.items():
                idx.write(r, 0, "")
                idx.write(r, 1, f"{k}: {v}", txt)
                r += 1
            r += 1
            idx.write(r, 0, "Sheet", hd)
            idx.write(r, 1, "Content", hd)
            n = 0
            for it in self.items:
                if it[0] != "table":
                    continue
                n += 1
                _, title, d, note, dig, nums = it
                sh = wb.add_worksheet(f"T{n}")
                sh.hide_gridlines(2)
                sh.write(0, 0, title, ttl)
                q = 2
                for part in ([d, nums] if nums is not None else [d]):
                    for c, col in enumerate(part.columns):
                        sh.write(q, c, str(col), hd)
                    for i, row in enumerate(part.itertuples(index=False)):
                        for c, v in enumerate(row):
                            if isinstance(v, (float, np.floating)):
                                sh.write_blank(q + 1 + i, c, None, txt) if not np.isfinite(v) else sh.write_number(q + 1 + i, c, float(v), num if v != int(v) else txt)
                            elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                                sh.write_number(q + 1 + i, c, int(v), txt)
                            else:
                                sh.write_string(q + 1 + i, c, "" if v is None else str(v), txt)
                    q += len(part) + 3
                if note:
                    sh.write(q, 0, note, sub)
                w0 = max([len(cell(v)) for v in d.iloc[:, 0]] + [len(str(d.columns[0])), 10])
                sh.set_column(0, 0, min(46, w0 + 2))
                sh.set_column(1, max(1, d.shape[1]), 15)
                sh.freeze_panes(3, 1)
                r += 1
                idx.write_url(r, 0, f"internal:'T{n}'!A1", lnk, f"T{n}")
                idx.write(r, 1, title, txt)
            for i, (title, png) in enumerate(images or []):
                sh = wb.add_worksheet(f"F{i + 1}")
                sh.hide_gridlines(2)
                sh.write(0, 0, title, ttl)
                sh.insert_image(2, 0, "f.png", dict(image_data=io.BytesIO(png), x_scale=1, y_scale=1))
                r += 1
                idx.write_url(r, 0, f"internal:'F{i + 1}'!A1", lnk, f"F{i + 1}")
                idx.write(r, 1, "Figure: " + title, txt)
        return bio.getvalue()

    def latex(self):
        esc = lambda s: re.sub(r"([&%$#_{}])", r"\\\1", str(s)).replace("→", r"$\rightarrow$").replace("–", "--").replace("λ", r"$\lambda$").replace("τ", r"$\tau$").replace("×", r"$\times$").replace("²", "$^2$")
        out = [f"% {self.title}. {APP}, developed by {DEV}", "% Needs \\usepackage{booktabs,longtable}", ""]
        for it in self.items:
            if it[0] == "table" and not it[1].startswith("Numbers:"):
                _, title, d, note, dig, _ = it
                long = len(d) > 40
                body = [" & ".join(esc(cell(v, dig)) for v in r) + r" \\" for r in d.itertuples(index=False)]
                head = " & ".join(esc(c) for c in d.columns) + r" \\"
                al = "l" + "c" * (d.shape[1] - 1)
                if long:
                    out += [r"\begin{longtable}{%s}" % al, r"\caption{%s} \\" % esc(title), r"\toprule", head, r"\midrule", r"\endhead"] + body + [r"\bottomrule", r"\end{longtable}", ""]
                else:
                    out += [r"\begin{table}[htbp]\centering", r"\caption{%s}" % esc(title), r"\begin{tabular}{%s}" % al, r"\toprule", head, r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}"]
                    out += ([r"\par\smallskip\footnotesize " + esc(note)] if note else []) + [r"\end{table}", ""]
        return "\n".join(out).encode()

    def web(self):
        out, js = [], True
        for it in self.items:
            if it[0] == "table" and not it[1].startswith("Numbers:"):
                out.append(f"<h3>{html.escape(it[1])}</h3>{self._html(it[2].head(400), it[4])}<p class='n'>{html.escape(it[3])}</p>")
            elif it[0] == "fig":
                out.append(f"<h3>{html.escape(it[1])}</h3>" + it[2].to_html(full_html=False, include_plotlyjs=js, config=dict(displaylogo=False)) + f"<p class='n'>{html.escape(it[3])}</p>")
                js = False
            elif it[0] == "note":
                out.append(f"<p>{html.escape(it[1])}</p>")
        m = "".join(f"<li>{html.escape(k)}: {html.escape(str(v))}</li>" for k, v in self.meta.items())
        return (f"<!doctype html><meta charset=utf-8><title>{html.escape(self.title)}</title><style>body{{font:16px/1.5 Segoe UI,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 16px;color:#3A2E1C;background:#FFFDF6}}"
                f"h1{{color:#A84A00}}h3{{margin:34px 0 8px}}.n{{color:#6f624c;font-size:14px}}{TABCSS}</style><h1>{html.escape(self.title)}</h1><p>{APP}, developed by <b>{DEV}</b> · {MAIL} · <a href='{GIT}'>{GIT}</a></p><ul>{m}</ul>"
                + "".join(out)).encode()

    def images(self, fmt="png", cm=17., dpi=300, font="Times New Roman", pt=10):
        """Figures at print size. fmt: png, svg, pdf, tiff."""
        _server()
        px, out = cm / 2.54 * 96, []
        for it in self.items:
            if it[0] != "fig":
                continue
            g = copy.deepcopy(it[2])
            h = max(260, it[2].layout.height * .78) * (px / 642)
            s = pt * 96 / 72
            g.update_layout(font=dict(family=font, size=s), paper_bgcolor="white", plot_bgcolor="white", legend_font_size=s, title=None)
            g.update_annotations(font_size=s)
            g.update_xaxes(tickfont_size=s * .92, title_font_size=s)
            g.update_yaxes(tickfont_size=s * .92, title_font_size=s)
            b = g.to_image("png" if fmt == "tiff" else fmt, width=px, height=h, scale=dpi / 96 if fmt in ("png", "tiff") else 1)
            if fmt in ("png", "tiff"):
                from PIL import Image
                o = io.BytesIO()
                Image.open(io.BytesIO(b)).convert("RGB").save(o, fmt.upper(), dpi=(dpi, dpi), **({"compression": "tiff_lzw"} if fmt == "tiff" else {}))
                b = o.getvalue()
            out.append((it[1], b))
        return out

    def zipped(self, fmts, **k):
        bio = io.BytesIO()
        with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as z:
            for f in fmts:
                for i, (t, b) in enumerate(self.images(f, **k)):
                    z.writestr(f"{f}/Figure_{i + 1:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', t)[:60]}.{f}", b)
        return bio.getvalue()

    def word(self, images=()):
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Cm, Pt
        D = Document()
        s = D.styles["Normal"]
        s.font.name, s.font.size = "Times New Roman", Pt(11)
        for x in D.sections:
            x.left_margin = x.right_margin = Cm(2)
        D.add_heading(self.title, 1)
        D.add_paragraph(f"{APP}, developed by {DEV}. " + "; ".join(f"{k}: {v}" for k, v in self.meta.items()))

        def line(c, side, sz):
            p = c._tc.get_or_add_tcPr()
            b = p.find(qn("w:tcBorders"))
            if b is None:
                b = OxmlElement("w:tcBorders")
                p.append(b)
            e = OxmlElement("w:" + side)
            for a, v in (("val", "single"), ("sz", str(sz)), ("color", "000000")):
                e.set(qn("w:" + a), v)
            b.append(e)
        n = 0
        for it in self.items:
            if it[0] != "table" or it[1].startswith("Numbers:"):
                continue
            n += 1
            _, title, d, note, dig, _ = it
            D.add_paragraph().add_run(f"Table {n}. {title}").bold = True
            cut = d.head(80)
            t = D.add_table(len(cut) + 1, d.shape[1])
            fs = Pt(10 if d.shape[1] <= 7 else 8)
            for i, r in enumerate([list(d.columns)] + [list(x) for x in cut.itertuples(index=False)]):
                for j, (c, v) in enumerate(zip(t.rows[i].cells, r)):
                    p = c.paragraphs[0]
                    p.paragraph_format.space_after = Pt(0)
                    p.alignment = AL.LEFT if j == 0 else AL.CENTER
                    q = p.add_run(cell(v, dig) if i else str(v))
                    q.font.size, q.bold = fs, i == 0
                    if i == 0:
                        line(c, "top", 12)
                        line(c, "bottom", 6)
                    if i == len(cut):
                        line(c, "bottom", 12)
            x = " ".join(filter(None, [note, f"First 80 of {len(d)} rows; the Excel file has all of them." if len(d) > 80 else ""]))
            q = D.add_paragraph().add_run(x)
            q.font.size, q.italic = Pt(9), True
        for i, (title, png) in enumerate(images):
            D.add_picture(io.BytesIO(png), width=Cm(16.5))
            D.add_paragraph().add_run(f"Figure {i + 1}. {title}").bold = True
        bio = io.BytesIO()
        D.save(bio)
        return bio.getvalue()

    def export(self):
        """The export panel at the end of the page."""
        nt, nf = (sum(i[0] == k for i in self.items) for k in ("table", "fig"))
        if not nt + nf:
            return
        k = self.key
        with st.container(border=True, key=f"{k}_export"):
            st.markdown("#### :material/download: Export the results")
            st.caption(f"{nt} tables and {nf} figures, as shown above with your current choices. Excel and LaTeX hold the tables, Word the tables and the figures, and the web page keeps the figures interactive.")
            c = st.columns(4)
            c[0].download_button("Excel", self.excel, self._name("xlsx"), key=k + "x1", width="stretch", type="primary", icon=":material/table_view:", on_click="ignore")
            c[1].download_button("LaTeX", self.latex, self._name("tex"), key=k + "x2", width="stretch", icon=":material/function:", on_click="ignore")
            c[2].download_button("Web page", self.web, self._name("html"), key=k + "x3", width="stretch", icon=":material/language:", on_click="ignore")
            word = c[3].button("Word", key=k + "x4", width="stretch", icon=":material/description:")
            st.markdown("**Figures for an article**")
            c = st.columns([1.5, 1], vertical_alignment="bottom") + st.columns(3, vertical_alignment="bottom")
            c = [c[0], c[2], c[3], c[1], c[4]]
            fm = c[0].multiselect("File formats", ["png", "tiff", "pdf", "svg"], ["png", "pdf"], format_func=str.upper, key=k + "f1")
            cm = c[1].number_input("Width, cm", 6., 40., 17., .5, key=k + "f2", help="Most journals: about 8.5 cm for one column and 17 cm for two.")
            dpi = c[2].selectbox("Resolution, dpi", [300, 600, 150], key=k + "f3")
            font = c[3].selectbox("Font", ["Times New Roman", "Arial", "Georgia", "Calibri"], key=k + "f4")
            pt = c[4].number_input("Size, pt", 6, 16, 10, key=k + "f5")
            c = st.columns(2)
            zipf = c[0].button("Figures as image files", key=k + "x5", width="stretch", icon=":material/image:", disabled=not nf or not fm)
            xl = c[1].button("Excel: tables and figures", key=k + "x6", width="stretch", icon=":material/table_view:", disabled=not nf)
            if word or zipf or xl:
                a = dict(cm=cm, dpi=dpi, font=font, pt=pt)
                try:
                    with st.spinner("Preparing the file"):
                        if word:
                            f = self._name("docx"), self.word(self.images("png", **a) if nf else [])
                        elif zipf:
                            f = self._name("zip"), self.zipped(fm, **a)
                        else:
                            f = self._name("xlsx"), self.excel(self.images("png", **(a | dict(dpi=150))))
                    st.session_state[k + "file"] = f
                except Exception as e:
                    st.session_state.pop(k + "file", None)
                    st.error("The figures could not be converted to image files. This step needs Google Chrome or Microsoft Edge on the computer that runs the app. "
                             "The camera button on each figure and the HTML page work without it.")
                    st.caption(f"{type(e).__name__}: {str(e)[:300]}")
            if k + "file" in st.session_state:
                n, b = st.session_state[k + "file"]
                st.download_button(f"Save {n} ({len(b) / 1e6:.1f} MB)", b, n, key=k + "x7", type="primary", icon=":material/save:", on_click="ignore")


@st.cache_resource(show_spinner=False)
def _server():
    """One background browser for all image exports."""
    import kaleido
    kaleido.start_sync_server(silence_warnings=True)
    return True


TABCSS = """.pv-tab{overflow-x:auto;margin:2px 0 8px}.pv-tab table{border-collapse:collapse;width:100%;font-size:.93rem;font-variant-numeric:tabular-nums;border-top:2.5px solid #A84A00;border-bottom:2.5px solid #A84A00;background:#fff}
.pv-tab th{padding:8px 12px;text-align:center;font-weight:650;border-bottom:1.3px solid #A84A00;background:#FFF1CC;color:#5a3a08;white-space:nowrap}
.pv-tab td{padding:5px 12px;text-align:center;border:0;white-space:nowrap}.pv-tab tr:nth-child(even) td{background:#FFFBF0}.pv-tab tr:hover td{background:#FFF3D1}
.pv-tab th:first-child,.pv-tab td:first-child{text-align:left}"""
