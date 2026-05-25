"""
src/reporter.py
---------------
Generates professional HTML and Excel reports with:
  - KPI score cards (overall quality, completeness, duplicates, outliers)
  - Before / After comparison table
  - Missing-value heatmap
  - Distribution histograms for numeric columns
  - Correlation heatmap
  - Audit-log table
  - Data preview (first N rows)
"""

import io
import os
import base64
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from jinja2 import Template

from src.utils import get_logger

logger = get_logger("reporter")

# ── Palette ────────────────────────────────────────────────────────────────────
PRIMARY   = "#6C63FF"
SECONDARY = "#48CAE4"
SUCCESS   = "#06D6A0"
WARNING   = "#FFB703"
DANGER    = "#EF476F"
BG_DARK   = "#0F0F1A"
BG_CARD   = "#1A1A2E"
TEXT      = "#E0E0FF"


# ══════════════════════════════════════════════════════════════════════════════
class ReportGenerator:
    """
    Generates HTML and/or Excel reports.

    Usage:
        rg = ReportGenerator(config)
        rg.generate(df_raw, df_clean, raw_report, clean_report, audit, out_dir)
    """

    def __init__(self, config: dict):
        self.cfg  = config
        self.r_cfg = config.get("report", {}) or {}

    # ── Public entry point ────────────────────────────────────────────────────
    def generate(
        self,
        df_raw:       pd.DataFrame,
        df_clean:     pd.DataFrame,
        raw_report:   dict,
        clean_report: dict,
        audit_log:    list[dict],
        out_dir:      str = "reports",
    ) -> list[str]:
        """
        Build all requested report formats.
        Returns list of file paths that were created.
        """
        os.makedirs(out_dir, exist_ok=True)
        formats   = self.r_cfg.get("formats", ["html", "excel"])
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        created   = []

        if "html" in formats:
            path = os.path.join(out_dir, f"report_{timestamp}.html")
            self._build_html(df_raw, df_clean, raw_report, clean_report, audit_log, path)
            created.append(path)

        if "excel" in formats:
            path = os.path.join(out_dir, f"report_{timestamp}.xlsx")
            self._build_excel(df_raw, df_clean, raw_report, clean_report, audit_log, path)
            created.append(path)

        logger.info(f"Reports created: {created}")
        return created

    # ══════════════════════════════════════════════════════════════════════════
    #  HTML REPORT
    # ══════════════════════════════════════════════════════════════════════════
    def _build_html(self, df_raw, df_clean, raw_rep, clean_rep, audit, path):
        logger.info("Building HTML report …")
        charts = {
            "missing_heatmap":   self._chart_missing_heatmap(df_raw),
            "distributions":     self._chart_distributions(df_clean),
            "correlation":       self._chart_correlation(df_clean),
            "score_gauge":       self._chart_score_gauges(raw_rep, clean_rep),
        }

        max_rows = self.r_cfg.get("max_preview_rows", 20)
        html = _HTML_TEMPLATE.render(
            title         = self.r_cfg.get("title",    "Data Quality Report"),
            subtitle      = self.r_cfg.get("subtitle", "Automated Pipeline Summary"),
            theme_color   = self.r_cfg.get("theme_color", PRIMARY),
            generated_at  = datetime.now().strftime("%B %d, %Y — %H:%M:%S"),
            raw_rep       = raw_rep,
            clean_rep     = clean_rep,
            audit         = audit,
            df_preview    = df_clean.head(max_rows),
            charts        = charts,
            kpis          = self._build_kpis(df_raw, df_clean, raw_rep, clean_rep),
            comparison    = self._build_comparison(df_raw, df_clean, raw_rep, clean_rep),
        )

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"HTML report saved → {path}")

    # ── KPI cards ─────────────────────────────────────────────────────────────
    def _build_kpis(self, df_raw, df_clean, raw_rep, clean_rep) -> list[dict]:
        rows_removed  = df_raw.shape[0]  - df_clean.shape[0]
        dups_removed  = raw_rep["uniqueness"]["duplicate_rows"]
        miss_before   = raw_rep["completeness"]["missing_cells"]
        miss_after    = clean_rep["completeness"]["missing_cells"]
        score_before  = raw_rep["overall_score"]
        score_after   = clean_rep["overall_score"]

        return [
            {"label": "Quality Score (After)",  "value": f"{score_after}/100",     "color": SUCCESS,  "icon": "★"},
            {"label": "Quality Score (Before)", "value": f"{score_before}/100",    "color": WARNING,  "icon": "◑"},
            {"label": "Completeness",           "value": f"{clean_rep['completeness']['score']}%", "color": PRIMARY, "icon": "✔"},
            {"label": "Duplicates Removed",     "value": f"{dups_removed:,}",       "color": SECONDARY,"icon": "⊘"},
            {"label": "Missing Cells Fixed",    "value": f"{miss_before - miss_after:,}", "color": SUCCESS, "icon": "✦"},
            {"label": "Rows Removed",           "value": f"{rows_removed:,}",       "color": DANGER,   "icon": "✖"},
        ]

    # ── Before/After comparison table ─────────────────────────────────────────
    def _build_comparison(self, df_raw, df_clean, raw_rep, clean_rep) -> list[dict]:
        return [
            {"metric": "Total Rows",           "before": f"{df_raw.shape[0]:,}",   "after": f"{df_clean.shape[0]:,}"},
            {"metric": "Total Columns",        "before": f"{df_raw.shape[1]}",     "after": f"{df_clean.shape[1]}"},
            {"metric": "Missing Cells",        "before": f"{raw_rep['completeness']['missing_cells']:,}", "after": f"{clean_rep['completeness']['missing_cells']:,}"},
            {"metric": "Duplicate Rows",       "before": f"{raw_rep['uniqueness']['duplicate_rows']:,}",  "after": f"{clean_rep['uniqueness']['duplicate_rows']:,}"},
            {"metric": "Completeness Score",   "before": f"{raw_rep['completeness']['score']}%",          "after": f"{clean_rep['completeness']['score']}%"},
            {"metric": "Uniqueness Score",     "before": f"{raw_rep['uniqueness']['score']}%",            "after": f"{clean_rep['uniqueness']['score']}%"},
            {"metric": "Overall Quality Score","before": f"{raw_rep['overall_score']}/100",               "after": f"{clean_rep['overall_score']}/100"},
        ]

    # ══════════════════════════════════════════════════════════════════════════
    #  CHARTS  (return base-64 PNG strings)
    # ══════════════════════════════════════════════════════════════════════════
    def _fig_to_b64(self, fig) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self.r_cfg.get("chart_dpi", 150),
                    bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()

    # Missing-value heatmap ───────────────────────────────────────────────────
    def _chart_missing_heatmap(self, df: pd.DataFrame) -> str:
        miss = df.isna().mean().sort_values(ascending=False)
        miss = miss[miss > 0]
        if miss.empty:
            return ""

        fig, ax = plt.subplots(figsize=(10, max(3, len(miss) * 0.4)), facecolor=BG_CARD)
        ax.set_facecolor(BG_CARD)

        colors = [DANGER if v > 0.3 else WARNING if v > 0.1 else SECONDARY for v in miss.values]
        bars   = ax.barh(miss.index, miss.values * 100, color=colors, height=0.6)

        for bar, val in zip(bars, miss.values):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val*100:.1f}%", va="center", color=TEXT, fontsize=9)

        ax.set_xlabel("% Missing", color=TEXT, fontsize=10)
        ax.set_title("Missing Values per Column", color=TEXT, fontsize=13, pad=12)
        ax.tick_params(colors=TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.xaxis.set_major_formatter(mticker.PercentFormatter())
        fig.tight_layout()
        return self._fig_to_b64(fig)

    # Distribution histograms ─────────────────────────────────────────────────
    def _chart_distributions(self, df: pd.DataFrame) -> str:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:6]
        if not num_cols:
            return ""

        ncols = min(3, len(num_cols))
        nrows = (len(num_cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(5 * ncols, 3.5 * nrows),
                                 facecolor=BG_DARK)
        axes = np.array(axes).flatten()

        palette = [PRIMARY, SECONDARY, SUCCESS, WARNING, DANGER, "#FF6B9D"]

        for i, col in enumerate(num_cols):
            ax  = axes[i]
            ax.set_facecolor(BG_CARD)
            data = df[col].dropna().astype(float)
            ax.hist(data, bins=30, color=palette[i % len(palette)],
                    edgecolor="none", alpha=0.85)
            ax.set_title(col, color=TEXT, fontsize=11)
            ax.tick_params(colors=TEXT, labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")
            mu, sd = data.mean(), data.std()
            ax.axvline(mu, color=WARNING, lw=1.5, linestyle="--", label=f"μ={mu:.1f}")
            ax.legend(fontsize=7, labelcolor=TEXT, framealpha=0)

        for j in range(len(num_cols), len(axes)):
            axes[j].set_visible(False)

        fig.suptitle("Numeric Column Distributions (Cleaned)", color=TEXT,
                     fontsize=14, y=1.01)
        fig.tight_layout()
        return self._fig_to_b64(fig)

    # Correlation heatmap ─────────────────────────────────────────────────────
    def _chart_correlation(self, df: pd.DataFrame) -> str:
        num_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
        if num_df.shape[1] < 2:
            return ""

        corr = num_df.corr()
        fig, ax = plt.subplots(figsize=(max(5, len(corr) * 0.9),
                                        max(4, len(corr) * 0.8)),
                               facecolor=BG_CARD)
        ax.set_facecolor(BG_CARD)
        sns.heatmap(
            corr, ax=ax, annot=True, fmt=".2f", linewidths=0.4,
            cmap=sns.diverging_palette(260, 10, as_cmap=True),
            annot_kws={"size": 8, "color": TEXT},
            cbar_kws={"shrink": 0.7},
        )
        ax.set_title("Correlation Matrix", color=TEXT, fontsize=13, pad=12)
        ax.tick_params(colors=TEXT, labelsize=9)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", color=TEXT)
        plt.setp(ax.get_yticklabels(), rotation=0, color=TEXT)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(colors=TEXT)
        fig.tight_layout()
        return self._fig_to_b64(fig)

    # Score gauge bars ────────────────────────────────────────────────────────
    def _chart_score_gauges(self, raw_rep: dict, clean_rep: dict) -> str:
        metrics = ["overall_score", "completeness", "uniqueness", "consistency", "validity"]
        labels  = ["Overall", "Completeness", "Uniqueness", "Consistency", "Validity"]

        def _score(rep, m):
            if m == "overall_score":
                return rep["overall_score"]
            return rep.get(m, {}).get("score", 0)

        before = [_score(raw_rep,   m) for m in metrics]
        after  = [_score(clean_rep, m) for m in metrics]

        x     = np.arange(len(labels))
        width = 0.35
        fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=BG_CARD)
        ax.set_facecolor(BG_CARD)

        b1 = ax.bar(x - width/2, before, width, label="Before",
                    color=WARNING, alpha=0.85, zorder=3)
        b2 = ax.bar(x + width/2, after,  width, label="After",
                    color=SUCCESS, alpha=0.85, zorder=3)

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8,
                    f"{h:.0f}", ha="center", va="bottom", color=TEXT, fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, color=TEXT, fontsize=10)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Score (0–100)", color=TEXT)
        ax.set_title("Quality Scores: Before vs After Cleaning", color=TEXT, fontsize=13, pad=10)
        ax.tick_params(colors=TEXT)
        ax.grid(axis="y", color="#333355", linewidth=0.5, zorder=0)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.legend(labelcolor=TEXT, framealpha=0, fontsize=10)
        fig.tight_layout()
        return self._fig_to_b64(fig)

    # ══════════════════════════════════════════════════════════════════════════
    #  EXCEL REPORT
    # ══════════════════════════════════════════════════════════════════════════
    def _build_excel(self, df_raw, df_clean, raw_rep, clean_rep, audit, path):
        logger.info("Building Excel report …")

        with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
            wb = writer.book

            # ── Formats ──────────────────────────────────────────────────────
            hdr_fmt = wb.add_format({
                "bold": True, "bg_color": "#6C63FF", "font_color": "#FFFFFF",
                "border": 1, "align": "center", "valign": "vcenter",
            })
            title_fmt = wb.add_format({
                "bold": True, "font_size": 16, "font_color": "#6C63FF",
                "align": "left",
            })
            sub_fmt = wb.add_format({
                "italic": True, "font_color": "#888888", "font_size": 10,
            })
            cell_fmt = wb.add_format({"border": 1, "align": "left", "valign": "vcenter"})
            num_fmt  = wb.add_format({"border": 1, "align": "right",  "num_format": "#,##0.00"})
            good_fmt = wb.add_format({"border": 1, "bg_color": "#D4EDDA", "font_color": "#155724", "bold": True})
            warn_fmt = wb.add_format({"border": 1, "bg_color": "#FFF3CD", "font_color": "#856404", "bold": True})
            bad_fmt  = wb.add_format({"border": 1, "bg_color": "#F8D7DA", "font_color": "#721C24", "bold": True})

            # ── Sheet 1: Summary ──────────────────────────────────────────────
            ws = wb.add_worksheet("📊 Summary")
            ws.hide_gridlines(2)
            ws.set_column("A:A", 30)
            ws.set_column("B:C", 22)

            ws.write("A1", self.r_cfg.get("title", "Data Quality Report"), title_fmt)
            ws.write("A2", f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", sub_fmt)

            row = 4
            ws.write(row, 0, "Metric",          hdr_fmt)
            ws.write(row, 1, "Before Cleaning",  hdr_fmt)
            ws.write(row, 2, "After Cleaning",   hdr_fmt)
            row += 1

            comparison = self._build_comparison(df_raw, df_clean, raw_rep, clean_rep)
            for item in comparison:
                ws.write(row, 0, item["metric"], cell_fmt)
                ws.write(row, 1, item["before"],  cell_fmt)
                after_val = item["after"]
                fmt = cell_fmt
                try:
                    b = float(item["before"].replace(",","").replace("%","").replace("/100",""))
                    a = float(item["after"].replace(",","").replace("%","").replace("/100",""))
                    fmt = good_fmt if a >= b else bad_fmt
                except Exception:
                    pass
                ws.write(row, 2, after_val, fmt)
                row += 1

            # Quality score bar chart in Excel
            row += 2
            ws.write(row, 0, "Quality Scores",  hdr_fmt)
            ws.write(row, 1, "Before",           hdr_fmt)
            ws.write(row, 2, "After",            hdr_fmt)
            row += 1

            score_data = [
                ("Overall",       raw_rep["overall_score"],                          clean_rep["overall_score"]),
                ("Completeness",  raw_rep["completeness"]["score"],                  clean_rep["completeness"]["score"]),
                ("Uniqueness",    raw_rep["uniqueness"]["score"],                    clean_rep["uniqueness"]["score"]),
                ("Consistency",   raw_rep["consistency"]["score"],                   clean_rep["consistency"]["score"]),
                ("Validity",      raw_rep["validity"]["score"],                      clean_rep["validity"]["score"]),
            ]
            score_start = row
            for label, bef, aft in score_data:
                ws.write(row, 0, label,  cell_fmt)
                ws.write(row, 1, bef,    num_fmt)
                ws.write(row, 2, aft,    good_fmt if aft >= bef else bad_fmt)
                row += 1

            chart = wb.add_chart({"type": "column"})
            chart.add_series({"name": "Before", "categories": ["📊 Summary", score_start, 0, row-1, 0],
                               "values": ["📊 Summary", score_start, 1, row-1, 1], "fill": {"color": "#FFB703"}})
            chart.add_series({"name": "After",  "categories": ["📊 Summary", score_start, 0, row-1, 0],
                               "values": ["📊 Summary", score_start, 2, row-1, 2], "fill": {"color": "#06D6A0"}})
            chart.set_title({"name": "Quality Scores Before vs After"})
            chart.set_y_axis({"min": 0, "max": 100})
            chart.set_size({"width": 480, "height": 280})
            ws.insert_chart(row + 2, 0, chart)

            # ── Sheet 2: Cleaned Data ─────────────────────────────────────────
            df_clean.to_excel(writer, sheet_name="🧹 Cleaned Data", index=False)
            ws2 = writer.sheets["🧹 Cleaned Data"]
            for ci, col in enumerate(df_clean.columns):
                ws2.write(0, ci, col, hdr_fmt)
                ws2.set_column(ci, ci, max(12, len(str(col)) + 4))

            # ── Sheet 3: Column Stats ─────────────────────────────────────────
            ws3 = wb.add_worksheet("📈 Column Stats")
            ws3.hide_gridlines(2)
            col_stats = clean_rep["column_stats"]
            stat_cols = ["Column","dtype","non_null","null_count","null_pct","unique","min","max","mean","median","std","top_value","top_freq"]
            for ci, h in enumerate(stat_cols):
                ws3.write(0, ci, h, hdr_fmt)
                ws3.set_column(ci, ci, 14)

            for ri, (col, info) in enumerate(col_stats.items(), start=1):
                row_data = [col] + [info.get(k, "") for k in stat_cols[1:]]
                for ci, val in enumerate(row_data):
                    ws3.write(ri, ci, val if val is not None else "", cell_fmt)

            # ── Sheet 4: Audit Log ────────────────────────────────────────────
            ws4 = wb.add_worksheet("🔍 Audit Log")
            ws4.hide_gridlines(2)
            ws4.set_column("A:A", 22)
            ws4.set_column("B:B", 80)
            ws4.write(0, 0, "Step",   hdr_fmt)
            ws4.write(0, 1, "Detail", hdr_fmt)
            for ri, entry in enumerate(audit, start=1):
                ws4.write(ri, 0, entry.get("step",   ""), cell_fmt)
                ws4.write(ri, 1, entry.get("detail", ""), cell_fmt)

            # ── Sheet 5: Raw Data ─────────────────────────────────────────────
            df_raw.head(500).to_excel(writer, sheet_name="📂 Raw Data (Sample)", index=False)
            ws5 = writer.sheets["📂 Raw Data (Sample)"]
            for ci, col in enumerate(df_raw.columns):
                ws5.write(0, ci, col, hdr_fmt)
                ws5.set_column(ci, ci, max(12, len(str(col)) + 4))

        logger.info(f"Excel report saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  HTML TEMPLATE  (Jinja2)
# ══════════════════════════════════════════════════════════════════════════════
_HTML_TEMPLATE = Template(r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet"/>
<style>
  :root{
    --primary:#6C63FF;--secondary:#48CAE4;--success:#06D6A0;
    --warning:#FFB703;--danger:#EF476F;
    --bg:#0F0F1A;--card:#1A1A2E;--card2:#16213E;
    --text:#E0E0FF;--muted:#9090BB;--border:#2A2A4A;
  }
  *{box-sizing:border-box;margin:0;padding:0;}
  body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;padding:0 0 60px;}

  /* ── Header ── */
  .header{background:linear-gradient(135deg,#1A1A2E 0%,#16213E 50%,#0F3460 100%);
    padding:48px 60px 40px;border-bottom:1px solid var(--border);position:relative;overflow:hidden;}
  .header::before{content:'';position:absolute;top:-80px;right:-80px;
    width:320px;height:320px;border-radius:50%;
    background:radial-gradient(circle,rgba(108,99,255,.25) 0%,transparent 70%);}
  .header h1{font-size:2.4rem;font-weight:700;
    background:linear-gradient(90deg,var(--primary),var(--secondary));
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:6px;}
  .header p{color:var(--muted);font-size:.95rem;}
  .badge{display:inline-block;padding:3px 12px;border-radius:20px;
    background:rgba(108,99,255,.2);border:1px solid var(--primary);
    color:var(--primary);font-size:.78rem;font-weight:600;margin-top:10px;}

  /* ── Layout ── */
  .container{max-width:1280px;margin:0 auto;padding:0 40px;}
  .section{margin-top:44px;}
  .section-title{font-size:1.2rem;font-weight:600;color:var(--text);
    margin-bottom:18px;padding-bottom:8px;
    border-bottom:2px solid var(--border);display:flex;align-items:center;gap:10px;}
  .section-title span{font-size:1.4rem;}

  /* ── KPI Grid ── */
  .kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px;}
  .kpi-card{background:var(--card);border:1px solid var(--border);border-radius:16px;
    padding:22px 20px;position:relative;overflow:hidden;
    transition:transform .2s,box-shadow .2s;}
  .kpi-card:hover{transform:translateY(-4px);box-shadow:0 12px 32px rgba(0,0,0,.4);}
  .kpi-card::after{content:'';position:absolute;bottom:0;left:0;right:0;
    height:3px;border-radius:0 0 16px 16px;}
  .kpi-icon{font-size:1.8rem;margin-bottom:8px;}
  .kpi-val{font-size:1.8rem;font-weight:700;margin-bottom:4px;}
  .kpi-label{font-size:.78rem;color:var(--muted);font-weight:500;text-transform:uppercase;letter-spacing:.06em;}

  /* ── Comparison Table ── */
  .table-wrap{overflow-x:auto;border-radius:12px;border:1px solid var(--border);}
  table{width:100%;border-collapse:collapse;font-size:.88rem;}
  thead th{background:var(--card2);padding:12px 16px;text-align:left;
    font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;font-size:.78rem;}
  tbody tr{border-top:1px solid var(--border);transition:background .15s;}
  tbody tr:hover{background:rgba(108,99,255,.08);}
  tbody td{padding:11px 16px;}
  .tag-good{color:var(--success);font-weight:600;}
  .tag-bad {color:var(--danger); font-weight:600;}
  .tag-warn{color:var(--warning);font-weight:600;}

  /* ── Charts ── */
  .chart-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:20px;}
  .chart-card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:24px;}
  .chart-card h3{font-size:1rem;font-weight:600;margin-bottom:16px;color:var(--muted);}
  .chart-card img{width:100%;border-radius:8px;}

  /* ── Audit log ── */
  .audit-entry{display:flex;gap:12px;padding:10px 0;border-bottom:1px solid var(--border);font-size:.84rem;}
  .audit-step{min-width:140px;color:var(--primary);font-weight:600;font-size:.78rem;text-transform:uppercase;}
  .audit-detail{color:var(--muted);}

  /* ── Data preview ── */
  .preview-wrap{overflow-x:auto;border-radius:12px;border:1px solid var(--border);max-height:420px;overflow-y:auto;}
  .preview-wrap table{font-size:.78rem;}
  .preview-wrap thead th{position:sticky;top:0;z-index:2;background:#0F3460;}

  /* ── Issues ── */
  .issue-item{background:rgba(239,71,111,.08);border-left:3px solid var(--danger);
    border-radius:0 8px 8px 0;padding:10px 14px;margin-bottom:8px;font-size:.86rem;}

  /* ── Footer ── */
  .footer{margin-top:60px;text-align:center;color:var(--muted);font-size:.8rem;}
</style>
</head>
<body>

<div class="header">
  <h1>{{ title }}</h1>
  <p>{{ subtitle }}</p>
  <span class="badge">Generated {{ generated_at }}</span>
</div>

<div class="container">

  <!-- KPI Cards -->
  <div class="section">
    <div class="section-title"><span>⚡</span> Key Metrics</div>
    <div class="kpi-grid">
      {% for kpi in kpis %}
      <div class="kpi-card" style="border-top:2px solid {{ kpi.color }};">
        <div class="kpi-icon">{{ kpi.icon }}</div>
        <div class="kpi-val" style="color:{{ kpi.color }};">{{ kpi.value }}</div>
        <div class="kpi-label">{{ kpi.label }}</div>
      </div>
      {% endfor %}
    </div>
  </div>

  <!-- Issues -->
  {% if raw_rep.issues %}
  <div class="section">
    <div class="section-title"><span>⚠️</span> Issues Found in Raw Data</div>
    {% for issue in raw_rep.issues %}
    <div class="issue-item">{{ issue }}</div>
    {% endfor %}
  </div>
  {% endif %}

  <!-- Score Gauge Chart -->
  {% if charts.score_gauge %}
  <div class="section">
    <div class="section-title"><span>📊</span> Quality Score Comparison</div>
    <div class="chart-card">
      <img src="data:image/png;base64,{{ charts.score_gauge }}" alt="Score Gauges"/>
    </div>
  </div>
  {% endif %}

  <!-- Before / After Table -->
  <div class="section">
    <div class="section-title"><span>🔄</span> Before vs After Cleaning</div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Metric</th><th>Before</th><th>After</th></tr></thead>
        <tbody>
          {% for row in comparison %}
          <tr>
            <td><strong>{{ row.metric }}</strong></td>
            <td class="tag-warn">{{ row.before }}</td>
            <td class="tag-good">{{ row.after }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </div>

  <!-- Charts -->
  <div class="section">
    <div class="section-title"><span>📈</span> Visual Analysis</div>
    <div class="chart-grid">
      {% if charts.missing_heatmap %}
      <div class="chart-card">
        <h3>Missing Values (Raw Data)</h3>
        <img src="data:image/png;base64,{{ charts.missing_heatmap }}" alt="Missing Heatmap"/>
      </div>
      {% endif %}
      {% if charts.correlation %}
      <div class="chart-card">
        <h3>Correlation Matrix (Cleaned)</h3>
        <img src="data:image/png;base64,{{ charts.correlation }}" alt="Correlation"/>
      </div>
      {% endif %}
    </div>
    {% if charts.distributions %}
    <div class="chart-card" style="margin-top:20px;">
      <h3>Distributions (Cleaned Data)</h3>
      <img src="data:image/png;base64,{{ charts.distributions }}" alt="Distributions"/>
    </div>
    {% endif %}
  </div>

  <!-- Data Preview -->
  <div class="section">
    <div class="section-title"><span>🗃️</span> Cleaned Data Preview</div>
    <div class="preview-wrap">
      <table>
        <thead><tr>{% for col in df_preview.columns %}<th>{{ col }}</th>{% endfor %}</tr></thead>
        <tbody>
          {% for _, row in df_preview.iterrows() %}
          <tr>{% for val in row %}<td>{{ val }}</td>{% endfor %}</tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </div>

  <!-- Audit Log -->
  <div class="section">
    <div class="section-title"><span>🔍</span> Cleaning Audit Log</div>
    {% for entry in audit %}
    <div class="audit-entry">
      <span class="audit-step">{{ entry.step }}</span>
      <span class="audit-detail">{{ entry.detail }}</span>
    </div>
    {% endfor %}
  </div>

</div>

<div class="footer">
  <p>Data Cleaning &amp; Reporting Automation &nbsp;·&nbsp; {{ generated_at }}</p>
</div>

</body>
</html>
""")
