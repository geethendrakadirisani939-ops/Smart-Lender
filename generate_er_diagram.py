"""
generate_er_diagram.py
----------------------
Generates a professional ER Diagram image for Smart Lender database design.
Saves to outputs/er_diagram.png
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(16, 10))
fig.patch.set_facecolor("#0a0e1a")
ax.set_facecolor("#0a0e1a")
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")

# ── Color palette ──────────────────────────────────────────
C_HEADER_BLUE   = "#1e3a5f"
C_HEADER_GREEN  = "#1a4a2e"
C_HEADER_PURPLE = "#2d1b4e"
C_BODY          = "#0f1629"
C_BORDER_BLUE   = "#4f83ff"
C_BORDER_GREEN  = "#2ecc71"
C_BORDER_PURPLE = "#a78bfa"
C_TEXT_HEAD     = "#ffffff"
C_TEXT_PK       = "#fbbf24"
C_TEXT_FK       = "#38bdf8"
C_TEXT_FIELD    = "#cbd5e1"
C_TEXT_TYPE     = "#64748b"
C_LINE          = "#475569"


def draw_entity(ax, x, y, width, height, title, fields,
                header_color, border_color, row_h=0.42):
    """Draw one ER entity box."""
    # Shadow
    shadow = FancyBboxPatch((x + 0.07, y - 0.07), width, height,
                             boxstyle="round,pad=0.05",
                             linewidth=0, facecolor="black", alpha=0.4,
                             zorder=1)
    ax.add_patch(shadow)

    # Body
    body = FancyBboxPatch((x, y), width, height,
                           boxstyle="round,pad=0.05",
                           linewidth=2, edgecolor=border_color,
                           facecolor=C_BODY, zorder=2)
    ax.add_patch(body)

    # Header background
    header_h = 0.62
    header = FancyBboxPatch((x, y + height - header_h), width, header_h,
                             boxstyle="round,pad=0.05",
                             linewidth=0, facecolor=header_color, zorder=3)
    ax.add_patch(header)

    # Header border bottom line
    ax.plot([x, x + width], [y + height - header_h, y + height - header_h],
            color=border_color, linewidth=1.5, zorder=4)

    # Title
    ax.text(x + width / 2, y + height - header_h / 2, title,
            ha="center", va="center", fontsize=11, fontweight="bold",
            color=C_TEXT_HEAD, zorder=5, fontfamily="monospace")

    # Fields
    for i, (fname, ftype, flag) in enumerate(fields):
        fy = y + height - header_h - (i + 1) * row_h + row_h * 0.35

        # Row divider
        ax.plot([x + 0.08, x + width - 0.08],
                [fy + row_h - 0.04, fy + row_h - 0.04],
                color="#1e293b", linewidth=0.8, zorder=3)

        # Field icon / key indicator
        if flag == "PK":
            ax.text(x + 0.22, fy, "\u2605", ha="center", va="center",
                    fontsize=9, color=C_TEXT_PK, zorder=5)
            name_color = C_TEXT_PK
        elif flag == "FK":
            ax.text(x + 0.22, fy, "\u25C6", ha="center", va="center",
                    fontsize=8, color=C_TEXT_FK, zorder=5)
            name_color = C_TEXT_FK
        else:
            ax.text(x + 0.22, fy, "\u25A1", ha="center", va="center",
                    fontsize=7, color="#334155", zorder=5)
            name_color = C_TEXT_FIELD

        ax.text(x + 0.38, fy, fname, ha="left", va="center",
                fontsize=8.5, color=name_color, zorder=5, fontfamily="monospace")
        ax.text(x + width - 0.12, fy, ftype, ha="right", va="center",
                fontsize=7.5, color=C_TEXT_TYPE, zorder=5, fontfamily="monospace",
                style="italic")


def draw_relation(ax, x1, y1, x2, y2, label_left="1", label_right="N"):
    """Draw a relationship line between two entities."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=C_LINE,
                                lw=1.8, mutation_scale=14),
                zorder=1)
    mx = (x1 + x2) / 2
    my = (y1 + y2) / 2
    ax.text(x1 + 0.18, y1, label_left, fontsize=9, color="#94a3b8",
            fontweight="bold", zorder=6)
    ax.text(x2 - 0.28, y2, label_right, fontsize=9, color="#94a3b8",
            fontweight="bold", zorder=6)


# ── Entity definitions ──────────────────────────────────────

# APPLICANT (left)
applicant_fields = [
    ("ApplicantID",      "VARCHAR(10)", "PK"),
    ("Gender",           "ENUM",        ""),
    ("MaritalStatus",    "ENUM",        ""),
    ("Dependents",       "ENUM",        ""),
    ("Education",        "ENUM",        ""),
    ("EmploymentStatus", "ENUM",        ""),
    ("ApplicantIncome",  "DECIMAL",     ""),
    ("CoapplicantIncome","DECIMAL",     ""),
]
ent_h_a = 0.62 + len(applicant_fields) * 0.42
draw_entity(ax, x=0.6, y=10 - ent_h_a - 0.5, width=4.2, height=ent_h_a,
            title="  APPLICANT",
            fields=applicant_fields,
            header_color=C_HEADER_BLUE, border_color=C_BORDER_BLUE)

# LOAN (center)
loan_fields = [
    ("LoanID",           "VARCHAR(10)", "PK"),
    ("ApplicantID",      "VARCHAR(10)", "FK"),
    ("LoanAmount",       "DECIMAL",     ""),
    ("LoanAmountTerm",   "INT",         ""),
    ("CreditHistory",    "TINYINT(1)",  ""),
    ("PropertyArea",     "ENUM",        ""),
]
ent_h_l = 0.62 + len(loan_fields) * 0.42
draw_entity(ax, x=5.9, y=10 - ent_h_l - 0.5, width=4.2, height=ent_h_l,
            title="  LOAN",
            fields=loan_fields,
            header_color=C_HEADER_GREEN, border_color=C_BORDER_GREEN)

# PREDICTION (right)
prediction_fields = [
    ("PredictionID",     "INT (AUTO)", "PK"),
    ("LoanID",           "VARCHAR(10)","FK"),
    ("ModelUsed",        "VARCHAR(50)",""),
    ("PredictionStatus", "ENUM",       ""),
    ("ConfidenceScore",  "DECIMAL",    ""),
    ("Timestamp",        "DATETIME",   ""),
]
ent_h_p = 0.62 + len(prediction_fields) * 0.42
draw_entity(ax, x=11.2, y=10 - ent_h_p - 0.5, width=4.2, height=ent_h_p,
            title="  PREDICTION",
            fields=prediction_fields,
            header_color=C_HEADER_PURPLE, border_color=C_BORDER_PURPLE)

# ── Relationship lines ──────────────────────────────────────
mid_a_y = 10 - ent_h_a / 2 - 0.5
mid_l_y = 10 - ent_h_l / 2 - 0.5
mid_p_y = 10 - ent_h_p / 2 - 0.5

# APPLICANT →|── LOAN  (1 to N)
draw_relation(ax,
              x1=0.6 + 4.2, y1=mid_a_y,
              x2=5.9,        y2=mid_l_y,
              label_left="1", label_right="N")

# LOAN →|── PREDICTION  (1 to N)
draw_relation(ax,
              x1=5.9 + 4.2, y1=mid_l_y,
              x2=11.2,       y2=mid_p_y,
              label_left="1", label_right="N")

# ── Title ───────────────────────────────────────────────────
ax.text(8, 9.7, "Smart Lender  –  Entity Relationship Diagram",
        ha="center", va="center", fontsize=15, fontweight="bold",
        color="white", fontfamily="sans-serif")
ax.text(8, 9.3, "Database Design  |  MVC Architecture  |  Three-Entity Model",
        ha="center", va="center", fontsize=9,
        color="#64748b", fontfamily="sans-serif")

# ── Legend ──────────────────────────────────────────────────
legend_x, legend_y = 0.6, 0.85
ax.text(legend_x, legend_y + 0.25, "Legend", fontsize=8.5,
        color="#94a3b8", fontweight="bold")
ax.text(legend_x,        legend_y, "\u2605  Primary Key (PK)", fontsize=8,
        color=C_TEXT_PK)
ax.text(legend_x + 2.2,  legend_y, "\u25C6  Foreign Key (FK)", fontsize=8,
        color=C_TEXT_FK)
ax.text(legend_x + 4.4,  legend_y, "\u25A1  Attribute", fontsize=8,
        color=C_TEXT_FIELD)
ax.text(legend_x + 6.2,  legend_y, "1 \u2192 N  Relationship", fontsize=8,
        color="#94a3b8")

plt.tight_layout(pad=0.2)
plt.savefig("outputs/er_diagram.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("ER Diagram saved -> outputs/er_diagram.png")
