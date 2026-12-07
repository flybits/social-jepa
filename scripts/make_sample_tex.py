#!/usr/bin/env python
r"""Generate a LaTeX inspection file from a LID-Bench observed-episode parquet.

Usage:
    python scripts/make_sample_tex.py \
        --input data/lid1k_v1/lid1k_observed.parquet \
        --output sample_episodes.tex \
        --n-episodes 5
"""
from __future__ import annotations

import argparse
import re
import textwrap

import pandas as pd

TRAIT_NAMES = ["openness", "patience", "expertise"]
DYNAMIC_NAMES = ["trust", "resistance", "arousal", "load", "confusion", "stress"]

_LATEX_ESCAPES = {
    "\\": "\\textbackslash{}",
    "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}",
    "~": "\\textasciitilde{}",
    "^": "\\textasciicircum{}",
}
_LATEX_ESCAPE_RE = re.compile("|".join(re.escape(ch) for ch in _LATEX_ESCAPES))


def _level(val: float) -> str:
    if val < 0.3:
        return "low"
    if val > 0.7:
        return "high"
    return "medium"


def _escape(s: str) -> str:
    """Escape special LaTeX chars in user/agent text."""
    return _LATEX_ESCAPE_RE.sub(lambda m: _LATEX_ESCAPES[m.group()], s)


def select_episodes(df: pd.DataFrame, n: int) -> list[str]:
    """Pick n episodes ranked by the std of trust over the episode.

    First the top episode of each domain, then the highest-ranked remaining
    episodes from any domain.
    """
    eps = df.groupby("episode_id").agg(
        domain=("domain", "first"),
        split=("split_id", "first"),
        trust_std=("Z_tp1_trust", "std"),
    ).reset_index()

    selected = []
    for domain in eps["domain"].unique():
        sub = eps[eps["domain"] == domain].sort_values("trust_std", ascending=False)
        if len(sub) > 0 and len(selected) < n:
            selected.append(sub.iloc[0]["episode_id"])

    remaining = eps[~eps["episode_id"].isin(selected)].sort_values("trust_std", ascending=False)
    for _, row in remaining.iterrows():
        if len(selected) >= n:
            break
        selected.append(row["episode_id"])

    return selected[:n]


def episode_to_latex(df_ep: pd.DataFrame, ep_idx: int, ep_id: str) -> str:
    """Convert one episode's dataframe rows to LaTeX."""
    domain = df_ep.iloc[0].get("domain", "Unknown")
    split = df_ep.iloc[0].get("split_id", "unknown")
    template_fam = df_ep.iloc[0].get("template_family", "?")
    n_turns = len(df_ep)

    trait_rows = "\n    ".join(
        f"  \\textbf{{{name.capitalize()} (trait):}} & {df_ep.iloc[0][f'Z_t_{name}']:.2f} \\\\"
        for name in TRAIT_NAMES
    )

    stat_lines = []
    for coord in DYNAMIC_NAMES:
        vals = df_ep[f"Z_tp1_{coord}"].values
        stat_lines.append(
            f"  {coord} & {vals.mean():.3f} & {vals.std():.3f} & "
            f"{vals.min():.3f} & {vals.max():.3f} \\\\"
        )

    stats_table = "\n".join(stat_lines)

    section_title = f"Episode {ep_idx + 1}: {domain} ({split})"
    header = textwrap.dedent(f"""\
    \\newpage
    \\section{{{section_title}}}

    \\medskip
    \\begin{{tabular}}{{@{{}}ll@{{}}}}
      \\textbf{{Episode ID:}} & \\texttt{{{_escape(ep_id)}}} \\\\
      \\textbf{{Split:}} & \\texttt{{{split}}} \\\\
      \\textbf{{Domain:}} & {domain} \\\\
      \\textbf{{Template family:}} & {template_fam} \\\\
      \\textbf{{Turns:}} & {n_turns} \\\\
    {trait_rows}
    \\end{{tabular}}

    \\medskip
    \\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
      \\toprule
      \\textbf{{Coordinate}} & \\textbf{{Mean}} & \\textbf{{Std}} & \\textbf{{Min}} & \\textbf{{Max}} \\\\
      \\midrule
    {stats_table}
      \\bottomrule
    \\end{{tabular}}
    """)

    turns = []
    for _, row in df_ep.iterrows():
        t = int(row.get("t", 0))
        action = row["action_name"]
        dt = row.get("delta_t", 0.0)
        agent = _escape(str(row.get("agent_utterance", "")))
        user = _escape(str(row.get("user_response", "")))

        state_parts = []
        for coord in DYNAMIC_NAMES:
            v = float(row[f"Z_tp1_{coord}"])
            state_parts.append(f"{coord}={v:.2f}~({_level(v)})")
        state_str = ", ".join(state_parts)

        turns.append(
            f"\\turnheader{{{t}}}{{{action}}}{{{dt:.2f}}}\n\n"
            f"\\agentlabel {agent}\n\n"
            f"\\userlabel {user}\n\n"
            f"\\statelabel {state_str}\n"
        )

    return header + "\n".join(turns)


def make_tex(
    parquet_path: str,
    output_path: str,
    n_episodes: int = 5,
    title: str = "LID-Bench v1.0 sample episodes",
) -> None:
    df = pd.read_parquet(parquet_path)

    total_eps = df["episode_id"].nunique()
    total_rows = len(df)
    turns_per_ep = total_rows // total_eps if total_eps > 0 else 0
    domains = ", ".join(sorted(df["domain"].unique())) if "domain" in df.columns else "?"

    ep_ids = select_episodes(df, n_episodes)

    preamble = textwrap.dedent(f"""\
    \\documentclass[10pt, letterpaper]{{article}}
    \\usepackage[margin=0.85in]{{geometry}}
    \\usepackage{{xcolor}}
    \\usepackage{{enumitem}}
    \\usepackage{{amsmath}}
    \\usepackage{{hyperref}}
    \\usepackage{{tabularx}}
    \\usepackage{{booktabs}}

    \\definecolor{{agentblue}}{{HTML}}{{1565C0}}
    \\definecolor{{usergreen}}{{HTML}}{{2E7D32}}
    \\definecolor{{metabrown}}{{HTML}}{{6D4C41}}

    \\setlength{{\\parindent}}{{0pt}}
    \\setlength{{\\parskip}}{{4pt}}

    \\newcommand{{\\turnheader}}[3]{{%
      \\medskip\\noindent\\rule{{\\linewidth}}{{0.4pt}}\\\\[2pt]
      {{\\bfseries\\color{{metabrown}} Turn $t=#1$\\quad Action: #2\\quad $\\Delta t = #3$}}\\\\[4pt]
    }}
    \\newcommand{{\\agentlabel}}{{{{\\bfseries\\color{{agentblue}}Agent:}} }}
    \\newcommand{{\\userlabel}}{{{{\\bfseries\\color{{usergreen}}User:}} }}
    \\newcommand{{\\statelabel}}{{{{\\bfseries\\color{{metabrown}}$Z_{{t+1}}$:}} }}

    \\title{{%
      \\textbf{{Full Dialogue Episodes for Inspection}}\\\\[4pt]
      \\large Dataset: \\texttt{{{_escape(title)}}}
    }}
    \\author{{Social-JEPA Data Inspection}}
    \\date{{}}

    \\begin{{document}}
    \\maketitle

    \\section*{{Overview}}

    \\begin{{tabular}}{{@{{}}ll@{{}}}}
      \\textbf{{Source:}} & \\texttt{{{_escape(parquet_path)}}} \\\\
      \\textbf{{Total episodes:}} & {total_eps} \\\\
      \\textbf{{Turns per episode:}} & {turns_per_ep} \\\\
      \\textbf{{Total rows:}} & {total_rows:,} \\\\
      \\textbf{{Domains:}} & {domains} \\\\
    \\end{{tabular}}

    \\medskip
    {n_episodes} episodes selected for inspection (one per domain where possible, sorted by state variance):
    \\begin{{enumerate}}[leftmargin=*,nosep]
    """)

    ep_list_items = []
    for ep_id in ep_ids:
        sub = df[df["episode_id"] == ep_id]
        domain = sub.iloc[0].get("domain", "?")
        split = sub.iloc[0].get("split_id", "?")
        traits_str = ", ".join(f"{name}={sub.iloc[0][f'Z_t_{name}']:.2f}" for name in TRAIT_NAMES)
        ep_list_items.append(
            f"  \\item \\textbf{{{_escape(ep_id)}}} --- {domain}, {split}; {traits_str}"
        )

    preamble += "\n".join(ep_list_items)
    preamble += "\n\\end{enumerate}\n"

    episodes_tex = []
    for i, ep_id in enumerate(ep_ids):
        df_ep = df[df["episode_id"] == ep_id].sort_values("t")
        episodes_tex.append(episode_to_latex(df_ep, i, ep_id))

    footer = "\n\\end{document}\n"

    with open(output_path, "w") as f:
        f.write(preamble)
        for ep in episodes_tex:
            f.write(ep)
        f.write(footer)

    print(f"Written {output_path} with {n_episodes} episodes ({total_rows} total rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate LaTeX inspection file from parquet")
    parser.add_argument("--input", required=True, help="Path to lid1k_observed.parquet")
    parser.add_argument("--output", required=True, help="Output .tex path")
    parser.add_argument("--n-episodes", type=int, default=5, help="Number of episodes to include")
    parser.add_argument("--title", default="LID-Bench v1.0 sample episodes", help="Dataset name printed under the document title")
    args = parser.parse_args()

    make_tex(args.input, args.output, args.n_episodes, args.title)
