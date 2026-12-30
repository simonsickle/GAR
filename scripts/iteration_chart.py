"""Render the primary comparison for Markdown readers without JavaScript."""

from html import escape

LABELS = {
    "rag": "One-pass RAG",
    "gar": "One-pass GAR",
    "iterative": "Iterative RAG",
    "refine-rag": "RAG + follow-up",
    "matched-rag": "Matched RAG",
    "igar": "Iterative GAR",
}


def chart(experiment):
    scores = experiment["scores"]
    count = experiment["n"]
    ink = "#152c29"
    mute = "#465e59"
    accent = "#006856"
    pale = "#9bb7b2"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="550" viewBox="0 0 1080 550" role="img" aria-labelledby="heading desc">',
        '<title id="heading">GAR · Exact answer and evidence accuracy on HotpotQA</title>',
        '<desc id="desc">The darker section represents answers that also cited exactly the annotated passages. '
        + escape(
            " ".join(
                f"{label} {scores[k]['em']:.1%} exact, {scores[k]['grounded_em']:.1%} with all and only the reference passages."
                for k, label in LABELS.items()
            )
        )
        + "</desc>",
        '<rect width="1080" height="550" fill="#f7f9f5" rx="14"/>',
        '<g font-family="system-ui, sans-serif" font-variant-numeric="tabular-nums">',
    ]

    def text(x, y, value, size=18, weight=450, fill=ink, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{align}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, fill):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>')

    text(36, 42, "GAR    /    STUDY 02", 15, 720, accent)
    text(
        1042,
        42,
        f"Qwen4   ·   {count:,} HotpotQA questions   ·   Five final passages",
        17,
        500,
        mute,
        "end",
    )
    text(36, 95, "Answer accuracy and supporting evidence", 35, 600)
    rect(37, 121, 20, 14, pale)
    text(69, 135, "Exact answer", 17, 500, mute)
    rect(236, 121, 20, 14, accent)
    text(269, 135, "Exact answer with exactly the reference passages cited", 17, 500, mute)
    text(36, 188, "Method", 16, 600, mute)
    origin, width = 275, 400
    for j in range(5):
        text(origin + width * j / 4, 188, f"{j * 25}%", 14, 500, mute, "middle")
    for x, label in ((776, "Exact"), (914, "With sources"), (1042, "Mean time")):
        text(x, 188, label, 16, 600, mute, "end")
    for i, (key, label) in enumerate(LABELS.items()):
        y = 202 + 47 * i
        values = scores[key]
        if key == "igar":
            rect(23, y, 1034, 47, "#dfefe8")
        rect(36, y, 1006, 1, "#d5e1dd")
        weight = 700 if key == "igar" else 500
        text(36, y + 31, label, 19, weight)
        rect(origin, y + 14, width, 19, "#e5ebe7")
        rect(origin, y + 14, width * values["em"], 19, pale)
        rect(origin, y + 14, width * values["grounded_em"], 19, accent)
        text(776, y + 31, f"{values['em']:.1%}", 19, weight, ink, "end")
        text(914, y + 31, f"{values['grounded_em']:.1%}", 19, weight, accent, "end")
        text(1042, y + 31, f"{values['seconds']:.2f} s", 19, weight, ink, "end")
    text(
        36,
        522,
        "Same questions and local model for every method. Additional searches and model calls count toward time.",
        17,
        450,
        mute,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])
