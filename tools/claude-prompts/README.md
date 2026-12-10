# Prompts for Claude

Copy-paste prompts for producing page assets with Claude Code. Run Claude Code from the root of
this repository (the folder with `index.html`) and paste the whole prompt file.

| Prompt | Writes |
| --- | --- |
| [animate-teaser.md](animate-teaser.md) | `static/videos/teaser.mp4`, animated Fig. 1 |
| [animate-fig2.md](animate-fig2.md) | `static/videos/pipeline.mp4`, animated Fig. 2 |

Both videos are optional: the page shows the static figure until the file exists, then plays the
video once when it scrolls into view and settles on the static figure.

Best input is the figure's layered source (the design file the PDF was exported from, as SVG with
separate layers). If you have it, put it next to the prompt's other inputs and say so when you
paste the prompt; without it Claude works from the PDF.
