# Offline HTML Swing Report

Writes one swing's results as a web page that needs no server and no network
(#18234). The page holds charts, videos, a 3D model and a plain-language text for
every showcase and package item.

From a clean checkout, this one command builds the report on the synthetic
swing (no data files or videos needed; open `demo/report.html`):

```bash
git submodule update --init vendor/ud-tools && python3 -m src.tools.swing_report_package.html_report --demo --out demo
```

It needs the project's core dependencies (`pip install -e .`). Other forms:

```bash
# An invented swing, to see what the report looks like
python3 -m src.tools.swing_report_package.html_report --demo --out demo
# A report data folder (#18229), with showcase videos and a 3D scene
python3 -m src.tools.swing_report_package.html_report DATA_FOLDER \
  --videos VIDEO_FOLDER --scene swing.npz --out report
```

| Option             | Effect                                                   |
| ------------------ | -------------------------------------------------------- |
| `--profile full`   | Everything. The default.                                 |
| `--profile fast`   | No videos: charts and the 3D model only.                 |
| `--single-file`    | One HTML file. Videos go inside it, up to 200 MB in all. |
| `--videos FOLDER`  | Videos named after an item, such as `sway.mp4`.          |
| `--scene FILE.npz` | The 3D model. `../model_viewer/scene.py` has the format. |

For a PDF, print the page from a browser. Videos are left out of the print.

## Input

`content.py` defines the report document and refuses anything that does not fit.
`report_data_source.py` makes one from a report data folder. The folder must pass
`validate_report_data` (#18229), or no page is written; this needs the
`swing-report` extra (`pip install -e ".[swing-report]"`). The folder holds no flags, so such a report
says that no flags were checked. To show flags, give a document that has them.

An outlier must state its range and how many reference swings the range comes from.
Fewer than 30 marks it provisional. That number is a display choice, not a
statistical test.

The report shows the results it is given. It does not work out or check any
biomechanics.

## Decision: No Quarto

Quarto was tried and is not used. Measured on 2026-12-30 with Quarto 1.8.26 on one
Windows workstation that was also running other work:

|                       | Quarto, one heading and one line | This template, full demo without video |
| --------------------- | -------------------------------- | -------------------------------------- |
| Time to write         | 18 s and 29 s (two runs)         | 0.2 s, or 4.5 s with Python's start    |
| Size of one HTML file | 1.2 MB                           | 0.4 MB                                 |
| Extra installation    | 450 MB                           | None                                   |

Quarto is good at typeset text, citations and running code cells. This report has
none of those. The charts, the shared clock and the 3D model would still have to be
the same hand-written JavaScript, placed in a raw HTML block. Look at this again if
the report needs long typeset text or a Word version.
