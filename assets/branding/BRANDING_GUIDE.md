# UpstreamDrift Branding Guide

## The Logo

A white golfer at the top of the backswing over a green swing arc, on a navy
tile. It is original vector artwork made for this repository. There is one logo;
do not add a second one.

| File             | Role                                                       |
| ---------------- | ---------------------------------------------------------- |
| `logo.svg`       | Master. Edit this one                                      |
| `logo-small.svg` | The same mark, heavier and without the ball, for 16–24 px  |
| `logo.png`       | 512 px render for the README and documentation (generated) |

## Regenerating the Icons

```bash
python3 assets/branding/generate_logo_assets.py          # write every asset
python3 assets/branding/generate_logo_assets.py --check  # exit 1 if any is stale
python3 assets/branding/generate_social_preview.py       # social preview card
```

The first command needs PyQt6. Commit the SVG sources and the generated files
together; `tests/unit/assets/test_logo_assets.py` fails when they disagree.

| Surface                      | Files                                                           |
| ---------------------------- | --------------------------------------------------------------- |
| README, Sphinx               | `assets/branding/logo.png`                                      |
| PyQt launcher, title, splash | `src/launchers/assets/golf_logo.png`, `golf_logo.ico`           |
| Windows installer, shortcuts | `src/launchers/assets/golf_logo.ico`                            |
| Legacy setup shortcut        | `src/launchers/assets/golf_suite_unified.ico`                   |
| Tauri desktop app            | `ui/src-tauri/icons/` (PNG, ICO, ICNS, Store sizes)             |
| Web favicon and touch icon   | `ui/public/favicon.ico`, `app-icon.svg`, `apple-touch-icon.png` |
| Web launcher tiles           | `assets/logos/golf_logo.svg`                                    |

The full list with sizes is `ASSETS` in `generate_logo_assets.py`. Individual
tools and physics engines keep their own tile icons in `assets/logos/`.

## Color Palette

| Color | Hex       | Use                    |
| ----- | --------- | ---------------------- |
| Navy  | `#12294b` | Logo tile, backgrounds |
| Green | `#2fbf71` | Swing arc, accents     |
| White | `#ffffff` | Golfer, text on navy   |

## Usage Guidelines

- Keep the navy tile; the white golfer disappears on a light background without it.
- Leave clear space of at least one eighth of the logo's width on each side.
- Do not stretch, recolor, or add effects, and do not show it below 16 px.

## Application Code

Resolve the icon with `src.launchers.app_identity.resolve_canonical_icon()`, or
`get_default_icon()` from `src.shared.python.ui.qt.utils` in a standalone PyQt6
tool. Do not hard-code a new icon file.

## Social Preview Image

The GitHub social preview (`social-preview-upstreamdrift.png`, exact
1280x640, under 1 MB) is generated deterministically from the
checked-in LaTeX/mathtext source `social_preview_source.tex` and `logo.png`.
Edit the `.tex` source, regenerate, and commit both. An owner uploads the
generated PNG under Repository Settings → Social preview.
