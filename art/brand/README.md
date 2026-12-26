# Cairnhold brand guide

Old stones with something growing out of them: a cairn with a keep on top, and
antlers behind it.

<img src="logo/stacked-on-light.png" width="380" alt="Cairnhold logo: a stone cairn with a keep on top and antlers behind it">

## Logo

| Files in `logo/` | Use |
| --- | --- |
| `wide-*` | First choice: page headers, documents |
| `stacked-*` | Square or tall spaces: title screen, posters |
| `mark-*` | Where the name is already nearby |
| `word-*` | Where the mark is already nearby |
| `small` | 32 pixels and fewer |

Each has a version for dark grounds (`on-dark`) and light ones (`on-light`), and one
colour versions in `black` and `white` for print, stamps and busy pictures. All have
see-through backgrounds except `small`. Use the SVG where you can. The PNGs are 1024
pixels on their longer side.

- Leave space around the logo at least as wide as the keep.
- Don't stretch it, recolour it, add effects or set the name in another font.

## Colours

They are in [`colors.json`](colors.json).

| Colour | Hex | Use |
| --- | --- | --- |
| Bone | `#e0dac4` | Light grounds, text on dark |
| Stone | `#b7ab90` | Shading, quiet lines |
| Moss | `#53632f` | Secondary panels and edges |
| Deep moss | `#3c4a26` | Icon ground, buttons |
| Barrow | `#191d19` | Dark grounds, text on light |
| Antler | `#b98d52` | Frames and ornament |
| Barrow fire | `#e27a33` | The one thing to notice: main button, warnings |
| Valemark teal | `#1c756e` | The Valemark |
| Valemark gold | `#c79a4b` | The Valemark's trim |

`build.py` checks the contrast of text in these pairs, and that the pairs which must be
told apart stay so for people who see no red, green or blue:

- Text: bone on barrow, moss or deep moss; barrow on bone, antler or barrow fire; barrow
  fire on barrow.
- Apart: Valemark teal from barrow fire and antler; barrow fire from bone and moss.

Still give states a shape or a word as well as a colour.

## Fonts

- **Almendra SC** for titles and names, 20 pixels or larger. Never for sentences.
- **Alegreya Sans** for everything else: Regular for text, Medium for labels, Bold for
  numbers that matter.

Both are under the SIL Open Font License, which is beside them in `fonts/`. They come from
[Google Fonts](https://github.com/google/fonts).

## Crests

| The Valemark | The Hollow Court |
| --- | --- |
| <img src="crests/valemark.png" width="150" alt="Shield with a lance above a bridge over a river"> | <img src="crests/hollow-court.png" width="150" alt="Barrow stone with a stag's skull with fire in its eyes"> |
| A lance and a bridge over the river, on a shield | A stag's skull with fire in its eyes, on a barrow stone |

The antlers in the logo are close to the Hollow Court's, so show both factions in
pictures that stand for the whole game.

## Pictures

Render them at twice the size they are shown at, from the high-detail models. Keep the
ground dark and plain on the side where text goes.

## Changing the logo

Everything is drawn by `build.py`, with no outside art except the fonts. It needs Python
with numpy and fonttools, and Chrome for the PNGs:

```sh
python3 art/brand/build.py "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```
