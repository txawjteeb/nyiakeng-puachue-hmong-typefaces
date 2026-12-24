# Nyiakeng Puachue Hmong typefaces

Seven font families for the Nyiakeng Puachue Hmong script (U+1E100 to U+1E14F) with matching English and European letters, for video, print, web and phones.

![All seven families](documentation/all-families.png)

| Family | Styles | Look |
| --- | --- | --- |
| Nyiakeng Puachue Hmong Hand | Regular, Bold | Rounded handwriting that leans right. Three versions of each letter take turns. |
| Nyiakeng Puachue Hmong Pen | Regular | Quick ballpoint writing. Five versions of each letter take turns. |
| Nyiakeng Puachue Hmong Brush | Regular, Italic | Paintbrush calligraphy in smooth ink. Italic has the stronger tilt. Three versions of each letter take turns. |
| Nyiakeng Puachue Hmong DryBrush | Regular, Italic | The same brush running dry, with bristle streaks. Best for large titles. |
| Nyiakeng Puachue Hmong Future | Regular, Italic | Geometric, with angled stroke ends. |
| Nyiakeng Puachue Hmong Pixel 8 | Regular | 8-bit game style. Sharpest at multiples of 12 px. |
| Nyiakeng Puachue Hmong Pixel 16 | Regular | 16-bit game style. Sharpest at multiples of 20 px. |

Every family covers all 71 characters of the Unicode block and the Google Fonts Latin Core set.

## Files

- `fonts/ttf` desktop, video and phone fonts
- `fonts/webfonts` WOFF2 files for websites
- `sources/ufo` editable UFO sources
- `sources/python` the letter drawings, as strokes, and the scripts that build the fonts

## Build

```
pip install -r requirements.txt
bash sources/build.sh
fontbakery check-googlefonts fonts/ttf/NyiakengPuachueHmongFuture-*.ttf
```

## How these were made

**AI tools were used.** The letter drawings, font files and checks in this repository were produced with Claude, an AI system by Anthropic. The project owner, a fluent reader of the script, chose and directed the styles, and reviewed and approved the letters.

The Hmong letter proportions in **Hand**, **Pen**, **Brush** and **DryBrush** were traced from [Noto Serif NP Hmong](https://github.com/notofonts/nyiakeng-puachue-hmong) (SIL Open Font License). **Future**, **Pixel 8** and **Pixel 16** were drawn new, with Noto used as a reference for how each letter is formed.

## License

SIL Open Font License 1.1, see [OFL.txt](OFL.txt). No Reserved Font Names.
