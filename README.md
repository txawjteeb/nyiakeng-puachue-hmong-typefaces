# Nyiakeng Puachue Hmong typefaces

Twenty-two font families for the Nyiakeng Puachue Hmong script (U+1E100 to U+1E14F) with matching English and European letters, for video, print, web and phones.

![All families](documentation/all-families.png)

| Family | Styles | Look |
| --- | --- | --- |
| Nyiakeng Puachue Hmong Hand | Regular, Bold | Rounded handwriting that leans right. Three versions of each letter take turns. |
| Nyiakeng Puachue Hmong Pen | Regular | Quick ballpoint writing. Five versions of each letter take turns. |
| Nyiakeng Puachue Hmong Brush | Regular, Italic | Paintbrush calligraphy in smooth ink. Italic has the stronger tilt. Three versions of each letter take turns. |
| Nyiakeng Puachue Hmong DryBrush | Regular, Italic | The same brush running dry, with bristle streaks. Best for large titles. |
| Nyiakeng Puachue Hmong Future | Regular, Italic | Geometric, with angled stroke ends. |
| Nyiakeng Puachue Hmong Pixel 8 | Regular | 8-bit game style. Sharpest at multiples of 12 px. |
| Nyiakeng Puachue Hmong Pixel 16 | Regular | 16-bit game style. Sharpest at multiples of 20 px. |
| Nyiakeng Puachue Hmong Sans | Regular | Plain and even, for subtitles, phones and apps. |
| Nyiakeng Puachue Hmong Rounded | Regular | Soft and friendly, for children's material and signs. |
| Nyiakeng Puachue Hmong Book | Regular | Thick and thin strokes with small serifs, for long printed text. |
| Nyiakeng Puachue Hmong Block | Regular | Extra heavy and square, for thumbnails and posters. |
| Nyiakeng Puachue Hmong Narrow | Regular | Tall and slim, to fit long titles. |
| Nyiakeng Puachue Hmong Outline | Regular | Hollow letters. |
| Nyiakeng Puachue Hmong Shadow | Regular | Square raised letters with a drop shadow. |
| Nyiakeng Puachue Hmong Neon | Regular | Thin tubes with rounded ends and small gaps, like neon signs. |
| Nyiakeng Puachue Hmong Stitch | Regular | Cross-stitch, inspired by paj ntaub (Hmong flower cloth). |
| Nyiakeng Puachue Hmong Chalk | Regular | Dusty strokes. Three versions of each letter take turns. |
| Nyiakeng Puachue Hmong Crayon | Regular | Waxy strokes, nearly straight. Three versions of each letter take turns. |
| Nyiakeng Puachue Hmong Wobble | Regular | Crayon strokes, with every other letter leaning the other way. |
| Nyiakeng Puachue Hmong Marker | Regular | A fat marker, like a handmade sign. Three versions of each letter take turns. |
| Nyiakeng Puachue Hmong Carved | Regular | Flared, chiseled ends, for titles and certificates. |
| Nyiakeng Puachue Hmong Tracing | Regular | Dotted letters for writing practice, with a start dot and an arrow on each stroke. |

Two extra fonts add a second color. Put **Outline Fill** behind Outline, or **Shadow Fill** on top of Shadow, with the same text at the same size and place.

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

**Future**, **Pixel 8**, **Pixel 16**, **Block**, **Narrow**, **Shadow** and **Stitch** were drawn new, with Noto used as a reference for how each letter is formed. The Hmong letter proportions in the other families were traced from [Noto Serif NP Hmong](https://github.com/notofonts/nyiakeng-puachue-hmong) (SIL Open Font License).

## License

SIL Open Font License 1.1, see [OFL.txt](OFL.txt). No Reserved Font Names.
