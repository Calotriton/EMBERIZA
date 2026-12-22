# 0014. A page built from pixels, with most of the room for the map
Status: Accepted
Date: 2026-12-22

## Context

The owner likes the look of the page (ADR 0005, 0007 and 0008) and asked for a better version of it, not another one. Every view was looked at in both themes with real results: 30 recordings, two models and four columns of annotations. This is what stood in the way:

- **The map was small.** In a window of 1440 × 900 it had 375 × 548 px. The form, six tiles and a legend inside the plot took the rest. On a phone the results were 614 px wide on a screen of 390, and the map started 1,584 px down.
- **The chart colours were hard to tell apart.** For a red-green blind reader the closest pair of the first eight differed by 1.3, where 8 is the target. None of the eight reached a contrast of 3 on white.
- **Colours were given in alphabetical order.** Two common species could share a colour while a species with one window got a clear one. With more than 55 labels, names went on a circular colour scale that starts and ends in the same white.
- **The scores of the models were inside sentences**, so they could not be compared at a glance.
- **Points inside a drawn selection could not be clicked.** The shape caught the mouse.

## Options considered

For the look:
1. **Take the logo as the rule.** Square marks, corners cut by one step, lines of one pixel, a pixel name and pixel marks on the buttons.
2. **A softer look** with shadows and round corners.
   - Loses: what makes the page recognisable.

For the room:
1. **The form folds away when results open.** A button above the results brings it back.
2. **A narrower form that always stays.**
   - Loses: the form is not needed while reading a map, and a narrow one is harder to fill in.

For the colours of labels:
1. **By the number of windows.** The most common names get the eight plain squares. Names past the limit share one entry.
2. **By the alphabet, as before.**
   - Loses: see above.

For the chart colours:
1. **Search by script for eight colours in which every pair differs enough,** starting from the ember and the cyan of the page, with a set for each theme.
2. **A ready-made palette.**
   - Loses: the colours of the page. Six were measured (Okabe-Ito, Tableau 10, ColorBrewer Dark2 and Set2, D3 and Plotly). None keeps every pair apart and reaches a contrast of 3 on both backgrounds.

## Decision

Option 1 in each case.

- **Room.** The form folds away when results open. The facts of the run are one line next to the tabs. The legend is a column beside the map, and on a narrow screen a strip above it. The map fills what the window has left, unless "Height of the map" is changed.
- **Legend.** Its entries are buttons that pick labels out. Names stand with the most windows first. Numbers, dates, files and codes keep their own order. The windows without a label close the list and stay in sight.
- **Marks.** Eight colours, then the same eight with the next shape. A label keeps its mark in both models, in Compare models, and with "Only annotated" on or off.
- **More labels than `max_nr_categories`.** Hours, dates and files still go on bacpipe's colour scale. Of names, the most common keep their marks and the others are one entry.
- **Charts.** One colour for each model everywhere, one hue from few to many, the number on each cell or bar, and the main scores of the models in one table.
- **Selection.** A thin line that lets the mouse through. What can be done with the selected windows stands over the chosen window.
- **Start and run pictures.** The start page shows a spectrogram in pixels cut into windows, and each window becomes a point of the map. The run picture shows the same with the stages of the run.
- **Messages** stand over the results and not over the whole page, and can be closed. Stopping a run is told as news, not as an error.

Three faults were found on the way and mended:
- After reopening saved results, choosing the recordings again did nothing.
- With the results of one folder open and another folder chosen, Files, Download and Delete worked on the other folder.
- A selection stayed when the model was changed, so saving it would have written windows of the other model.

## Evidence

- **Size of the map:** 800 × 696 px in a window of 1440 × 900, and 1194 × 876 in one of 1920 × 1080. On the phone the page is 390 px wide on every tab, and the map starts at 441 px.
- **Changes of size:** in 60 cases (narrower, wider, with the form opened and with the tab hidden meanwhile) every plot filled its box again and the page never scrolled sideways.
- **Colours:** `tests/test_colours.py` reads the tokens of both themes. All text has a contrast of 4.5 or more, and all marks 3 or more. Every pair of the eight chart colours differs by 15 or more for most readers, and by 8 or more for red-green blind readers (OKLab distance times 100). The test fails with the old chart colours.
- **Marks:** in the test results, no label changed its mark between the two models or with the filter, and no two labels in Compare models shared one, with 71 labels.
- **In the browser:** Edge, driven with Playwright. A run, stopping it and carrying on, maps in two and three dimensions, results with one model, the selection, the saved picture, reopening, starting anew and deleting, in both themes and at four window sizes. `tests/tools/browser_e2e.py` gives the same agreement with bacpipe as before. Nothing in the analysis was changed.

## Consequences

- **Easier:** the map is read at a glance, and the common species are told apart without the legend.
- **Harder:** a new chart colour has to pass `tests/test_colours.py`. A new button mark is drawn in `tools/make_logo.py`.
- **Different from bacpipe's dashboard:** names past the limit are one entry instead of a colour scale.
- **User guide:** its pictures and text were changed with the page, and it has a part on Compare models.
- **Reversal:** the colours are tokens. The order of the marks is one function (`markOrder` in `app/app.js`), and the folding is another (`foldForm`).
