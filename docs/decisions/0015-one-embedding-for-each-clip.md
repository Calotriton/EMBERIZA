# 0015. One embedding for each clip, in a mode of its own
Status: Accepted
Date: 2026-12-23

## Context

The owner has folders of clips of 3, 5 or more seconds, cut out by BirdNET, by Perch or by hand. They want the embeddings and the map of those clips without any predictions, for example to compare the individuals of one species.

bacpipe cuts every recording into windows of the model's length and makes an embedding for each window. For clips this goes wrong in three ways:
- **A clip can get several points.** A clip of 5 s gives BirdNET+ V3.0 two windows, of 3 s and 2 s. A clip of 5.02 s, a length that MP3 files often have, gives Perch 2.0 two windows, and the second is almost all filling.
- **Nothing says what was done.** A clip of 3 s is repeated until it fills the 5 s of Perch 2.0, and only the settings file mentions it.
- **The classifier always runs**, unless it is switched off in the advanced settings.

## Options considered

Where to put it:
1. **Two ways to work, chosen at the top of step 1:** "Analyse recordings" and "Map my clips".
   - Gains: the first question of the form is what the user has. Everything after it can speak of clips.
2. **An option in the advanced settings.**
   - Loses: nobody finds it, and the page goes on speaking of windows.
3. **Guess it from the length of the files.**
   - Loses: a folder of short recordings would be taken for clips. The page suggests the other way instead, when all files last 15 s or less, or when a clip lasts more than a minute.

What to call it: "Short clips" was rejected because a clip can be long. "Identify clips" was rejected because nothing is identified.

A clip longer than the window:
1. **The average of its windows.** Each window counts by the seconds of the clip it holds.
   - Gains: the whole clip counts, and there is no jump between a clip of 5.0 s and one of 5.2 s.
   - Loses: the numbers are not bacpipe's, which has no such step.
2. **The first window only**, as bacpipe does with long annotations.
   - Loses: the rest of the sound.
3. **The whole clip through the network at once.**
   - Loses: BirdNET+ V3.0 accepts it, but its numbers would not be comparable with bacpipe's, and Perch 2.0 only takes 5 s.

Which model to use for which length: **the page says what each model does with the clips, and does not recommend one.** The rule "3 s clips for BirdNET+, 5 s clips for Perch" was tested on 167 songs of seven known birds of one species. A classifier on the embeddings learned from some days and had to name the bird on others. Perch 2.0 named 49 % of the songs correctly from clips of 3 s, which it fills up, and 36 % from clips of 5 s. BirdNET+ V3.0 named 24 % and 18 %. Chance is 14 %. The rule would have chosen the worse model.

## Decision

Option 1 in each case.

- **The rule** is in `app/py/emberiza/clips.py`. A clip shorter than the window is filled up as bacpipe fills a short last window. A clip of the window's length goes in as it is. A longer one gets the average. What is left over after the last whole window is left out when it is shorter than 0.1 s.
- **The windows are bacpipe's own.** bacpipe reads, resamples, cuts and fills. The average is taken between the network and bacpipe's saving.
- **No species are predicted.** The classifier and the benchmark do not run. Clustering and probing do. An annotation anywhere in a clip labels its point.
- **The user is told four times what was done:** on each model in step 2 before the run, above the map, next to the clip that was clicked, and on its spectrogram, where the filled part is hatched and the windows are set apart. When clips were made in different ways, the map can be coloured by "how it was embedded".
- **`clips.csv`**, next to the embeddings, keeps the length, the windows and the filling of every clip. It is also how saved results are known to be of clips.
- **The results of the two ways never mix.** Those of clips are called `<folder>_clips`. The engine stops when saved results of a name are of the other kind.
- **The map is first coloured by folder.** bacpipe gives clips without a date in their names the year 2000. The saved files keep those labels, because bacpipe's dashboard asks for them, and the page does not show them.

## Two bacpipe bugs found on the way

bacpipe's files stay unchanged. EMBERIZA mends both from outside, in `app/py/emberiza/runtime.py`, for the two ways of working. Both are worth a report to bacpipe.

**Labels could land on the wrong points.** bacpipe pairs labels with embeddings by position. It sorts the labels by the recording's name, as text, and the saved files as paths that end in the model's name. The two orders differ when one name begins like another. `song.wav` comes before `song_2.wav`, but `song_2_perch_v2.npy` comes before `song_perch_v2.npy`. The folder `bird` comes before `bird 2` as a path, and after it as text. Names like these are common among clips.

`sort_paths_as_names` makes both lists sort by the recording's name. Ordinary names keep bacpipe's order. Results saved before keep the old order until their map and evaluation are made again.

**bacpipe stopped at many of the names BirdNET gives to the clips it cuts**, or read a wrong date in them. It takes the date from the last digits of a name. In `0.811_1_A_20240601_193002_2361.0s_2364.0s.wav` those are the seconds where the clip starts and ends. Mostly they make no date, and then bacpipe stops, because it writes its date for such names in one format and reads it in another. When they do make one, it is false, such as the year 1930.

`read_dates_of_clips` takes the last 8 and 6 digits that stand together and make a date of the 20th or 21st century. bacpipe reads all other names as before. A name it stops at gets the date it gives to names without one.

Smaller faults of EMBERIZA were mended too:
- A window said "predictions: none above 0.5" when the classifier had not run.
- Predictions drew an empty chart, without a word, when no species passed the threshold.
- Predictions put recordings without a date in their names in the year 2000.
- When all annotations have the same main label, the scores of clustering and probing are 0 or 1 whatever the model. The page now says so.
- The time axis was wrong for annotated sounds shorter than a window ("Embed only annotated sounds").
- With a dot in the name of the folder, the results could not be heard after they were opened again.
- Opening saved results gave their name to the folder chosen in step 1, so the next run was saved under the wrong name.
- One model's map could stay under the name of the other, when the model was changed before the points had arrived.

## Evidence

- **The numbers are bacpipe's.** bacpipe 1.3.5 ran on the same 60 clips of 3 to 9 s. Every clip that a model fills up or takes as it is (35 with Perch 2.0, 30 with BirdNET+ V3.0) has bacpipe's embedding to the last bit. Every other clip has the weighted average of bacpipe's windows, within 0.00000003.
- **In the browser** the embeddings of these clips differ from those of the engine outside it by 0.00001 at most.
- **bacpipe opens the ZIP** downloaded from the page, with its default settings and `already_computed: True`, and builds its dashboard.
- **Labels:** with 13 names that begin alike, bacpipe puts 10 labels on the wrong points and EMBERIZA none.
- **Dates:** in the names of 1,126 clips that BirdNET and Perch had found in the owner's recordings, bacpipe stops at 579 and reads a wrong year in 54. EMBERIZA reads the date of the recording in all of them.
- **Whole recordings give the same results as before:** `tests/test_parity.py` on two sets of recordings, and `tests/tools/browser_e2e.py` on the page.
- **Tests:** `tests/test_clips.py` runs bacpipe's code with a network that can be checked by hand.

## Consequences

- **Easier:** a folder of clips gives a map with one point for each, and the page says how each point was made.
- **Different from bacpipe:** averages are EMBERIZA's own numbers. Clips that fit or are filled up have bacpipe's.
- **To open the results of clips in bacpipe**, the folder of the clips has to be called `<folder>_clips`.
- **Not promised:** that the map separates individuals. In the test above the k-means groups followed the recording (AMI 0.49) more than the bird (0.24). The Glossary says so.
- **Harder:** the page works out what will happen before the run, by the same rule as the engine. `tests/test_clips.py` checks that the two agree.
- **Reversal:** remove the choice in step 1. The engine does as before when `clips` is off.
