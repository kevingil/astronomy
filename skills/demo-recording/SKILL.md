---
name: demo-recording
description: Create or revise a short public astronomy video, GIF or 3D illustration from a reviewed finding. Use for storyboarding, instrument overlays, accessible measurement charts, camera motion and checking edits against an earlier cut.
---

# Record a finding for a general audience

Read the finding and its measurement table first. Use [finding-review](../finding-review/SKILL.md) for unresolved claims. Keep public media in `findings/<project>/video/` and `images/`, separate from SkyDex. Leave submissions and publication to the user unless explicitly requested.

## Plan the edit

1. Identify the full movie and any excerpts. Record their durations, the requested changes and the shots to preserve. For revisions, inspect the existing frames at the cuts. Reuse approved footage when possible.
2. Write the question a first-time viewer would ask. State what earlier records already showed, what was still ambiguous and what this analysis adds. Check images, individual detection tables, merged catalogs and published interpretations separately. A single merged entry can contain two previously cataloged peaks.
3. For a square social video, start with a two-second hold on the opening question, then zoom for about 3 seconds. Keep the question readable through the zoom. Adjust the hold separately from the zoom speed. Let the next heading take over as the camera settles.

## Tell one story that a viewer can check

Write a plain-language answer first. Then plan the shots around what changes the answer. Use the [SPT J0411 catalog comparison](../../findings/spt0411-pair/catalogs.md) as an example.

| What the viewer needs | What to show | Example wording |
| --- | --- | --- |
| A question they can see | A real image with the relevant catalog boundary | “One galaxy or two?” |
| Why the picture alone leaves doubt | The same field in a more revealing band | “Euclid recorded two spots in visible light. Both could be part of one galaxy.” |
| The observation that helps decide | Register the second instrument's measurement on the same image | “The Very Large Telescope traced glowing gas to the fainter spot.” |
| Concrete evidence | Attach each value to its signal while both spots are visible | “Gas near the faint spot · z ≈ 0.32046” and “Stars at the bright spot · z ≈ 0.4240” |
| Why it matters | Translate the numbers into one consequence. Carry the aligned image into the model | “If the gas belongs to the faint galaxy, the two could be about 1.2 billion light-years apart today.” |

Keep the main measurement in the video. Put the details needed to check it in the linked finding. For each factual shot, record the time, instrument and band, data release, position or scoped identifier, source file or table row, and measurement method. Link the calculation and state uncertainties, assumptions and what would settle an open question. Identify archival data reused in a new analysis. Only claim a first detection if the prior-work review supports it.

## Write for a phone screen

- Use one observation per shot. Lead with what the viewer can see or infer. Put numbers next to the feature they measure. Keep the image on screen when a short overlay can replace a separate chart. Skip general lessons and repeated summary slides when the next image shows the result.
- At 1080 × 1080, start with 60–64 px headlines and 32–35 px regular captions. Keep captions to one or two short lines. Leave space around the image, pointers and plot. Check at 360 px before increasing the type size.
- Name the telescope and instrument in plain language when the data source changes. Show the original image first, then fade in the registered overlay. Say what its color represents. Use color keys for measurements. For a 3D illustration, prefer natural stellar tones and label the sources directly. Avoid implying measured colors from a single band.
- For a catalog blend, compare real images in available bands at the same position and scale. Identify the band on screen. Check the intermediate zoom frames for early changes of band or a premature reveal. Describe what the catalog grouped without guessing what a researcher believed. Never blur a resolved image to manufacture a single detection.
- Label measurements by signal. For example, a gas redshift near a faint spot does not establish that spot's stellar redshift. Preserve the reported precision. Distinguish measured redshifts from estimated travel times. A difference in arrival or emission times alone is not a physical separation.
- For a possible alignment, match the first model frame to the observer’s view. When a close-up resolves a blend, pull back to a real band showing the combined glow, label the change of band and center the glow before dissolving to the aligned model. Hold the sightline through the transition. Move the camera around fixed 3D positions only after the alignment is clear. If the shapes are uncertain, use diffuse light and avoid distinctive spiral patterns. Use small background galaxies for parallax. Introduce the aligned view with a short caption such as “From here, they line up”. Let the camera move speak for itself. Leave space above the galaxies for a conditional conclusion in the final view. Mark the model as illustrative and show which features are hypothetical in the accompanying text. Avoid lensing arcs without evidence for lensing.

## Review and deliver

Review the story twice before export.

- **First-time viewer.** Play it muted at phone size. Read only the headlines, then watch the pictures. Can you explain why there was a question, what the second measurement changed and what remains possible? Remove any slide that only repeats the last one.
- **Astronomer.** Trace every number and outline to its source. Check that labels stay with the right object through each transition, that independent observations really use different data, and that the conclusion still holds at the stated confidence. If a result depends on an assignment, put the condition above the illustration where the result appears.

Use FFmpeg and FFprobe to check the encoded files. Inspect the opening, middle of each transition, settled measurements, first model frame and ending at phone size. Check for overlapping titles, truncated labels, markers over text, and sudden jumps. Compare approved sections using decoded frames when claiming an exact match.

The [SPT J0411 example](../../findings/spt0411-pair/) uses a two-second hold, a catalog zoom, a close-up, the MUSE gas overlay, the two redshifts and a return to the infrared glow before the aligned view. From the repo root, check the full cut, GIF and excerpt together with

```sh
project=findings/spt0411-pair
python skills/demo-recording/scripts/check.py "$project/video/horologium.mp4" \
  --gif "$project/images/horologium.gif" --ending "$project/video/line-of-sight.mp4" \
  --frames 0 2 3 4.4 5 7 13 21 25 29 31.5 32.3 33 34 35 36 41 49 --sheet /tmp/finding-review.png
```

Update the duration, credits and links in the finding. Preserve a short edit list with times, source files and model choices for later revisions. Deliver the full MP4 first and label any excerpt with its duration. Report the checks you actually ran.
