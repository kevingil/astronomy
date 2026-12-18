---
name: demo-recording
description: Create or revise a short public astronomy video, GIF or 3D illustration from a reviewed finding. Use for storyboarding, instrument overlays, accessible measurement charts, camera motion and checking edits against an earlier cut.
---

# Record a finding for a general audience

Read the finding and its measurement table first. Use [finding-review](../finding-review/SKILL.md) for unresolved claims. Keep public media in `findings/<project>/video/` and `images/`, separate from SkyDex. Leave submissions and publication to the user unless explicitly requested.

## Plan the edit

1. Identify the full movie and any excerpts. Record their durations, the requested changes and the shots to preserve. For revisions, inspect the existing frames at the cuts. Reuse approved footage when possible.
2. Write the question a first-time viewer would ask. Sketch the sequence from the initial impression through the new observation and measurement to the proposed explanation. Read only the headlines. They should tell that story.
3. For a square social video, start with a two-second hold on the opening question, then zoom for about 3 seconds. Keep the question readable through the zoom. Adjust the hold separately from the zoom speed. Let the next heading take over as the camera settles.

## Write for a phone screen

- Use one observation per shot. Lead with what the viewer can see or infer. Put numbers next to the feature they measure. Keep the image on screen when a short overlay can replace a separate chart. Skip general lessons and repeated summary slides when the next image shows the result.
- At 1080 × 1080, start with 60–64 px headlines and 32–35 px regular captions. Keep captions to one or two short lines. Leave space around the image, pointers and plot. Check at 360 px before increasing the type size.
- Name the telescope and instrument in plain language when the data source changes. Show the original image first, then fade in the registered overlay. Say what its color represents. Use color keys for measurements. For a 3D illustration, prefer natural stellar tones and label the sources directly. Avoid implying measured colors from a single band.
- For a catalog blend, compare real images in available bands at the same position and scale. Identify the band on screen. Check the intermediate zoom frames for early changes of band or a premature reveal. Describe what the catalog grouped without guessing what a researcher believed. Never blur a resolved image to manufacture a single detection.
- Label measurements by signal. For example, a gas redshift near a faint spot does not establish that spot's stellar redshift. Preserve the reported precision. Distinguish measured redshifts from estimated travel times. A difference in arrival or emission times alone is not a physical separation.
- For a possible alignment, start the model at the measured positions, then turn the camera into the aligned view. Move the camera around fixed 3D positions. Use small background galaxies for parallax. Introduce the aligned view with a short caption such as “From here, they line up”. Let the camera move speak for itself. Leave space above the galaxies for a conditional conclusion in the final view. Mark the model as illustrative and show which features are hypothetical in the accompanying text. Avoid lensing arcs without evidence for lensing.

## Review and deliver

Use FFmpeg and FFprobe to check the encoded files. Inspect the opening, middle of each transition, settled measurements, first model frame and ending at phone size. Check for overlapping titles, truncated labels, markers over text, and sudden jumps. Compare approved sections using decoded frames when claiming an exact match.

The [SPT J0411 example](../../findings/spt0411-pair/) uses a two-second hold, a catalog zoom, a close-up, the MUSE gas overlay, the two redshifts and a direct transition to the aligned view. From the repo root, check the full cut, GIF and excerpt together with

```sh
project=findings/spt0411-pair
python skills/demo-recording/scripts/check.py "$project/video/horologium.mp4" \
  --gif "$project/images/horologium.gif" --ending "$project/video/line-of-sight.mp4" \
  --frames 0 2 3 4.4 5 7 13 21 25 29 32 34 36 41 49 --sheet /tmp/finding-review.png
```

Update the duration, credits and links in the finding. Preserve a short edit list with times, source files and model choices for later revisions. Deliver the full MP4 first and label any excerpt with its duration. Report the checks you actually ran.
