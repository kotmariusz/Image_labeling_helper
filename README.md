# ROI Labeler

Box the object in each image (or mark it Background), let the app propose classes,
fix them by hand, check the warnings, and export a dataset for training.

## Install (once)

Install into the **same Python that Spyder uses**. The easiest way: type these lines in
Spyder's **IPython console** (bottom right), one at a time, then restart the kernel
(*Consoles > Restart kernel*):

```
%pip install numpy pillow scikit-learn
%pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

* `%pip` (with the percent sign) installs into Spyder's own Python. A plain `pip` in another
  terminal may install into a different Python, and then the app does not see the packages.
* PyQt5 already comes with Spyder.
* torch is the CPU build (about 200 MB download): no GPU needed.
* Without scikit-learn and torch the app still runs, with simpler built-in methods; it tells you at
  startup what is missing and the exact command (also copied into the Log tab).
* Optional, for a nicer Map tab: `%pip install umap-learn`.
* The first Analyze with torch downloads the DINOv2 model (~90 MB, needs internet once).

## Run from Spyder 5.5.5

1. Open `run_labeler.py` in Spyder.
2. Recommended: *Run > Configuration per file > Execute in an external system terminal*, then F5.
   (Running in the IPython console also works if *Preferences > IPython console > Graphics > Backend* is Qt5 or Automatic.)
3. Pick the image folder, then an output folder (best outside the image folder). Reopening the same output folder resumes your work.
   To skip the dialogs, set `IMAGE_FOLDER` and `OUTPUT_FOLDER` at the top of `run_labeler.py`.

## Getting proposed classes

The app looks at every sample (your box, or the whole image), turns it into a "fingerprint" with a
pretrained vision model, and groups images whose fingerprints are similar. Each group becomes a
proposed class (`class_01`, `class_02`, ...). You then look at each group in the Classes tab, rename
the ones that make sense, merge groups that are really the same thing, split mixed ones, and move
single images. Background is never mixed into the proposed classes.

Fastest start for images that are already cropped tiles: click **All unlabeled = whole image**,
then **Analyze now**. If the object of interest is small inside the tile, drawing boxes around it
gives much better groups, because then the background of the tile does not dominate the fingerprint.

## Workflow

| Tab | What you do |
| --- | --- |
| 1 Annotate | Drag a box around the object, **Enter** to accept. **W** = whole image is the object (already cropped). **B** = Background (nothing of interest). **S** skip, **X** exclude, **Del** clear box, arrows to navigate, **Ctrl+Z** undo. Typing a class name is optional. Everything autosaves. |
| 2 Classes | After *Analyze now* (or automatically every 100 new labels): proposed classes, a k / method switch with silhouette hints, *Apply proposed classes*, rename, merge, split, move images (select thumbnails, right-click). Background is protected. |
| 3 Map | Every sample as a dot; close dots look alike. Double-click to open one. |
| 4 Warnings | Overrepresented / small classes, one look dominating a class, classes that look alike, sub-groups, outliers, possibly mislabeled samples, Background hard negatives, near-duplicates, odd boxes. Dismiss or fix. |

## Low-confidence class

When proposing classes, images that sit far from every group, or right between two groups, go into
a class called `low_confidence` (Classes tab: on/off, strictness, and "between two groups").
Look at them: move them to the right class, exclude them, or untick `low_confidence` in the
Export window so they stay out of training.

## Map

Hover a dot to see the image, its class and (if any) why it is low confidence. Double-click opens it.

## Export dataset…

Opens one window with every option (saved with the project):

* **Images:** whole images (default, what the model trains on), box crops, or both; folder layout
  `train/val/test > class`, one folder per class, or **all images in one folder**; file name
  **prefix and suffix** (may contain `{class}`, `{split}`, `{n}`); optional resize; whole images are
  copied unchanged when not resized.
* **Classes and split:** train/val/test ratios (or no split), and which classes to export.
* **Label files:** `labels.csv`, `classes.txt`, `report.html`, a **JSON file** where you tick the
  fields, rename the keys and choose the structure (list, by file, file to class, with class list,
  or JSON Lines) with a live preview, and **Google Vertex AI** import files (`vertex_import.csv`,
  `vertex_import.jsonl`) using the Cloud Storage folder you will upload the export folder to.

Label files are written inside the export folder, so you can upload that folder as is.
Near-duplicates always stay in the same split part, so test scores aren't inflated.
Your source images are never changed or moved.

Other settings (toolbar *Settings…*): auto-analyze interval, feature model, crop margin, near-duplicate threshold.

## Output folder

| File | Contents |
| --- | --- |
| `project.json` | All your work (autosaved). |
| `dataset/` | Exported images and label files (layout chosen in the Export window). |
| `report.html` | Class counts, split, map and warnings with thumbnails. |
| `cache/` | Cached features (safe to delete). |
