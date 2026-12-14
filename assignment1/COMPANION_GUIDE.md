# Companion guide: how the Action Recognition notebook works

Written for: someone who knows Python and basic machine learning, but has not worked on video or action recognition before.

This guide explains the ideas first, then walks through every function in [VA_EL_ActionRecognition.ipynb](VA_EL_ActionRecognition.ipynb) in the order the notebook runs them. Cell numbers are the notebook's 0-based indices (cell 0 is the title).

---

## 1. The problem in one paragraph

You have short video clips, and each clip shows one action (for example, a basketball game or a horse race). The goal is to predict the action for the whole clip. The assignment asks a specific question: **can the action be recognised from how a single frame looks (appearance), or does the model need to see how things move (motion)?**

To answer it, you build two systems that differ only in the features they extract from the video:

| System | What it looks at | Features per clip |
|---|---|---|
| **2D baseline** | 16 single frames, each judged on its own | 16 frame vectors, pooled into 1 vector |
| **3D model** | 3 short windows of 16 consecutive frames each | 3 window vectors, averaged into 1 vector |

Both feed the same simple classifier (logistic regression). If the 3D model does better, motion probably helps. The notebook then looks at which test clips changed their prediction.

---

## 2. Background concepts

### 2.1 Video as data
A video is a sequence of frames. Each frame is an image: height × width × 3 colour channels (here, 8-bit RGB values from 0 to 255). A 30-second clip at 30 frames per second has about 900 frames. Models cannot take all of them, so we **sample** a few frames.

### 2.2 Action recognition as classification
This is ordinary classification, with one twist: the input is a clip instead of an image. The output is one label per clip, for example `0 = HorseRace`, `1 = HorseRiding`.

### 2.3 Pretrained backbones and frozen features
A **backbone** is a neural network that turns an input into a vector of numbers (an *embedding* or *feature vector*). Here, the backbones are trained already by someone else:

* **ResNet-18 trained on ImageNet**: an image classifier trained on about 1.3 million still photos in 1000 categories. We use it on single frames. It knows about objects, scenes and people. It does not know about motion.
* **R3D-18 trained on Kinetics-400**: a video classifier trained on about 400 human-action categories from YouTube clips (for example, "playing basketball"). It takes a short stack of frames and learns motion patterns through 3D convolutions.

"Frozen" means we never update their weights. We run them forward only, and keep their outputs. Only the small logistic-regression head is trained. This is called **transfer learning with frozen features**.

"Classification layer removed" means we cut off each network's final layer (the layer that outputs the 1000 ImageNet or 400 Kinetics scores). What remains outputs a 512-number vector per input. That vector is the feature.

### 2.4 2D convolution vs 3D convolution
* A **2D convolution** slides a small filter over the height and width of one image. It sees edges, textures and shapes, but one frame at a time.
* A **3D convolution** slides a filter over height, width *and time*. Its filters can respond to a pattern that moves across consecutive frames, such as a ball bouncing or a horse's legs cycling. This is how the 3D model can see motion.

### 2.5 Pooling over time
The 2D model gives 16 vectors (one per frame) for one clip. The classifier needs one vector. **Pooling** combines them:
* **mean-pool**: average each of the 512 numbers over the 16 frames. It describes the typical appearance.
* **max-pool**: keep the largest value of each of the 512 numbers over the 16 frames. It keeps the strongest response anywhere in the clip, so a brief signal is not averaged away.

The 3D model pools differently. It already outputs one vector per window, so we only average the 3 windows.

### 2.6 L2 normalisation
Each feature vector is scaled so its length (Euclidean norm) is 1. This stops clips with stronger activations from dominating the classifier, and it makes the logistic-regression training more stable. A row of all zeros cannot be scaled, so it stays zero instead of becoming NaN.

### 2.7 Logistic regression and C
Logistic regression is a linear classifier with a probability output. Its key setting is `C`, the **inverse regularisation strength**:
* small `C` (for example 0.01): strong regularisation, simpler model, less overfitting;
* large `C` (for example 100): weak regularisation, the model fits the training data more closely.

We try several values and keep the one with the best **validation** accuracy.

### 2.8 Train, validation and test
* **Train**: used to fit the logistic regression.
* **Validation**: used only to pick `C` and the 2D pooling mode.
* **Test**: used once, at the very end, to report the result. If you tune on test, the score is no longer honest.

### 2.9 Source leakage
Clips cut from the same original video look very similar. If one clip is in train and another from the same video is in test, the score is inflated. The notebook avoids this by **splitting by source id**: every clip from one original video (or one UCF101 group) goes into the same split. A leakage check in the notebook asserts this.

### 2.10 Metrics
Using the confusion matrix `cm` (rows = true class, columns = predicted class):
* **Accuracy** = correct predictions / all predictions.
* **Precision** for a class = of the clips predicted as that class, how many were right.
* **Recall** for a class = of the clips truly in that class, how many were found.
* **F1** for a class = the harmonic mean of precision and recall.
* **Macro-F1** = the average F1 over classes, with every class weighted equally. It is more honest than accuracy when classes are unbalanced.

With about 40 test clips, one clip changes accuracy by 2.5 points. Small differences are noise.

---

## 3. Packages and tools

| Package | What it does here |
|---|---|
| `os`, `random`, `pathlib`, `re`, `shutil`, `subprocess`, `warnings` | Python standard library: environment variables, file paths, regular expressions for filenames, copying files, calling `curl` and extractors, silencing one warning |
| `numpy` | Arrays and maths: stacking features, row-wise norms, random numbers with a seed |
| `pandas` | Tables: the inventory of clips, `sources.csv`, printed result tables |
| `cv2` (OpenCV) | Reads video files frame by frame, converts colour (BGR to RGB), resizes and crops frames |
| `torch` (PyTorch) | Tensors (multi-dimensional arrays that can run on a GPU) and neural-network inference |
| `torch.nn` | Neural-network building blocks; used here for `nn.Identity` |
| `torchvision` | Pretrained `resnet18` and `r3d_18` models and their weights |
| `sklearn` (scikit-learn) | `LogisticRegression` (the head), `accuracy_score`, `f1_score`, `confusion_matrix` |
| `matplotlib` | Imported but not used for any plot yet |
| `curl`, `unar` / `7z` / `unrar` | Command-line tools for downloading and extracting the UCF101 archive |

---

## 4. The big picture

```
                   ┌────────────── Part A ──────────────┐
  DATA_ROOT ──────►│ load_dataset → split_by_source     │
  (clips +         │ sample_frames → preprocess_frames  │
   sources.csv)    └──────────────────┬─────────────────┘
                                      │ frames, tensors
                   ┌────────────── Part B ──────────────┐
                   │ 2D: extract_frame_features (16×512)│
                   │     → temporal_pool (mean | max)   │─┐
                   │ 3D: extract_clip_features (512)    │ │ l2_normalize
                   └────────────────────────────────────┘ │
                   ┌────────────── Part C ──────────────┐ ▼
                   │ fit_head (train, choose C on val)  │◄┘
                   │ evaluate_classifier, top_confusion,│
                   │ motion_gain                        │
                   └──────────────────┬─────────────────┘
                   ┌────────────── Part D ──────────────┐
                   │ run everything, print tables,      │
                   │ motion analysis on test            │
                   └────────────────────────────────────┘
```

The shape of the data at each stage, with the current settings (4 classes, about 50 clips each, N = number of clips):

| Stage | Shape | Meaning |
|---|---|---|
| `paths`, `labels`, `sources` | list of N | file path, class index (0 to 3), source id (string) per clip |
| `sample_frames` | (16, H, W, 3) uint8 | 16 RGB frames, original size |
| `preprocess_frames` | (16, 3, 224, 224) float | resized, cropped, normalised frames for ResNet |
| `extract_frame_features` | (16, 512) | one vector per frame |
| `F2` (stacked) | (N, 16, 512) | all clips, all frames |
| `X2["mean"]`, `X2["max"]` | (N, 512) | one vector per clip, L2-normalised |
| `X3` | (N, 512) | one vector per clip from 3D model, L2-normalised |

---

## 5. Walkthrough, section by section

### 5.1 Setup (cells 2 and 3)

**Cell 2** is a commented-out `pip install` line. Uncomment it on a fresh environment.

**Cell 3** imports the libraries and fixes the randomness:
* `random.seed`, `np.random.seed`, `torch.manual_seed` all use 42, so shuffles and model weights behave the same on every run.
* `DEVICE` is the GPU if one is available, otherwise the CPU. Everything runs on CPU if you have no GPU, just more slowly.
* The `warnings.filterwarnings` line hides one message: scikit-learn 1.10 says the `C` argument is being renamed. The assignment asks for `C`, so the code keeps using it.

### 5.2 Configuration (cell 5)

This cell defines every setting in one place:

| Name | Meaning |
|---|---|
| `UCF_URL`, `WORK`, `RAW_RAR`, `EXTRACT_DIR` | Where the UCF101 archive is downloaded and extracted |
| `UCF_NAME` | A regular expression that reads filenames such as `v_HorseRace_g01_c03.avi` into class, group and clip number |
| `DATA_ROOT` | Where the final clips and `sources.csv` live. Reads the environment variable `DATA_ROOT` if set, else `data/action_clips` |
| `CLASSES` | The 4 classes used now: `HorseRace`, `HorseRiding`, `CricketShot`, `CricketBowling` |
| `N_PER_CLASS`, `MIN_SEC`, `MAX_SEC` | 50 clips per class, each 3 to 30 seconds long |
| `SOURCE_NAME` | Maps a class to its benchmark name for the printed dataset table (see flags in section 6) |
| `N_VAL`, `N_TEST` | Target of about 10 validation and 10 test clips per class (filled by whole sources) |
| `IMNET_MEAN`, `IMNET_STD` | ImageNet normalisation constants (used by the 2D model) |
| `KIN_MEAN`, `KIN_STD` | Kinetics normalisation constants (used by the 3D model) |
| `VIDEO_EXTS` | File extensions accepted as videos |

A regular expression, briefly: `v_(?P<cls>[A-Za-z]+)_g(?P<grp>\d{2})_c(?P<clip>\d{2})\.avi$` means "starts with `v_`, then letters (the class), `_g`, two digits (the group), `_c`, two digits (the clip), `.avi`, at the end". The named groups let us pull out each part.

### 5.3 Data gathering (cells 8 to 12)

This part builds the dataset from the public UCF101 benchmark. It is not part of the assignment's functions, but the rest of the notebook depends on its output. The same steps are also in the separate `Explore_UCF101_data_gathering.ipynb`.

**Cell 8: download.** `curl` downloads the 6.9 GB archive into `WORK`. It resumes partial downloads (`-C -`) and retries after dropped connections. The cell checks the file size against `EXPECTED_BYTES` and raises an error if it's incomplete. Python's own `urllib` could not be used because it failed on the server's certificate. The trailing comments in the cell record an earlier run that needed six resumes.

**Cell 9: extract.** `find_extractor` checks which of `unar`, `7z` or `unrar` is installed. `extract_archive` runs that tool. The whole archive is extracted, though only four classes are used later. The count of `.avi` files is printed.

**Cell 10: inventory.**
* `duration_sec(path)` opens a video with OpenCV and computes `frame_count / fps`. It returns NaN if the file cannot be opened.
* `inventory(root, classes)` walks every `v_*.avi` file, keeps those whose class is in `CLASSES`, and builds a table: path, name, class, group, clip number, duration.
* The printed summary shows clips, groups and the duration range per class.

**Cell 11: select and copy.**
* `select_clips(df, n_per_class, seed, min_sec, max_sec)` keeps only clips with a duration in range. For each class it shuffles the list of groups with the seed, then takes clips one group at a time in a round-robin. This spreads the 50 clips across as many groups (source videos) as possible, instead of taking all 50 from one group.
* `write_data_root(sel, root)` copies each chosen clip into `root/<class>/` and writes `sources.csv` with two columns: `file` (for example `HorseRace/v_HorseRace_g01_c03.avi`) and `source` (for example `UCF101_HorseRace_g01`). The source id is the group, so every clip from one group is one source.

**Cell 12: summary.** Prints clips and source counts per class. It warns if a class has fewer than 5 source groups, because the source-disjoint split needs enough groups to fill the test and validation sets.

### 5.4 Part A: loading and preprocessing (cells 14, 16)

**Cell 14 defines four functions.**

**`load_dataset(root, classes)`**
1. Checks there are 2 to 5 classes.
2. Reads `sources.csv` into a dictionary: file → source id.
3. For each class (in the order given), lists the video files in that folder, sorted by name, so the order is always the same.
4. For each file, looks up its source id using the key `class/filename`, or just the filename if that key is missing. Raises an error if neither is found.
5. Returns three parallel lists: `paths`, `labels` (the class index, 0, 1, 2 or 3), and `sources`.

**`split_by_source(labels, sources, n_val, n_test, seed)`**
This function decides which clips go to train, validation and test. It works one class at a time:
1. Collects the unique source ids of that class and sorts them, so the starting order is fixed.
2. Shuffles them with `RandomState(seed)`. The same seed always gives the same shuffle.
3. Walks through the shuffled sources. While the test set has fewer than `n_test` clips, it sends the next whole source to test. Then it does the same for validation until `n_val` is reached. Every remaining source goes to train.
4. Because whole sources move together, no source can appear in two splits.
5. Returns three sorted arrays of row indices.

The result is "about" 30 / 10 / 10 per class rather than exactly that, because a source can contain several clips and a whole source moves at once.

**`sample_frames(path, num_frames=16, start=0.0, end=1.0)`**
Returns 16 RGB frames spread evenly across part of the video.
1. Opens the video and reads the total frame count.
2. Converts `start` and `end` (fractions, 0 to 1) into frame numbers `lo` and `hi`.
3. Uses `np.linspace` to pick 16 evenly spaced frame numbers between `lo` and `hi - 1`.
4. Reads the video from the beginning, frame by frame, and keeps only the frames whose numbers were chosen. It converts each kept frame from OpenCV's BGR order to RGB.
5. If the video ends early, it repeats the last frame it managed to decode, so the output always has 16 frames.
6. Returns a NumPy array of shape (16, H, W, 3).

Note for later: because OpenCV reads forward only, a window at 75% of the video decodes the first 75% of frames before it can keep anything. This is slow but correct.

**`preprocess_frames(frames, resize, crop, mean, std)`**
Turns the frame array into the tensor a network expects.
1. For each frame: scales it so the shorter side equals `resize` (keeping the aspect ratio), then takes a centre crop of `crop × crop`.
2. Stacks the frames and converts the values from 0 to 255 into 0 to 1.
3. Rearranges the axes from (T, H, W, 3) to (T, 3, H, W), which is the order PyTorch uses for images.
4. Subtracts the mean and divides by the standard deviation for each colour channel. This matches what the pretrained models saw during training.
5. Returns a float tensor of shape (T, 3, crop, crop).

The 2D model uses `resize=256, crop=224` with ImageNet statistics. The 3D model uses `resize=128, crop=112` with Kinetics statistics. These sizes come from the assignment.

**Cell 16 (first run of the split)** calls `load_dataset` and `split_by_source` and checks that no source appears in two splits. Cell 22 repeats the same steps. The repeat is harmless, and cell 22 is the one whose outputs matter.

### 5.5 Part B: features (cells 18 and the feature cell in 22)

**Cell 18 loads the two backbones.**
* `resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` downloads the ImageNet weights the first time. Then `MODEL_2D.fc = nn.Identity()` replaces the final 1000-way classifier with a pass-through. The model now outputs the 512-number vector before that layer.
* `r3d_18(weights=R3D_18_Weights.KINETICS400_V1)` does the same for the 3D model. It is imported from `torchvision.models.video`, not `torchvision.models`.
* `.eval()` switches off training-only behaviour (for example dropout and batch-norm updates).
* The loop at the end sets `requires_grad_(False)` on every weight, so PyTorch does not track gradients. The models are frozen.

**`extract_frame_features(path, num_frames=16)`**
1. Samples 16 frames from the whole video.
2. Preprocesses them with the 2D settings: shape (16, 3, 224, 224).
3. Runs the 2D model under `torch.no_grad()`, which means no gradient tracking and less memory.
4. Returns a NumPy array of shape (16, 512): one feature vector per frame.

**`temporal_pool(F, mode)`**
1. Takes the (16, 512) array.
2. `mode="mean"` returns the average over the 16 rows. `mode="max"` returns the maximum over the rows. Both give a vector of length 512.
3. Any other mode raises `ValueError`, so a typo fails loudly.

**`extract_clip_features(path, num_clips=3, num_frames=16, span=0.25)`**
The 3D model needs a short block of consecutive frames, so this function takes three windows:
1. For window `i`, the centre is at `(i + 0.5) / 3`. For the three windows that is 1/6, 1/2 and 5/6 of the way through the video.
2. Each window is `span = 0.25` of the video wide, centred on that point. `max(0, …)` and `min(1, …)` keep it inside the video. Window 1 covers about 4% to 29%, window 2 about 37% to 62%, window 3 about 71% to 96%.
3. For each window, it samples 16 frames, preprocesses them with the 3D settings (112 × 112), and rearranges to (3, 16, 112, 112), which is (channels, time, height, width).
4. Stacks the three windows into a batch of shape (3, 3, 16, 112, 112). The 3D model expects (batch, channels, time, height, width).
5. Runs the model and gets (3, 512). Averages over the three windows to get one vector of length 512.

**`l2_normalize(X)`**
1. Computes the length of each row.
2. Replaces any length of 0 with 1, so zero rows are divided by 1 and stay zero.
3. Divides each row by its length. Each output row has length 1.

**Feature cell (cell 22, section 2).** This is where everything runs:
* `F2` extracts the 2D features for every clip, stacked into (N, 16, 512).
* `X2` pools `F2` in both modes, then L2-normalises. It is a dictionary with keys `"mean"` and `"max"`.
* `X3` extracts the 3D feature for every clip and L2-normalises it.
* `FEATURES` gives the three feature sets names, for the tables.

Features are computed once and kept in memory. Every later step reuses them, so the backbone never runs twice on the same clip.

### 5.6 Part C: classifier and metrics (cell 20)

**`fit_head(X_tr, y_tr, X_va, y_va, Cs, seed)`**
1. Sorts the candidate `C` values from smallest to largest.
2. For each `C`, fits a `LogisticRegression` on the training features and labels.
3. Measures its accuracy on the validation features.
4. Keeps the model with the highest validation accuracy. Because the values are visited in ascending order and only a strictly higher accuracy replaces the best, a tie keeps the smaller `C`.
5. Returns the best model and its `C`.

It uses validation data only. Test data is never seen here.

**`evaluate_classifier(y_true, y_pred, n_classes)`**
Returns a dictionary with three entries:
* `accuracy`: fraction correct.
* `macro_f1`: F1 averaged over classes, with `labels=` set so a class with no predictions still counts (as zero) instead of being skipped.
* `confusion`: an n × n matrix, rows = true class, columns = predicted class.

**`top_confusion(cm)`**
Copies the confusion matrix, sets the diagonal (correct answers) to zero, and finds the largest remaining entry. It returns `(true class, predicted class, count)`. If every clip is correct, the count is 0.

**`motion_gain(y_true, pred_2d, pred_3d)`**
Compares two prediction arrays against the truth:
* `gained`: the indices where the 3D model is right and the 2D model is wrong. These are clips that motion fixed.
* `lost`: the indices where the 2D model is right and the 3D model is wrong. These are clips that motion broke.

The indices refer to positions in the test set, so the notebook can look up file names.

### 5.7 Part D: running the experiment (cells 22 to 24)

**Cell 22: run everything.**
1. Loads the data and split (same as cell 16) and checks for leakage.
2. Extracts the features (section 5.5).
3. Loops over the three feature sets:
   * `fit_head` on the training features, choosing `C` on validation;
   * predicts on validation and on test, and calls `evaluate_classifier` for each.
   The test results are computed here but are not used to choose anything. The choice of `C` was already made on validation.

**Cell 23: printed tables.**
* **Dataset table:** for each class, its source name and the number of clips in train, validation and test. Counts come from the boolean masks `m[tr_idx]` and so on.
* **Results table:** one row per feature set, showing the chosen `C`, validation accuracy, test accuracy as a fraction and as a count (for example "34 of 40"), and test macro-F1.

**Cell 24: motion analysis.**
1. Picks the better 2D pooling mode by **validation** accuracy. Ties go to mean. Test is not used for this choice.
2. Gets the test predictions from that 2D head and from the 3D head.
3. Prints the 3D confusion matrix on test, with class names as labels.
4. Calls `top_confusion` to name the most common mistake.
5. Calls `motion_gain` and prints the number of gained and lost clips, with up to three file names from each list.

---

## 6. Flags found while reading the current notebook

These are not errors that stop the code from running. They could make the printed output or the report wrong, so check them before submitting.

1. **Class names and source names do not match.** `CLASSES` is now `HorseRace, HorseRiding, CricketShot, CricketBowling`, but `SOURCE_NAME` still maps `run` and `walk` to HMDB51. Cell 23 will therefore print `own` as the source for all four classes. Change `SOURCE_NAME` to `{"HorseRace": "UCF101", ...}` for each class, or to `"UCF101"` for all of them. The markdown in cell 0 also still describes `run` and `walk` from HMDB51, and its licence text needs to match the classes you use.
2. **The test set is about 40 clips, not 20.** With 4 classes, one clip moves accuracy by 2.5 points, not 5. The notes in cell 25 and cell 0 should say so.
3. **Four classes change the contrast-pair requirement.** The assignment requires at least one pair of contrasting classes (scene/event, tempo or similar sport). Check that your chosen pair fits one of these, and say which pair it is in the report.
4. **Cell 15 is a stray line** containing only `DATA_ROOT`. It prints nothing useful and can be deleted.
5. **The split counts may not be exactly 30 / 10 / 10.** With UCF101, each source group holds several clips, so a class's test and validation sets may contain 10 to 14 clips. The printed dataset table shows the real counts. This is expected, not a bug.
6. **`sample_frames` leaves an unused variable** (`last_kept`). It has no effect.
7. **Downloads depend on the network.** The first run of cell 18 downloads the model weights from PyTorch's servers. The first run of cell 8 downloads 6.9 GB. Both need internet access.

---

## 7. How to run it, in order

1. Run cell 3 (setup). Check it prints the device.
2. Run cells 5 to 12 once to build the dataset. Skip them if `DATA_ROOT` already contains `sources.csv` and the clips.
3. Run cells 14 to 18 to define the functions and load the backbones.
4. Run cell 20 to define the classifier and metric functions.
5. Run cells 22 to 24 for the experiment and the printed output.
6. Use **Restart & Run All** before you submit, so every cell runs in order from a clean state.

Expect the feature extraction in cell 22 to take the longest. On CPU it can take a long time for 200 clips, so a GPU helps but is not required.
