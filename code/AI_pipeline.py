#load needed packages

from pathlib import Path




##########################
############# STEP 0
##########################

# file that has image names + tags
image_file = "/home/aimee/Documents/AIErrorOccupancy_workshop/data/ai_pipelineImages.csv"
# directory where images are saved
img_path = "/home/aimee/ownCloud/AIErrorOccupancy_workshop/Images"
# directory to save outputs
results_dir = "/home/aimee/ownCloud/AIErrorOccupancy_workshop/Step2_output"


## load data 
images = pd.read_csv(image_file, sep=",")

##########################
############# STEP 1
##########################

###1. 

from megadetector.detection.run_detector_batch import (
    load_and_run_detector_batch,
    write_results_to_file,
)

## get image paths
filenames = img_path + "/" + images["image"].values

results = load_and_run_detector_batch( "MDV5A", filenames)  #Best for laptops/edge: MDV6-yolov10-c (2.3M params, runs on CPU)


############ fix if you want to run it with multiple cpu - doesnt run faster

# import multiprocessing as mp
# mp.set_start_method("spawn", force=True)

# results = load_and_run_detector_batch(
#     "MDV5A",
#     filenames,
#     n_cores=2
# )


#save output to file

outputName = f"{results_dir}/MDClassification.json"
write_results_to_file(
    results, outputName, relative_path_base=img_path, detector_file="MDV5A"
)
print("output saved to", outputName)

### 2. 
# create a dataframe with the results and the image names


md_results = pd.DataFrame([
    {
        "imageName": r["file"],
        "max_confidence": r["max_detection_conf"],
        "category": r["detections"][-1]["category"] if r["detections"] else None
    }
    for r in results
])

#match the MD results with the original images



from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
#make Ground truth column for has_animal (1) or not (0)
images["has_animal"] = (images["tag"] != "vegetation").astype(int)



### 
thresholds = [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9, 0.95, 0.99]
metrics = []

for t in thresholds:
    ## filer if the images depicts an animkal or not based on the threshold
    has_animal = (md_results["max_confidence"] > t).astype(int)
    ## calculate accuracy, precision, recall, and F1 score
    metrics.append({
        "threshold": t,
        "accuracy": accuracy_score(images["has_animal"], has_animal),
        "precision": precision_score(images["has_animal"], has_animal, zero_division=0),
        "recall": recall_score(images["has_animal"], has_animal, zero_division=0),
        "f1": f1_score(images["has_animal"], has_animal, zero_division=0)
    })
    #print(has_animal)

metrics_df = pd.DataFrame(metrics)

# Plot

import matplotlib.pyplot as plt


plt.figure(figsize=(9, 5))

for metric in ["accuracy", "precision", "recall", "f1"]:
    plt.plot(metrics_df["threshold"], metrics_df[metric], marker="o", label=metric.capitalize())

plt.xlabel("MD confidence threshold")
plt.ylabel("Metric value")
plt.xlim(0, 1)
plt.ylim(0, 1.1)
plt.xticks([i / 10 for i in range(11)])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(results_dir + "/md_threshold_metrics.png", dpi=300, bbox_inches="tight")
plt.close()

###per species

metrics = []

for species in images["tag"].unique():
    species_idx = images["tag"] == species
    y_true = images.loc[species_idx, "has_animal"]
    y_conf = md_results.loc[species_idx, "max_confidence"]
    for t in thresholds:
        has_animal = (y_conf > t).astype(int)
        metrics.append({
            "species": species,
            "threshold": t,
            "accuracy": accuracy_score(y_true, has_animal),
            "precision": precision_score(y_true, has_animal, zero_division=0),
            "recall": recall_score(y_true, has_animal, zero_division=0),
            "f1": f1_score(y_true, has_animal, zero_division=0)
        })

metrics_df = pd.DataFrame(metrics)

import random
import matplotlib.pyplot as plt

speciesList = metrics_df["species"].unique()

markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]
colors = plt.cm.tab20.colors

random.seed(42)

speciesStyles = {
    species: {
        "color": random.choice(colors),
        "marker": random.choice(markers)
    }
    for species in speciesList
}

for metric in ["accuracy", "precision", "recall", "f1"]:
    plt.figure(figsize=(13, 8))
    for species in speciesList:
        speciesData = metrics_df[metrics_df["species"] == species]
        style = speciesStyles[species]
        plt.plot(
            speciesData["threshold"],
            speciesData[metric],
            color=style["color"],
            marker=style["marker"],
            markersize=6,
            linewidth=1.5,
            label=species
        )
    plt.xlabel("MD confidence threshold")
    plt.ylabel(metric.capitalize())
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xticks(thresholds)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        results_dir + f"/md_threshold_{metric}_species.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

###

from megadetector.visualization.visualization_utils import draw_bounding_boxes_on_file

import random
import os
random_results = random.sample(results, 30)

crops_dir = results_dir + "/md_visual"
os.makedirs(crops_dir, exist_ok=True)

for result in random_results:
    imageName = result["file"]
    imageBase = os.path.basename(imageName).removesuffix(".JPG")
    outName = crops_dir + "/" + imageBase + "_mdBoxDrawn.JPG"
    detections = result["detections"]
    draw_bounding_boxes_on_file(imageName, outName, detections)


##########################
############# STEP 2
##########################

import os
import pandas as pd
from PIL import Image


def make_square_bbox(x, y, w, h, img_w, img_h):
    """
    Convert bbox to a square bbox and keep it inside image bounds.
    Returns pixel coordinates: left, top, right, bottom
    """
    # convert to pixels
    x = x * img_w
    y = y * img_h
    w = w * img_w
    h = h * img_h
    # bbox center
    cx = x + w / 2
    cy = y + h / 2
    # square size
    side = max(w, h)
    left = cx - side / 2
    right = cx + side / 2
    top = cy - side / 2
    bottom = cy + side / 2
    # move box back into image if necessary
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > img_w:
        left -= (right - img_w)
        right = img_w
    if bottom > img_h:
        top -= (bottom - img_h)
        bottom = img_h
    left = max(0, left)
    top = max(0, top)
    return (
        int(round(left)),
        int(round(top)),
        int(round(right)),
        int(round(bottom))
    )


def create_crops(
        results,
        image_df,
        image_folder,
        output_folder,
        threshold=0.5):
    os.makedirs(output_folder, exist_ok=True)
    # lookup table for metadata
    meta_lookup = image_df.set_index("image")
    crop_rows = []
    for result in results:
        filename = os.path.basename(result["file"])
        detections = [
            d for d in result.get("detections", [])
            if d["conf"] >= threshold
        ]
        if len(detections) == 0:
            continue
        image_path = result["file"]
        img = Image.open(image_path)
        img_w, img_h = img.size
        for crop_number, det in enumerate(detections, start=1):
            x, y, w, h = det["bbox"]
            crop_box = make_square_bbox(
                x, y, w, h,
                img_w,
                img_h
            )
            crop = img.crop(crop_box)
            root, ext = os.path.splitext(filename)
            crop_filename = (
                f"{root}_crop{crop_number}{ext}"
            )
            crop_path = os.path.join(
                output_folder,
                crop_filename
            )
            crop.save(crop_path)
            row = {
                "crop_image": crop_filename,
                "original_image": filename,
                "crop_number": crop_number,
                "category": det["category"],
                "confidence": det["conf"]
            }
            if filename in meta_lookup.index:
                meta = meta_lookup.loc[filename]
                for col in meta.index:
                    row[col] = meta[col]
            crop_rows.append(row)
    crop_df = pd.DataFrame(crop_rows)
    return crop_df


crop_folder = os.path.join(results_dir, "crops")
os.makedirs(crop_folder, exist_ok=True)
threshold = 0.7
crop_df = create_crops(
    results=results,
    image_df=images,
    image_folder=img_path,
    output_folder=crop_folder,
    threshold=threshold
)



##########################
############# STEP 2
##########################


import numpy as np


def simple_split(
    df,
    group_col="location",
    train_frac=0.7,
    val_frac=0.15,
    test_frac=0.15,
    seed=123
):
    """
    Split whole groups into train/val/test.
    Every unique value in group_col goes entirely into one set.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    groups = df[group_col].unique()
    rng = np.random.default_rng(seed)
    groups = rng.permutation(groups)
    n_groups = len(groups)
    n_train = round(train_frac * n_groups)
    n_val = round(val_frac * n_groups)
    train_groups = groups[:n_train]
    val_groups = groups[n_train:n_train + n_val]
    test_groups = groups[n_train + n_val:]
    df = df.copy()
    df["split"] = "test"
    df.loc[df[group_col].isin(train_groups), "split"] = "train"
    df.loc[df[group_col].isin(val_groups), "split"] = "val"
    return df

simple_split_data = simple_split(
    crop_df,
    group_col="session",
    train_frac=0.7,
    val_frac=0.15,
    test_frac=0.15,
    seed=123
)

# total images per split
split_counts = (
    simple_split_data.groupby("split")
    .size()
    .reset_index(name="n_images")
)
print(split_counts)

# species image counts per split
species_split = pd.crosstab(
    simple_split_data["tag"],
    simple_split_data["split"]
)

print(species_split)



#### greedy split
import numpy as np
import pandas as pd


def greedy_species_split(
    df,
    group_col="location",
    class_col="tag",
    train_frac=0.7,
    val_frac=0.15,
    test_frac=0.15,
):
    # ---------- sanity checks ----------
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    # number of images per location
    location_sizes = df.groupby(group_col).size().to_dict()
    # all locations for each species
    species_locations = (
        df.groupby(class_col)[group_col]
        .unique()
        .to_dict()
    )
    # check feasibility
    n_locations = {
        species: len(locs)
        for species, locs in species_locations.items()
    }
    impossible = {
        species: n
        for species, n in n_locations.items()
        if n < 3
    }
    if len(impossible) > 0:
        msg = "\n".join(
            f"{species}: {n} locations"
            for species, n in impossible.items()
        )
        raise ValueError(
            "These species occur in fewer than 3 locations "
            "and cannot appear in train/val/test:\n"
            + msg
        )
    # process rare species first
    species_order = sorted(
        species_locations.keys(),
        key=lambda s: len(species_locations[s])
    )
    # location -> split
    location_split = {}
    target = {
        "train": train_frac,
        "val": val_frac,
        "test": test_frac
    }
    def current_counts():
        counts = {
            "train": 0,
            "val": 0,
            "test": 0
        }
        for loc, split in location_split.items():
            counts[split] += location_sizes[loc]
        return counts
    # ---------- greedy assignment ----------
    for species in species_order:
        locs = species_locations[species]
        assigned = {}
        unassigned = []
        for loc in locs:
            if loc in location_split:
                assigned[loc] = location_split[loc]
            else:
                unassigned.append(loc)
        present_splits = set(assigned.values())
        missing_splits = [
            s for s in ["train", "val", "test"]
            if s not in present_splits
        ]
        counts = current_counts()
        total_images = max(sum(counts.values()), 1)
        # first assign locations needed so this species
        # occurs in every split
        for split in missing_splits:
            if len(unassigned) == 0:
                break
            # assign largest remaining location first
            loc = max(
                unassigned,
                key=lambda x: location_sizes[x]
            )
            location_split[loc] = split
            unassigned.remove(loc)
        # assign any leftover locations according to deficit
        while len(unassigned) > 0:
            counts = current_counts()
            total_images = max(sum(counts.values()), 1)
            current_prop = {
                s: counts[s] / total_images
                for s in counts
            }
            deficit = {
                s: target[s] - current_prop[s]
                for s in target
            }
            best_split = max(
                deficit,
                key=deficit.get
            )
            loc = max(
                unassigned,
                key=lambda x: location_sizes[x]
            )
            location_split[loc] = best_split
            unassigned.remove(loc)
    # ---------- create final dataframe ----------
    out = df.copy()
    out["split"] = out[group_col].map(location_split)
    # ---------- diagnostics ----------
    print("\nImages per split:")
    print(out["split"].value_counts())
    print("\nLocations per split:")
    print(
        out.groupby("split")[group_col]
        .nunique()
    )
    species_check = pd.crosstab(
        out[class_col],
        out["split"]
    )
    missing_species = (
        species_check == 0
    ).any(axis=1)
    if missing_species.any():
        print(
            "\nWARNING: some species are still missing from a split:"
        )
        print(species_check.loc[missing_species])
    return out


greedy_split_data = greedy_species_split(
                            crop_df,
                            group_col="session",
                            class_col="tag",
                            train_frac=0.8,
                            val_frac=0.1,
                            test_frac=0.1
                        )

pd.crosstab(
    greedy_split_data["tag"],
    greedy_split_data["split"]
)

pd.crosstab(
    greedy_split_data["tag"],
    greedy_split_data["split"],
    normalize="index"
).round(3)

greedy_split_data.to_csv(
    os.path.join(results_dir, "greedy_split_data.csv"),
    index=False
)

###################
### step 4
###################

## AI TRAINING

species_to_id = {
    species: i
    for i, species in enumerate(sorted(greedy_split_data["tag"].unique()))
}
greedy_split_data["tag_id"] = greedy_split_data["tag"].map(species_to_id)

train_split = greedy_split_data[greedy_split_data["split"] == "train"].copy()
val_split = greedy_split_data[greedy_split_data["split"] == "val"].copy()
test_split = greedy_split_data[greedy_split_data["split"] == "test"].copy()



config_file = "/home/aimee/ownCloud/AIErrorOccupancy_workshop/Step4_output/config.yml"
global_cfg, train_cfg = parse_config_file(Path(config_file))


##load training and testing data 
crop_folder = "/home/aimee/ownCloud/AIErrorOccupancy_workshop/Step2_output/crops"  

train_imgs,val_imgs,train_labels,val_labels,species_names,species_numbers = generate_training_input(train_split,val_split,crop_folder, "crop_image", "tag_id", "tag")

test_imgs,test_labels = generate_testing_input(test_split,crop_folder, "crop_image", "tag_id")

#### 

#create model
import timm

timm_model = timm.create_model(
        "hf-hub:timm/efficientnet_b3.ra2_in1k",
        pretrained=train_cfg["pretrained"],
        features_only=False,
    )
timm_model.reset_classifier(num_classes=len(species_numbers), global_pool="avg")

### predict without training

prediction = predict_dataset(timm_model,test_imgs,test_labels, train_cfg)

from sklearn.metrics import classification_report


report = classification_report(
    test_labels,
    prediction,
    labels=species_numbers,
    target_names=species_names,zero_division=0
)

print(report)


#### confusion matrix
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

cm = confusion_matrix(
    test_labels,
    prediction,
    labels=species_numbers
)

cm_norm = cm / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(10, 10))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)

ax.set_xticks(np.arange(len(species_names)))
ax.set_yticks(np.arange(len(species_names)))

ax.set_xticklabels(species_names, rotation=90)
ax.set_yticklabels(species_names)

ax.set_xlabel("Predicted")
ax.set_ylabel("True")

plt.colorbar(im, ax=ax, label="Recall")
plt.tight_layout()
plt.savefig("/home/aimee/ownCloud/AIErrorOccupancy_workshop/Step4_output/confusion_matrix_no_train.png", dpi=300, bbox_inches="tight")




##load model 

train_model = train_model(timm_model,train_imgs,train_labels,val_imgs,val_labels,train_cfg)




##### SAMPLER
from collections import Counter
from torch.utils.data import WeightedRandomSampler

def create_sampler(train_labels,config):
    label_counts = Counter(train_labels)
    class_weights = {cls: 1.0 / np.sqrt(count) for cls, count in label_counts.items()}
    sample_weights = np.array([class_weights[label] for label in train_labels])
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=config["epoch_samples"], 
        replacement=True
    )
    return sampler


###transforms
  transforms:
    geometric:
      random_resize: True
      random_horizontal_flip: True
      random_vertical_flip: False
      gaussian_blur: True
    color:
      random_grayscale: True
      color_jitter: True
    p_geometric: .3
    p_color: .3