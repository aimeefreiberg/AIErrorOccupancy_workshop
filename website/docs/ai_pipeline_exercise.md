# Developing an AI Training Pipeline

The goal of this exercise is to develop a simple AI training pipeline that can be used to train an a species classifier. The pipeline will consist of the following steps:

1. analyze the images using megadetector
2. filter the images and generate crops from the megadetector results
3. split the data into training, validation and test sets
4. train a species classifier
5. evaluate the performance of the classifier on the  test set

If you are finished with the exercise, you can try to improve the pipeline by adding some additional steps. Some suggestions for improvements are provided at the end of the exercise.

## Step 0: load data

-  Activate the conda environment that you created during the setup in a bash terminal and activate python:

```bash
conda activate ISEC_Workshop
python3
```

-  load the file "ai_pipelineImages.csv" that contains the images names and tags into a pandas dataframe. You can find it in the 'Images' folder in the [switch drive](https://drive.switch.ch/index.php/s/Ysdo4SBwm7KcLKP). All results that I refer to later can also be found there. 
   
- Set a variable to the path where you want to save the outputs.

Now you should have all the data that you need to start the exercise. You can now start developing your AI training pipeline.

## Step 1: Megadetector

Megadetector has extensive documentation for [processing](https://megadetector.readthedocs.io/en/latest/detection.html) where you can find more information about the functions and their parameters. Megadetector also has many [post processing functions](https://megadetector.readthedocs.io/en/latest/postprocessing.html) that may be useful for your analysis. Additionally, there are also functions for [visualization](https://megadetector.readthedocs.io/en/latest/visualization.html).


- run megadetector on all images. If you wish you can save the results to a file in your output directory. 


```python
megadetector.detection.run_detector_batch.load_and_run_detector_batch(inputArguments)
```

which you can find in the "processing" documentation listed above. Use the model version "MDV5A"

Running megadetector will take round 10 minutes. You can read ahead in the meantime. The output will look like:

```python3
# category 1 is the "animal" category
pseudoResults = [{'file': 'img_1', 'detections': [{'category': '2', 'conf': 0.006, 'bbox': [0.8859, 0.1796, 0.1135, 0.4685]}, {'category': '1', 'conf': 0.008, 'bbox': [0.8864, 0.1814, 0.1135, 0.4675]}, {'category': '1', 'conf': 0.057, 'bbox': [0.8979, 0.5814, 0.102, 0.0833]}, {'category': '1', 'conf': 0.965, 'bbox': [0.0, 0.3027, 0.2218, 0.6666]}], 'max_detection_conf': 0.965}, {'file': 'img_2', 'detections': [{'category': '1', 'conf': 0.735, 'bbox': [0.4782, 0.4807, 0.0665, 0.0592]}], 'max_detection_conf': 0.735}]
```

??? hint "Hint 1"

    You want to run the function with
    ```python
    megadetector.detection.run_detector_batch.load_and_run_detector_batch(model_version, list_of_filenames, quiet=TRUE)
    ```
 
??? success "Solution"

    ```python
    from megadetector.detection.run_detector_batch import (
                                                            load_and_run_detector_batch,
                                                            write_results_to_file,
                                                            )
    import pandas as pd

    #and give folder where they are stored and load images
    img_path="path/to/AIErrorOccupancy_workshop/Images
    #load image file 
    images = pd.read_csv(img_path + "/" + "ai_pipelineImages.csv")
    filenames = img_path + "/" + images["image"].values

    #run Megadetector
    results = load_and_run_detector_batch( "MDV5A", filenames, quiet=True)

    #optionally, you can save them in a file
    outputName = f"{results_dir}/MDClassification.json"
    write_results_to_file(results, outputName, relative_path_base=img_path, detector_file="MDV5A")
    print("output saved to", outputName)
    ```

??? warning "Results"

    You can find the output file for the given dataset in "Step1_output/MDClassification.json". You will have to read it in as a python dictionary and can then continue to work on the next exercises. Then extract the "images" as list of dictionaries. 


- Inspect the results of all images using accuracy, precision, recall, and F1 score. Check how they change depending on the confidence threshold you use to filter. 

??? hint "Hint 1"

     Results is a list of dictionaries. You can tranform the dictionary into a dataframe and extract 1. the image name, 2. confidence score of the "most confident" box and 3.category of that box

    ```python
    md_results = pd.DataFrame([
                {
                    "imageName": r["file"],
                    "max_confidence": r["max_detection_conf"],
                    "category": r["detections"][-1]["category"] if r["detections"] else None
                }
                for r in test_results
                ])
    ```


??? hint "Hint 2"

    Make a column for the images table if there is a species or not in the image (only non species category is vegetation). Then you can do the same from the md_results, where you can filter the category by the threshold of the bounding box. The md_results and image file images are in the same order, you can not compare them directly. For ease of use you can use the library sklearn

    ```python
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    ```

??? success "Solution"

    ```python
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    md_results = pd.DataFrame([
            {
                "imageName": r["file"],
                "max_confidence": r["max_detection_conf"],
                "category": r["detections"][-1]["category"] if r["detections"] else None
            }
            for r in test_results
            ])

    #make Ground truth column for has_animal (1) or not (0)
    images["has_animal"] = (images["tag"] != "vegetation").astype(int)

    #calculate the metrics for different thresholds and compare to ground truth
    thresholds = [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99]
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

    metrics_df = pd.DataFrame(metrics)

    ### make a plot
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
    ```

??? warning "Results"
    
    You can find the generated plot under "Step1_output/md_threshold_metrics.json". 

- Do the same statistics but now per species. Can you find differences in performance between species? Are there any patterns ? 

??? success "Solution"

    ```python
    import random
    import matplotlib.pyplot as plt

    ###calculation is the same as before, but per species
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

    ### generate plot, one for each performance metric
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
    ```

??? warning "Results"
    
    You can find the generated plots under "Step1_output/md_threshold_"metric_name"_species.json". There is one plot for accuracy, f1, precision and recall. 

### Optional

- Inspect some of the boxes visually to get a sense for the data, especially if megadetector misclassified the image. There is an existing function in megadetector for this purpose. Are there any issues with the bounding boxes? Are there any patterns in the bounding boxes that may cause an issue when training the species classifier later?

For this, you can use the function

```python3
from megadetector.visualization.visualization_utils import draw_bounding_boxes_on_file
```

??? success "Solution"

```python
from megadetector.visualization.visualization_utils import draw_bounding_boxes_on_file

import random
import os

#sample random images to vizualize
random_results = random.sample(results, 30)

crops_dir = results_dir + "/md_visual"
os.makedirs(crops_dir, exist_ok=True)

for result in random_results:
    imageName = result["file"]
    imageBase = os.path.basename(imageName).removesuffix(".JPG")
    outName = crops_dir + "/" + imageBase + "_mdBoxDrawn.JPG"
    detections = result["detections"]
    draw_bounding_boxes_on_file(imageName, outName, detections)
```

??? warning "Results"
    
    You can find the generated images with bounding boxes drawn on them under "Step1_output/md_visual". There is one plot for accuracy, f1, precision and recall. 


## Step 2: generate crops

- Use the previous results of megadetector and filter the images using your preferred confidence threshold.

- For the accepted megadetector results, generate crops of the images using the bounding boxes provided by megadetector. Save the crops in a folder in your output directory. To use them later for training, you need to save information about the crops in a pandas data frame.
The data frame should contain the following information: 

| crop_name        | location   | session   | tag        |
| ---------------- | ---------- | --------- | ---------- |
| image1_crop1.jpg | Location_A | Session_1 | Leopard    |
| image1_crop2.jpg | Location_A | Session_1 | Bushbuck   |
| image2_crop1.jpg | Location_B | Session_1 | Buffalo    |
| image3_crop1.jpg | Location_B | Session_1 | Vegetation |

for this, you can use the functions

```python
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
```

that can be called with 

```python3
crop_df = create_crops(MDresults,imageDataframe,image_folder,output_folder_for_crops,threshold)
```


??? success "Solution"

    ```python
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
    ```

??? warning "Results"

    You can find the crops in the folder "Step2_output/crops. IMPORTANT ADD FILE AS WHELL WHEN YOU RUN AGAIN




## Step 3: split the data into training, validation, and test sets

Now that you have the crops and the information about them in a pandas data frame, you can split the data into training, validation, and test sets. Consider important factors when splitting the data, so when you test your model you don't get biased results. 

- first we will make a simple split where we split by session with 80% training and 10% each in validation and testing. We don't consider any other factors. Use the function

```python
import numpy as np


def simple_split(
    df,
    group_col="location",
    train_frac=0.7,
    val_frac=0.15,
    test_frac=0.15,
):
    """
    Split whole groups into train/val/test.
    Every unique value in group_col goes entirely into one set.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    groups = df[group_col].unique()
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
```

??? success "solution"

    use MD function 
    ```python
    simple_split_data = simple_split(
                                    crop_df,
                                    group_col="session",
                                    train_frac=0.80,
                                    val_frac=0.10,
                                    test_frac=0.10
                                    )
    ```

- Inspect how many images you have in each set and how many images you have per species. Are there any issues with the data split?

??? success "solution"

    ```python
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
    ```

- Now due to issues seen in the first splitter, we will be a bit more clever and introduce two conditions. Every species must be represented in every set of of the split and they should try to be split as close as possible to the given split fractions. This will give more even splitting allowing us to train and evaluate every species. Then inspect how the images were split, the same way you did for the simple splitting function. Save the split dataframe into a file. 

The algorithm is a simple greedy algorithm. Where it first assigns the sessions of the species that have the fewest sessions, as their assignment is consequential. It will then iteratively assign the other species to the sets to allow for the most balanced split.  

```python3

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

```

??? success "Solution"

    ```python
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
    ```



## Step 4: train a species classifier

Due to time constraints, I have provided support functions in "Step4_output/support_functions.py". Load them into your python to run the next steps. 

- Load your dataframe that has the split information. For training an AI model, you need to trainslate the tags from string to numbers. Create a new column "tag_id" that holds the numeric tag. After, split the 3 different sets into 3 different datafames "train_split, val_split, test_split"

??? success "Solution"

    ```python
    species_to_id = {
        species: i + 1
        for i, species in enumerate(sorted(greedy_split_data["tag"].unique()))
    }
    greedy_split_data["tag_id"] = greedy_split_data["tag"].map(species_to_id)

    train_split = greedy_split_data[greedy_split_data["split"] == "train"].copy()
    val_split = greedy_split_data[greedy_split_data["split"] == "val"].copy()
    test_split = greedy_split_data[greedy_split_data["split"] == "test"].copy()
    ```

- Load the "Step4_output/config.yml" file. This is used to save training configurations for the model training. You can use the support function "parse_config_file"

??? success "Solution"

    ```python
    config_file = "/path/to/config.yml"
    global_cfg, train_cfg = parse_config_file(Path(config_file))
    ```


- Now we need to format the data correctly so we can use it for training. The support function "generate_training_input" will do this for you. It returns an array for each: training images, validation images,training labels, validation labels, list of all species as strings, list of all species as numbers. 

- Do the same thing for the test data with the support function "generate_training_input". It returns an array of training images and an array of their labels

??? success "Solution"

    ```python
    crop_folder = "/home/aimee/ownCloud/AIErrorOccupancy_workshop/Step2_output/crops"  

    train_imgs,val_imgs,train_labels,val_labels,species_names,species_numbers = generate_training_input(train_split,val_split,crop_folder, "crop_image", "tag_id", "tag")

    test_imgs,test_labels = generate_testing_input(test_split,crop_folder, "crop_image", "tag_id")

    ```

- Now you need to load the model architecture. The model architecture I am having you train is an "efficientnet_b3". They are relatively small models with good performance. 

```python
import timm

timm_model = timm.create_model(
        "hf-hub:timm/efficientnet_b3.ra2_in1k",
        pretrained=train_cfg["pretrained"],
        features_only=False,
    )
#set the output layer to the number of classes you wish to predict
timm_model.reset_classifier(num_classes=len(species_numbers), global_pool="avg")
```

- as an initial test, predict the images with the model before we have trained it. Use the support function predict_dataset. Then look at how the model performs.

```python
from sklearn.metrics import classification_report

prediction = predict_dataset(timm_model,test_imgs,test_labels, train_cfg)

report = classification_report(
    test_labels,
    prediction,
    labels=species_numbers,
    target_names=species_names,zero_division=0
)

# the support column is the number of true labels of the species in the test set
print(report)

#plot a confusion matrix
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
plt.savefig(results_dir + "/confusion_matrix_no_train.png", dpi=300, bbox_inches="tight")


```

How does the model perform without training ? 

- We now want to train the model. For this you can use the support function "train_model". How does the validation score change during the epochs ? You can run predictions on the test set again to see if there are imrovements. 

??? success "Solution"

    train_model = train_model(timm_model,train_imgs,train_labels,val_imgs,val_labels,train_cfg)

Because of time constraints, you will not be able to train the model enough to get a decent performance. Therefore I will provide you with the same model that you started training, which I have trained for an additional 16 hours with ~630 000 image crops. You can see the result of the training on test data in the files "Step4_output/short_train_report.txt" and "Step4_output/short_train_confusionmatrix.png"

- See how performance changes if you calculate them per species or over all images. Are there any patterns in the performance of the classifier? Are there any species that are more difficult to classify than others? 
- Looking at the confusionmatrix, are there any patterns in the confusion matrix? Are there any species that are more likely to be confused with others? Why may that be the case? 

Finally, I will provide you with a model that I have trained for 32 hours with 5 times the data as the previous model. You can see the result of the training on test data in the files "Step4_output/long_train_report.txt" and "Step4_output/long_train_confusionmatrix.png"

- How has the performance of the model changed with more data and longer training? 
    
- For more in depth understanding, it is always a good idea to inspect the images that were misclassified. This may give you some insight into why the model is misclassifying certain species or images. You can find some misclassified images in "step4/wrongClassifications". Look at them and think about why they were missclassified. 

## Optional
- Do you think of any other factors about the data that may influence performance of the model ? Could they lead to a bias? 

??? hint "Hint 1"

    Habitat type and time of day have an affect, as well as the position and angle of the camera trap. 




# Pipeline improvements

The pipeline that you have developed is a simple one. There are many ways to improve the pipeline and the performance of the classifier. By adding some simple steps to the pipeline, you can improve the performance of the classifier. Due to the limited workshop time, you will only implement these changes. Fully evaluating their impact would require retraining and comparing models, which is beyond the scope of this exercise.

## Improvement A: Sampling strategies

One issue that you will have seen that the model is worse at classifying some species than others. This is likely due to the fact that some species are underrepresented in the training set. To improve the performance of the classifier, you can tell the model to look the same number of images for each species. Practically, this means that it will not see all the samples of the overrepresented species, but it will see all the samples several times for each of the underrepresented species. This is called sampling.

As a first approach, I would suggest using a simple random sampling strategy. You can implement this by using the "WeightedRandomSampler" class from the "torch.utils.data" module. You can find more information about this class in the [documentation](https://pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler). 

??? hint "Hint 1"

    You first need to calulate the classweights, where the species with the least training images have the highest weight. I calculate the weight by 1/sqt(num_training_images). These sample weights can then be used in the WeightedRandomSampler.

??? success "Solution"

    ```python
    from collections import Counter
    from torch.utils.data import WeightedRandomSampler

    def create_sampler(train_labels,config):
        label_counts = Counter(train_labels)
        class_weights = {cls: 1.0 / np.sqrt(count) for cls, count in label_counts.items()}
        sample_weights = np.array([class_weights[label] for label in train_labels])
        sample_weights = torch.DoubleTensor(sample_weights)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=20, #how many images per species should be shown each epoch
            replacement=True #choose a new set of images per species every epoch
        )
        return sampler
    ```

## Improvement B: Data augmentation

Even if the model sees the same number of images for each species, for rare species there may be a lack of diversity in the images. This can be a problem for the model, as it may not learn to generalize well to new images. To improve the performance of the classifier, you can use data augmentation techniques to generate new images from the existing ones. This can be done by applying random transformations to the images. What data augmentations do you think would help perfom the model better?  


??? hint "Examples"

    Some common examples are: rotation, grayscale conversion or blurring the image

??? success "Solution"

    -   Random resized cropping, horizontal flips, slight rotations (± 10°–15°), and affine scaling help models generalize across animals captured at different distances and angles. Avoid vertical flips, as upside-down animals do not occur naturally in camera trap frames.
    - Color jitter (brightness, contrast, saturation, hue), random grayscale conversion (to bridge the domain gap between daytime RGB and nighttime infrared images), and random gamma adjustments simulate harsh sunlight, shadows, and overexposure from the camera trap flash. 
    - Random Erasing / Cutout are heavily used to simulate animals partially obscured by foliage, tall grass, or frame edges, while forcing the network to focus on the animal rather than the static background.
    - Gaussian blur, motion blur (for fast-moving animals), and additive Gaussian noise replicate fog, rain, or low-light sensor grain.

## Improvement C: Data Splitting

As we split the data into the 3 sets grouped by either time or location, perfomance may be very biased based on which group of images lands in which set. This may also be causes be some groups having many more images than others. To see the effect, I have provided 3 confusionmatrixes where the same model predicted 3 different test sets. You can find them in "Step4_output/differentTestSets". Are there any major differences ? 

??? success "Solution"

    What data is in the test set can have a huge impact, especially if you don't have a lot of data. The images in the test set may look very different from the ones during training. Or you can be unlucky and they are of really bad quality or the animal is only partially visible. Thats why it is important to visually inspect some images where the classifier was wrong. 