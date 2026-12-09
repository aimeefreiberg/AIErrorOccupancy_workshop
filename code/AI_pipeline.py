#load needed packages

import pandas as pd
from megadetector.detection.run_detector_batch import (
    load_and_run_detector_batch,
    write_results_to_file,
)


#define input

# file that has image names + tags
image_file = "path/to/imageFile.csv"
# directory where images are saved
img_path = "myPath/to/images"
# directory to save outputs
results_dir = "myPath/to/output"


## load data 
images = pd.read_csv(image_file, sep=",")

## get image paths
filenames = img_path + "/" + images["image"].values

results = load_and_run_detector_batch( "MDV5A", filenames, use_image_queue=True, loader_workers=5, quiet=True)  #Best for laptops/edge: MDV6-yolov10-c (2.3M params, runs on CPU)

#save output to file

outputName = f"{results_dir}/MDClassification.json"
write_results_to_file(
    results, outputName, relative_path_base=img_path, detector_file="MDV5A"
)

print("output saved to", outputName)