#load needed packages

import pandas as pd
from megadetector.detection.run_detector_batch import (
    load_and_run_detector_batch,
    write_results_to_file,
)


##########################
############# STEP 0
##########################

# file that has image names + tags
image_file = "path/to/imageFile.csv"
# directory where images are saved
img_path = "myPath/to/images"
# directory to save outputs
results_dir = "myPath/to/output"


## load data 
images = pd.read_csv(image_file, sep=",")

##########################
############# STEP 1
##########################

## get image paths
filenames = img_path + "/" + images["image"].values

results = load_and_run_detector_batch( "MDV5A", filenames, quiet=True)  #Best for laptops/edge: MDV6-yolov10-c (2.3M params, runs on CPU)


############ fix if you want to run it with multiple cpu

import multiprocessing as mp


mp.set_start_method("spawn", force=True)

results = load_and_run_detector_batch(
    "MDV5A",
    filenames,
    n_cores=2
)



#save output to file

outputName = f"{results_dir}/MDClassification.json"
write_results_to_file(
    results, outputName, relative_path_base=img_path, detector_file="MDV5A"
)
print("output saved to", outputName)

##########################
############# STEP 2
##########################