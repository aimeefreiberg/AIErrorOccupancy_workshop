#### selecting images for running the 1st part of the workshop

####

import pandas as pd

### get species tags

allTaggedImages = pd.read_csv("/home/aimee/Documents/AIErrorOccupancy_workshop/data/NCT_species_tags.csv")


###keep only tags from specific species
species = ["vegetation",
"eastern blue duiker",
"western yellow backed duiker",
"nile bushbuck",
"olive baboon",
"african civet",
"common warthog",
"red river hog",
"white tailed mongoose",
"crested porcupine",
"giant forest hog",
"red flanked duiker",
"western crested guineafowl",
"weyns duiker",
"western african buffalo",
"rusty spotted genet",
"bush duiker",
"helmeted guineafowl",
"aardvark",
"african leopard",
"lowland bongo antelope",
"spotted hyena",
"western-guereza",
"eastern giant eland antelope",
"defassa waterbuck", 
"other"]



img_path = "/ctData/ct_data/ct_newOrganization/"

allTaggedImages = allTaggedImages[allTaggedImages["tag"].isin(species)]

allTaggedImages["fullPath"] = img_path + allTaggedImages["Folder"] + allTaggedImages["image"]

allTaggedImages["exists"] = allTaggedImages["fullPath"].apply(os.path.isfile)

print(f"Total missing files: {(~allTaggedImages['exists']).sum()}")

allTaggedImages = allTaggedImages[allTaggedImages["exists"]].copy()

allTaggedImages.drop(columns="exists", inplace=True)

import numpy as np

target_n = 500

# species abundances
counts = allTaggedImages["tag"].value_counts()

# sqrt weights
weights = np.sqrt(counts)
weights = weights / weights.sum()

# target samples per species
n_per_species = np.round(weights * target_n).astype(int)

parts = []

for tag, grp in allTaggedImages.groupby("tag"):
    n = min(len(grp), n_per_species.loc[tag])
    parts.append(grp.sample(n=n, random_state=42))

selection = pd.concat(parts, ignore_index=True)

print(selection["tag"].value_counts())

location_counts = (
    selection
    .groupby("tag")["session"]
    .nunique()
    .sort_values(ascending=False)
)

print(location_counts)

#############
### testing 
#############

### copy the images into a folder
import shutil
import os
copyFolder  = "/home/aimee/ownCloud/AIErrorOccupancy_workshop/Images"

filenames = img_path + selection["Folder"].values + selection["image"].values

os.path.isfile(filenames[0])

wrongFiles = 0
for src in filenames:
    if not os.path.isfile(src):
        print(f"File not found: {src}")
        wrongFiles += 1

print(f"Total missing files: {wrongFiles}")

for src in filenames:
    shutil.copy2(src, copyFolder)


##### remove non-essential columns

selection = selection.drop(columns=["time", "Folder"])

selection = selection.drop(columns=["fullPath"])
### add locatio info

import ast
locationSessionKey = pd.read_csv("/home/aimee/Documents/LocationSessionKey_June2026.csv")
locationSessionKey["CtName"] = locationSessionKey["CtName"].apply(ast.literal_eval)

session_to_location = {
    session: row["location"]
    for _, row in locationSessionKey.iterrows()
    for session in row["CtName"]
}

selection["location"] = selection["session"].map(session_to_location)

### change location and session to be numbered

session_map = {
    session: f"session_{i+1}"
    for i, session in enumerate(selection["session"].unique())
}

selection["session"] = selection["session"].map(session_map)

### rename the images to be numbered and the file

selection["image_num"] = (
    selection.groupby(["location", "session"])
    .cumcount()
    .add(1)
    .astype("int64")
)


selection["new_image_name"] = (
    selection["location"]
    + "_"
    + selection["session"].str.replace("/", "_", regex=False)
    + "_image_"
    + selection["image_num"].astype(str) +  ".JPG"
)

### rename files 

from pathlib import Path

copyFolder = Path(copyFolder)

for _, row in selection.iterrows():
    (copyFolder / row["image"]).rename(
        copyFolder / row["new_image_name"]
    )


selection["image"] = selection["new_image_name"]
selection = selection.drop(columns=["image_num"]) #"new_image_name", 



selection = selection[
    [
        "image",
        "location",
        "session",
        "tag",
    ]
]

selection.to_csv("/home/aimee/Documents/AIErrorOccupancy_workshop/data/ai_pipelineImages.csv", index=False)

### drop image if there is an issue
selection = selection[
    selection["image"] != "SEASONXXX2013_dry_seasonXXXLOCATIONXXX5.776532N_23.573191E_dlg_tog_pag_1XXXDATEXXX2014-02-04_to_2014-02-08XXXIMAGEXXXEK000127.JPG"
]