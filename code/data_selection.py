#### selecting images for running the 1st part of the workshop

####

import pandas as pd

###
image_file = "/home/aimee/Documents/AIErrorOccupancy_workshop/data/NCT_species_tags.csv"
allTaggedImages = pd.read_csv(image_file, sep=",")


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
"defassa waterbuck"]

allTaggedImages = allTaggedImages[allTaggedImages["tag"].isin(species)]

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
copyFolder  = "/home/aimee/ownCloud/AIErrorOccupancy_workshop"

filenames = img_path + selection["Folder"].values + selection["image"].values
for src in filenames:
    shutil.copy2(src, copyFolder)

selection = selection[selection["image"] != bad_image]

##### remove non-essential columns

selection = selection.drop(columns=["time", "Folder"])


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
)

selection["new_image_name"] = (
    selection["location"]
    + "_"
    + selection["session"].str.replace("/", "_", regex=False)
    + "_image_"
    + selection["image_num"].astype(str)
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
    selection["new_image_name"] != "location_189_session_158_image_1.JPG"
]