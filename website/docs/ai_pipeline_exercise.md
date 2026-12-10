# Developing an AI Training Pipeline

The goal of this exercise is to develop a simple AI training pipeline that can be used to train an a species classifier. The pipeline will consist of the following steps:

1. analyze the images using megadetector
2. filter the images and generate crops from the megadetector results
3. split the data into training, validation and test sets
4. train a species classifier
5. evaluate the performance of the classifier on the  test set

If you are finished with the exercise, you can try to improve the pipeline by adding some additional steps. Some suggestions for improvements are provided at the end of the exercise.

## Step 0: load data

1. Activate the conda environment that you created during the setup in a bash terminal and activate python:

```bash
conda activate ISEC_Workshop
python3
```

2. load the file "XXX" that contains the images names and tags into a pandas dataframe.
3. Set a variable to the path where the images are saved 
4. Set a variable to the path where you want to save the outputs.

Now you should have all the data that you need to start the exercise. You can now start developing your AI training pipeline.

## Step 1: Megadetector

Megadetector has extensive documentation for [processing](https://megadetector.readthedocs.io/en/latest/detection.html) where you can find more information about the functions and their parameters. Megadetector also has many [post processing functions](https://megadetector.readthedocs.io/en/latest/postprocessing.html) that may be useful for your analysis. Additionally, there are also functions for [visualization](https://megadetector.readthedocs.io/en/latest/visualization.html).


1. run megadetector on all images. If you wish you can save the results to a file in your output directory. 


??? hint "Hint 1"

    You want to run the function 
    ```python
    megadetector.detection.run_detector_batch.load_and_run_detector_batch(input_arguments)
    ```
    which you can find in the "processing" documentation listed above.

??? success "Solution"

    ```python
    #extract image names, and give folder where they are stored
    filenames = img_path + "/" + images["image"].values

    #run Megadetector
    results = load_and_run_detector_batch( "MDV5A", filenames, quiet=True)

    #optionally, you can save them in a file
    outputName = f"{results_dir}/MDClassification.json"
    write_results_to_file(results, outputName, relative_path_base=img_path, detector_file="MDV5A")
    print("output saved to", outputName)
    ```


2. Inspect the results of all images using accuracy, precision, recall, and F1 score. Check how they change depending on the confidence threshold you use to filter. 

??? hint "Hint 1 using megadetector functions"

     
    ```python
    ```

??? success "Solution"

??? hint "Hint 1 writing your own functions"

     
    ```python
    ```

??? success "Solution"


3. Do the same statistics but now per species. Can you find differences in performance between species? Are there any patterns ? 

??? hint "Hint 1: using megadetector functions"

     
    ```python
    ```

??? hint "Hint 1: writing your own functions"

     
    ```python
    ```

4. Inspect some of the boxes visually to get a sense for the data, especially if megadetector misclassified the image. There is an existing function in megadetector for this purpose. Are there any issues with the bounding boxes? Are there any patterns in the bounding boxes that may cause an issue when training the species classifier later?

??? hint "Hint 1"

    draw boxes on the images using the function from megadetector 
    ```python
    ```

??? hint "Hint 2"

    Vizualize images for species that generally have a low performance. Also, images that have a lot of bounding boxes with low confidence scores are interesting to look at.


## Step 2: generate crops

1. Use the previous results of megadetector and filter the images using your preferred confidence threshold.

2. For the accepted megadetector results, generate crops of the images using the bounding boxes provided by megadetector. Save the crops in a folder in your output directory. To use them later for training, you need to save information about the crops in a pandas data frame.
The data frame should contain the following information: 

| crop_name | location | session | tag | dateTime
|------|---------|----------|----------|---------|
| image1_crop1.jpg | Location_A   | Session_1  | Leopard | 2023-05-12 10:05:23
| image1_crop2.jpg | Location_A   | Session_1  | Bushbuck | 2023-05-12 10:05:23
| image2_crop1.jpg | Location_B   | Session_1  | Buffalo  | 2023-07-01 8:23:05
| image3_crop1.jpg | Location_B   | Session_1  | Vegetation  | 2023-07-02 15:49:57

??? hint "Hint 1"

    use function from MD
    ```python
    ```




## Step 3: split the data into training, validation, and test sets

1. Now that you have the crops and the information about them in a pandas data frame, you can split the data into training, validation, and test sets. Consider important factors when splitting the data, so when you test your model you don't get biased results. 

??? hint "Hint 1"

    use MD function 
    ```python
    ```

2. Inspect how many images you have in each set and how many images you have per species. Are there any issues with the data split?

## Step 4: train a species classifier

Due to time constraints, I have provided a pre-trained model that you can use to initialize your model. This will significantly reduce the training time and allow you to focus on the other steps of the pipeline. 

1. After having generated the 3 datasets. Use them to train a species classifier.  Then you then improve the model by training it on your training set.


YOU NEED TO PROVIDE SOME MORE DETAILED INFORMATION ON HOW TO DO THIS


??? hint "Hint 1"

    you can filter get the images for specific species using 
    ```python
    ```

## Step 5: evaluate the species classifier

1. evaluate the performance of the classifier on the test set. Use accuracy, precision, recall, and F1 score to evaluate the performance of the classifier.

??? hint "Hint 1"

    you can filter get the images for specific species using 
    ```python
    ```

2. See how the performance changes if you calculate them per species. Are there any patterns in the performance of the classifier? Are there any species that are more difficult to classify than others? 

3. To further investigate species classification, generate and plot a confusion matrix. Are there any patterns in the confusion matrix? Are there any species that are more likely to be confused with others? Why may that be the case?

4. For more in depth understanding, it is always a good idea to inspect the images that were misclassified. This may give you some insight into why the model is misclassifying certain species or images. 

5. You can also invest some time to inspect if there are other factors besides species that make classification more difficult. Some options may be the location or time of day.


# Pipeline improvements

The pipeline that you have developed is a simple one. There are many ways to improve the pipeline and the performance of the classifier. By adding some simple steps to the pipeline, you can improve the performance of the classifier. Due to the limited workshop time, you will only implement these changes. Fully evaluating their impact would require retraining and comparing models, which is beyond the scope of this exercise.

## Improvement A: Sampling strategies

One issue that you will have seen that the model is worse at classifying some species than others. This is likely due to the fact that some species are underrepresented in the training set. To improve the performance of the classifier, you can tell the model to look the same number of images for each species. Practically, this means that it will not see all the samples of the overrepresented species, but it will see all the samples several times for each of the underrepresented species. This is called sampling.

As a first approach, I would suggest using a simple random sampling strategy. You can implement this by using the "WeightedRandomSampler" class from the "torch.utils.data" module. You can find more information about this class in the [documentation](https://pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler). 

??? hint "Hint 1"

    you can filter get the images for specific species using 
    ```python
    ```

## Improvement B: Data augmentation

Even if the model sees the same number of images for each species, for rare species there may be a lack of diversity in the images. This can be a problem for the model, as it may not learn to generalize well to new images. To improve the performance of the classifier, you can use data augmentation techniques to generate new images from the existing ones. This can be done by applying random transformations to the images, such as rotation, flipping, and scaling. 


??? hint "Hint 1"

    you can filter get the images for specific species using 

    ```python
    test
    ```

## Improvement C: Data Splitting

As we split the data into the 3 sets grouped by either time or location, perfomance may be very biased based on which group of images lands in which set. This may also be causes be some groups having many more images than others. To see the effect, use different subsets of the data from the ones before and see how the performance changes. 