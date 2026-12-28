# Inferring Occupancy from Camera Trap Data

## Set up

You will need to clone the repository [Leopard](https://bitbucket.org/wegmannlab/leopard/src/master/). After, open a termial at the folder you cloned the directory into and move into the directory with the command

```bash
 cd Leopard
```

to compile the tool, run 
```bash
mkdir build
cd build
cmake ..
make # alternatively, you can use 'make -j4' to use 4 threads
```


## Part 1 - a simple occupancy Models on data with errors

In this part you will explore how errors influence occupancy if you take them as truth. For this, you will simulate data with a chosen error rate and number of images per location. You will then compare the results of the occupancy model when you ignore errors to the learned occupancy that uses data without errors.

As the model takes a few minutes to run, we will explore several test cases as a group. For this I have prepared a [table](https://docs.google.com/spreadsheets/d/1rR30AH4Q-Lm-sG66qvj28eYvPyhUSGGYhXAHk7AvwQA/edit?usp=sharing) where you can fill the combination of error rate and number of images per location that you simulated data for. After you have run the model, please add the results between the learned occupancy and the true occupancy to the table for the parameters you used.

Recommended values where there should be enough data to learn the occupancy are:

-  10 - 200 images per location. Values need to be integers
-  error rates between 0.01-0.95. Values need to be fractions between 0 and 1.

You can run as many tests as you wish, but I would recommend to run at least 3-5 combinations. It is helpful to keep one of the parameters fixed (either error rate or number of images per location) and vary the other parameter to see how it influences the learned occupancy.

### simulate data

This simulation command will simulate 60 locations with your chosen number of images per location. It simulates 5 species and one vegetation class (the image has no animal). It will simulate so that 20% of all data is labelled by a human and therefore has no errors. The rest of the data is simulated with the chosen error rate. The output will be stored in the folder you specify.


```bash
#change into the build directory where the tool is compiled
cd build

#define where you wish the output to be stored
outputFolder="path/to/outputFolder"
mkdir $outputFolder

errorRate=0.2 #your chosen error rate
numImgs=150 #your chosen number of images per location

##generating a name for the run based on the parameters
runName="errorRate_${errorRate}_numImgs_${numImgs}"

## this is the basic simiulation command

./leopard simulate \
    --out "${outputFolder}/${runName}" \
    --numCategories 6 \
    --numLocations 60 \
    --numImgsLocation "$numImgs" \
    --specErrorMean "$errorRate" \
    --fracSessions 1.0 \
    --kappa "0.00001" \
    --specErrorVariance "0.00001" \
    --theta 50
```

### running the occupancy model without classification errors

First, you will run the occupancy model setting s to the truth. This simulates the case that all data was labelled without errors. The output will be stored in the folder you specified above. Due to the model we are running being more than an simple occupancy model, we have to turn off the inference of some parameters.

```bash

baseParamSimulated="${outputFolder}/${runName}_simulated.txt"
betaErrSimulated="${outputFolder}/${runName}_beta_err_simulated.txt"
epsilonSimulated="${outputFolder}/${runName}_epsilon_simulated.txt"
sSimulated="${outputFolder}/${runName}_s_simulated.txt"

./leopard infer \
            --out "${outputFolder}/${runName}_sSet" \
            --species "${outputFolder}/${runName}speciesNames.txt" \
            --locations "${outputFolder}/${runName}simulated_location_covariates.csv" \
            --images "${outputFolder}/${runName}simulated_image_covariates.csv" \
            --confmatrix "${outputFolder}/${runName}simulated_confusionmatrix.csv" \
            --emptyClass "vegetation" \
            --s.update false \ #s are fixed and set to the truth
            --s "$sSimulated" \
            --logK.update false \ #everthing below turns off error modelling
            --kappa "0.00001" \
            --p_err.update false \
            --p_err "$baseParamSimulated" \
            --gamma_err.update false \
            --gamma_err "$baseParamSimulated" \
            --err_mu.update false \
            --err_mu "$baseParamSimulated" \
            --err_var0.update false \
            --err_var0 "$baseParamSimulated" \
            --err_var1.update false \
            --err_var1 "$baseParamSimulated" \
            --beta_slope_err.update false \
            --beta_slope_err "$betaErrSimulated" \
            --mu.update false \
            --mu "$baseParamSimulated" \
            --sigma2.update false \
            --sigma2 "$baseParamSimulated" \
            --beta_intercept_err.update false \
            --beta_intercept_err "$betaErrSimulated" \
            --epsilon.update false \
            --epsilon "$epsilonSimulated" \
            --r.update false \
            --r "$baseParamSimulated" \
            --fixedSeed 1 \ #a fixed seed allows reproducibility but is not mandatory 
            --numThreads 4 #you can run the model with several threads in parallel to speed up the inference, only do this if you think your computer can handle it. If you are unsure, just use 1 thread.
```

### running the occupancy model ignoring classification errors

As the next step, you will run the occupancy the same way, with the difference being that s is not fixed to the truth but set to the simulated data with classification errors.

```bash

./leopard infer \
            --out "${outputFolder}/${runName}_errorIgnored" \
            --species "${outputFolder}/${runName}speciesNames.txt" \
            --locations "${outputFolder}/${runName}simulated_location_covariates.csv" \
            --images "${outputFolder}/${runName}simulated_image_covariates.csv" \
            --confmatrix "${outputFolder}/${runName}simulated_confusionmatrix.csv" \
            --emptyClass "vegetation" \
            --ignoreError true \ # this interprets the data as truth
            --s.update false \
            --logK.update false \ #everthing below turns off error modelling
            --kappa "0.00001" \ 
            --p_err.update false \
            --p_err "$baseParamSimulated" \
            --gamma_err.update false \
            --gamma_err "$baseParamSimulated" \
            --err_mu.update false \
            --err_mu "$baseParamSimulated" \
            --err_var0.update false \
            --err_var0 "$baseParamSimulated" \
            --err_var1.update false \
            --err_var1 "$baseParamSimulated" \
            --beta_slope_err.update false \
            --beta_slope_err "$betaErrSimulated" \
            --mu.update false \
            --mu "$baseParamSimulated" \
            --sigma2.update false \
            --sigma2 "$baseParamSimulated" \
            --beta_intercept_err.update false \
            --beta_intercept_err "$betaErrSimulated" \
            --epsilon.update false \
            --epsilon "$epsilonSimulated" \
            --r.update false \
            --r "$baseParamSimulated" \
            --fixedSeed 1 \
            --numThreads 4
```

### analyzing the results

After you have run the model, you can analyze the results by comparing the learned occupancy to the true occupancy. You can do this by calculating the correlation between the two. To calculate the correlation, you can use the script `Afternoon/calcPerformanceMetrics.py` that is provided in the switch drive. You will need to change the path to the script in the code below to where you have stored it. The values will be printed to the terminal.

```bash
#define the output to use for analysis
zPostKnown="${outputFolder}/${runName}_sSet_statePosteriors.txt"
zPostErrorIgnored="${outputFolder}/${runName}_errorIgnored_statePosteriors.txt"

pathToScript="path/to/performance/script/" #change this to the path where you have stored the script calcPerformanceMetrics.py

result=$(python3 "${pathToScript}calcPerformanceMetrics.py" \
                        -K "$zPostKnown" \
                        -U "$zPostErrorIgnored")

read correlation norm_bias slope mae <<< "$result"

echo "Performance metrics for error rate $errorRate and $numImgs images per location is:"
echo "Correlation: $correlation"
echo "Normalized Bias: $norm_bias"
echo "Slope: $slope"
echo "MAE: $mae"
```

Now fill the metricts into the table. Write in the images per location (e.g. 10, 50, 100, 150) and the error rate (e.g. 0.01, 0.1, 0.2, 0.4, 0.6, 0.95) you used for the simulation and inference into the table and add the the result values you calculated.

### looking at the results

After everyone has filled values into the table, you can look at the results and see how the correlation between the learned occupancy and the true occupancy changes with increasing error rates and decreasing number of images per location. You can also look at the normalized bias, slope and mean average error to see how they change. 

- whats the effect of increasing error rates on the correlation between learned and true occupancy?
- whats the effect of decreasing number of images per location on the correlation between learned and true occupancy?
- Can you deduce from the bias, slope and mean average error why correlation changes?

## Part 2 - Allowing for Errors

In the next part, we allow the model to learn the false positive threshold $\kappa$. This is the threshold that determines how many images need to be classified as a species before the model assumes that the species is present. This counteracts the effect of false positives in the data. The model will learn this threshold from the data and use it to infer occupancy.

## simulation and running the model without errors

For this step, same as in part 1, you will simulate data with a chosen error rate and number of images per location. You can then fill your results in the prepared [table](https://docs.google.com/spreadsheets/d/1j7Jng-1_48NsVCFxf-a374xl-WH1Cgf28PfGgs5qF_A/edit?usp=sharing).  In the next step, you will run the occupancy model that also learns $\kappa$ from the data.

```bash
./leopard infer \
            --out "${outputFolder}/${runName}_errorIgnored" \
            --species "${outputFolder}/${runName}speciesNames.txt" \
            --locations "${outputFolder}/${runName}simulated_location_covariates.csv" \
            --images "${outputFolder}/${runName}simulated_image_covariates.csv" \
            --confmatrix "${outputFolder}/${runName}simulated_confusionmatrix.csv" \
            --emptyClass "vegetation" \
            --ignoreError true \ # this interprets the data as truth
            --s.update false \ #kappa is now learned, the rest of the parameters are fixed to the truth
            --p_err.update false \ 
            --p_err "$baseParamSimulated" \
            --gamma_err.update false \
            --gamma_err "$baseParamSimulated" \
            --err_mu.update false \
            --err_mu "$baseParamSimulated" \
            --err_var0.update false \
            --err_var0 "$baseParamSimulated" \
            --err_var1.update false \
            --err_var1 "$baseParamSimulated" \
            --beta_slope_err.update false \
            --beta_slope_err "$betaErrSimulated" \
            --mu.update false \
            --mu "$baseParamSimulated" \
            --sigma2.update false \
            --sigma2 "$baseParamSimulated" \
            --beta_intercept_err.update false \
            --beta_intercept_err "$betaErrSimulated" \
            --epsilon.update false \
            --epsilon "$epsilonSimulated" \
            --r.update false \
            --r "$baseParamSimulated" \
            --fixedSeed 1 \
            --numThreads 4
```

After, you can analyze the results the same way as in part 1. Fill in the results into the table under the specific tabs for the error rates and images per location you used.

```bash
#define the output to use for analysis
zPostKnown="${outputFolder}/${runName}_sSet_statePosteriors.txt"
zPostErrorIgnored="${outputFolder}/${runName}_errorIgnored_statePosteriors.txt"

pathToScript="path/to/performance/script/" #change this to the path where you have stored the script calcPerformanceMetrics.py

result=$(python3 "${pathToScript}calcPerformanceMetrics.py" \
                        -K "$zPostKnown" \
                        -U "$zPostErrorIgnored")

read correlation norm_bias slope mae <<< "$result"

echo "Performance metrics for error rate $errorRate and $numImgs images per location when kappa is learned is:"
echo "Correlation: $correlation"
echo "Normalized Bias: $norm_bias"
echo "Slope: $slope"
echo "MAE: $mae"
```

After everyone has filled in the table, you can look at the results the same as in part 1. What is the effect of learning $\kappa$ on the correlation between learned and true occupancy? How does this change with increasing error rates and decreasing number of images per location?

- Is learning $\kappa$ beneficial for the correlation between learned and true occupancy?
- Are there any cases where learning $\kappa$ does not improve the correlation between learned and true occupancy?
- Can you deduce from the bias, slope and mean average error what is happening?


## Part 3 - Inferring Errors

We will now repeat the previous experiment, but this time we will allow the model to learn the false positive threshold $\kappa$ and error rate per image from the data as well as a confusion matrix. This will allow the model to counteract the effect of false positives and false negatives in the data. The model will learn these parameters from the data and use them to infer occupancy.

Simulation and the intial model run is the same as in part 1 and 2. The final inference run can be called with the command:

```bash
./leopard infer \
    --out "${outputFolder}/${runName}_errorIgnored" \
    --species "${outputFolder}/${runName}speciesNames.txt" \
    --locations "${outputFolder}/${runName}simulated_location_covariates.csv" \
    --images "${outputFolder}/${runName}simulated_image_covariates.csv" \
    --confmatrix "${outputFolder}/${runName}simulated_confusionmatrix.csv" \
    --emptyClass "vegetation" \
    --fixedSeed 1 \
    --numThreads 8
```

Note, that this inference run will take longer than the previous runs, as it has to learn more parameters from the data. It will also increase with the number of images per location you simulate. Depending on your computer, it might me usefull to run the model with fewer images per location (e.g. 10-100) as to reduce the computational load.

You can analyze the results the same way as in part 1 and 2. Fill in the results into the [table](https://docs.google.com/spreadsheets/d/1j7Jng-1_48NsVCFxf-a374xl-WH1Cgf28PfGgs5qF_A/edit?usp=sharing) for the error rates and images per location you used.

