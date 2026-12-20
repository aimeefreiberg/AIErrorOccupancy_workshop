#!/bin/bash
set -euo pipefail
outputFolder="/data/noisycamtrap/workshop_test"
pathTotool="/home/aimee/Code/Leopard-main/build"
pathToScript="/home/aimee/ownCloud/AIErrorOccupancy_workshop/Afternoon/"
mkdir -p "$outputFolder"
errorRates=(noError 0.01 0.1 0.2 0.4 0.6 0.95)
imagesPerLocation=(10 20 50 100 150)
numLocations=60
corrResultFile="${outputFolder}/correlation_grid_kappaLearned.csv"
normBiasResultFile="${outputFolder}/normBias_grid_kappaLearned.csv"
slopeResultFile="${outputFolder}/slope_grid_kappaLearned.csv"
maeResultFile="${outputFolder}/mae_grid_kappaLearned.csv"
printf "numImgsLocation" > "$corrResultFile"
printf "numImgsLocation" > "$normBiasResultFile"
printf "numImgsLocation" > "$slopeResultFile"
printf "numImgsLocation" > "$maeResultFile"
for errorRate in "${errorRates[@]}"; do
    printf ",%s" "$errorRate" >> "$corrResultFile"
    printf ",%s" "$errorRate" >> "$normBiasResultFile"
    printf ",%s" "$errorRate" >> "$slopeResultFile"
    printf ",%s" "$errorRate" >> "$maeResultFile"
done
printf "\n" >> "$corrResultFile"
printf "\n" >> "$normBiasResultFile"
printf "\n" >> "$slopeResultFile"
printf "\n" >> "$maeResultFile"
for numImgs in "${imagesPerLocation[@]}"; do
    printf "%s" "$numImgs" >> "$corrResultFile"
    printf "%s" "$numImgs" >> "$normBiasResultFile"
    printf "%s" "$numImgs" >> "$slopeResultFile"
    printf "%s" "$numImgs" >> "$maeResultFile"
    for errorRate in "${errorRates[@]}"; do
        runName="imgs${numImgs}_err${errorRate}_"
        echo "========================================"
        echo "Running: $runName"
        echo "Images/location: $numImgs"
        echo "Error rate: $errorRate"
        echo "========================================"
        # SIMULATION
        if [[ "$errorRate" == "noError" ]]; then
            "${pathTotool}/leopard" simulate \
                --out "${outputFolder}/${runName}" \
                --numCategories 6 \
                --numLocations "$numLocations" \
                --numImgsLocation "$numImgs" \
                --fracSessions 1.0 \
                --kappa "0.00001" \
                --noError --theta 50
        else
            "${pathTotool}/leopard" simulate \
                --out "${outputFolder}/${runName}" \
                --numCategories 6 \
                --numLocations "$numLocations" \
                --numImgsLocation "$numImgs" \
                --fracSessions 1.0 \
                --kappa "0.00001" \
                --specErrorMean "$errorRate" \
                --specErrorVariance "0.00001" \
                --theta 50
        fi
        baseParamSimulated="${outputFolder}/${runName}_simulated.txt"
        betaErrSimulated="${outputFolder}/${runName}_beta_err_simulated.txt"
        epsilonSimulated="${outputFolder}/${runName}_epsilon_simulated.txt"
        sSimulated="${outputFolder}/${runName}_s_simulated.txt"
        # INFERENCE 1: TRUE S KNOWN
        "${pathTotool}/leopard" infer \
            --out "${outputFolder}/${runName}_sSet" \
            --species "${outputFolder}/${runName}speciesNames.txt" \
            --locations "${outputFolder}/${runName}simulated_location_covariates.csv" \
            --images "${outputFolder}/${runName}simulated_image_covariates.csv" \
            --confmatrix "${outputFolder}/${runName}simulated_confusionmatrix.csv" \
            --emptyClass "vegetation" \
            --s.update false \
            --s "$sSimulated" \
            --logK.update false \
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
            --z.update false \
            --z "$baseParamSimulated" \
            --fixedSeed 1 \
            --numThreads 4
        # INFERENCE 2: IGNORE CLASSIFICATION ERRORS, LEARN KAPPA
        "${pathTotool}/leopard" infer \
            --out "${outputFolder}/${runName}_errorIgnored" \
            --species "${outputFolder}/${runName}speciesNames.txt" \
            --locations "${outputFolder}/${runName}simulated_location_covariates.csv" \
            --images "${outputFolder}/${runName}simulated_image_covariates.csv" \
            --confmatrix "${outputFolder}/${runName}simulated_confusionmatrix.csv" \
            --emptyClass "vegetation" \
            --ignoreError true \
            --s.update false \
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
        # PERFORMANCE METRICS
        zPostKnown="${outputFolder}/${runName}_sSet_statePosteriors.txt"
        zPostErrorIgnored="${outputFolder}/${runName}_errorIgnored_statePosteriors.txt"
        result=$(python3 "${pathToScript}calcPerformanceMetrics.py" \
            -K "$zPostKnown" \
            -U "$zPostErrorIgnored")
        read -r correlation norm_bias slope mae <<< "$result"
        echo "Correlation: $correlation"
        echo "Normalized Bias: $norm_bias"
        echo "Slope: $slope"
        echo "MAE: $mae"
        printf ",%s" "$correlation" >> "$corrResultFile"
        printf ",%s" "$norm_bias" >> "$normBiasResultFile"
        printf ",%s" "$slope" >> "$slopeResultFile"
        printf ",%s" "$mae" >> "$maeResultFile"
    done
    printf "\n" >> "$corrResultFile"
    printf "\n" >> "$normBiasResultFile"
    printf "\n" >> "$slopeResultFile"
    printf "\n" >> "$maeResultFile"
done
echo "========================================"
echo "Grid search finished!"
echo "Correlation results saved to: $corrResultFile"
echo "Normalized bias results saved to: $normBiasResultFile"
echo "Slope results saved to: $slopeResultFile"
echo "MAE results saved to: $maeResultFile"