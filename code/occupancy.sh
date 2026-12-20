
### simulation

outputFolder="/data/noisycamtrap/workshop_test"
pathTotool="/home/aimee/Code/Leopard-main/build"
runName="test_"

${pathTotool}/leopard simulate --out ${outputFolder}/${runName} --numCategories 6  --numLocations 50 --numImgsLocation 20 --kappa "0.00001" --noError --fracSessions 1.0


### run if s is known

baseParamSimulated=${outputFolder}/${runName}_simulated.txt
betaErrSimulated=${outputFolder}/${runName}_beta_err_simulated.txt
epsilonSimulated=${outputFolder}/${runName}_epsilon_simulated.txt
sSimulated=${outputFolder}/${runName}_s_simulated.txt

${pathTotool}/leopard infer --out ${outputFolder}/${runName}_sSet \
--species ${outputFolder}/${runName}speciesNames.txt \
--locations ${outputFolder}/${runName}simulated_location_covariates.csv \
--images ${outputFolder}/${runName}simulated_image_covariates.csv \
--confmatrix ${outputFolder}/${runName}simulated_confusionmatrix.csv \
--emptyClass "vegetation" \
--s.update false \
--s $sSimulated \
--logK.update false \
--kappa "0.00001" \
--p_err.update false \
--p_err $baseParamSimulated \
--gamma_err.update false \
--gamma_err $baseParamSimulated \
--err_mu.update false \
--err_mu $baseParamSimulated \
--err_var0.update false \
--err_var0 $baseParamSimulated \
--err_var1.update false \
--err_var1 $baseParamSimulated \
--beta_slope_err.update false \
--beta_slope_err $betaErrSimulated \
--mu.update false \
--mu $baseParamSimulated \
--sigma2.update false \
--sigma2 $baseParamSimulated \
--beta_intercept_err.update false \
--beta_intercept_err $betaErrSimulated \
--epsilon.update false \
--epsilon $epsilonSimulated \
--r.update false \
--r $baseParamSimulated \
--z.update false --z $baseParamSimulated \
--fixedSeed 1 


### run with assuming all predictions are correct

${pathTotool}/leopard infer --out ${outputFolder}/${runName}_errorIgnored \
--species ${outputFolder}/${runName}speciesNames.txt \
--locations ${outputFolder}/${runName}simulated_location_covariates.csv \
--images ${outputFolder}/${runName}simulated_image_covariates.csv \
--confmatrix ${outputFolder}/${runName}simulated_confusionmatrix.csv \
--emptyClass "vegetation" \
--ignoreError true \
--s.update false \
--logK.update false \
--kappa "0.00001" \
--p_err.update false \
--p_err $baseParamSimulated \
--gamma_err.update false \
--gamma_err $baseParamSimulated \
--err_mu.update false \
--err_mu $baseParamSimulated \
--err_var0.update false \
--err_var0 $baseParamSimulated \
--err_var1.update false \
--err_var1 $baseParamSimulated \
--beta_slope_err.update false \
--beta_slope_err $betaErrSimulated \
--mu.update false \
--mu $baseParamSimulated \
--sigma2.update false \
--sigma2 $baseParamSimulated \
--beta_intercept_err.update false \
--beta_intercept_err $betaErrSimulated \
--epsilon.update false \
--epsilon $epsilonSimulated \
--r.update false \
--r $baseParamSimulated \
--fixedSeed 1 



--numBurnin 0 --iterations 0 2> "${outputFolder}/${runName}_errorIgnored_vals.txt". 

## calc correlation between the two runs 

zPostKnown="${outputFolder}/${runName}_sSet_statePosteriors.txt"
zPostErrorIgnored="${outputFolder}/${runName}_errorIgnored_statePosteriors.txt"

pathToScript="/home/aimee/ownCloud/AIErrorOccupancy_workshop/Afternoon/"
correlation=$(python3 ${pathToScript}calcCorrelation.py -K ${zPostKnown} -U ${zPostErrorIgnored})
echo $correlation



