
### simulation

name="workshop"

./Leopard simulate --out "/data/noisycamtrap/output_sim/${name}_" \
                        --numCategories 11 --numLocations 200 --numImgsLocation 200 \
                        --numTrain 15000 --numTest 5000 --alpha 2 --beta 0.5 --sigma_sq 9 