##### make plot of one run z inference

fileIgnored = "/data/noisycamtrap/workshop_test/imgs10_err0.1__errorIgnored_statePosteriors.txt"
filesSet  = "/data/noisycamtrap/workshop_test/imgs10_err0.1__sSet_statePosteriors.txt"

Ignored = read.delim(fileIgnored)
sSet = read.delim(filesSet)

zIgnored = Ignored[grep("z_", Ignored$name), "state_1"]
zsSet = sSet[grep("z_", sSet$name), "state_1"]

png("zsSet_vs_zIgnored_10_0.1.png", width = 1920, height = 1080, res = 150)
plot(jitter(zsSet, amount = 0.05), zIgnored, main="10 images, 10% error")
dev.off()



fileIgnored = "/data/noisycamtrap/workshop_test/imgs100_err0.4__errorIgnored_statePosteriors.txt"
filesSet  = "/data/noisycamtrap/workshop_test/imgs100_err0.4__sSet_statePosteriors.txt"

Ignored = read.delim(fileIgnored)
sSet = read.delim(filesSet)

zIgnored = Ignored[grep("z_", Ignored$name), "state_1"]
zsSet = sSet[grep("z_", sSet$name), "state_1"]

png("zsSet_vs_zIgnored_100_0.4.png", width = 1920, height = 1080, res = 150)
plot(jitter(zsSet, amount = 0.05), zIgnored, main="100 images, 40% error")
dev.off()