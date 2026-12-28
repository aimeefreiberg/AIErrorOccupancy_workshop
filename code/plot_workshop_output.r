d <- read.csv("/home/aimee/Documents/AIErrorOccupancy_workshop/code/Occupancy_simple - Results.csv", check.names = FALSE)
metrics <- c("correlation", "normalized bias", "slope", "mean_average_error")
nImgs <- sort(unique(d$images_per_location))
cols <- seq_along(nImgs)
ltys <- seq_along(nImgs)
for (metric in metrics) {
  png(paste0(gsub(" ", "_", metric), ".png"), width = 1920, height = 1080, res = 150)
  par(mar = c(5, 5, 3, 2))
  plot(NA, xlim = range(d$error_rate), ylim = range(d[[metric]], na.rm = TRUE),
       xlab = "Error rate", ylab = metric, main = metric, cex.lab = 1.4, cex.axis = 1.2)
  for (i in seq_along(nImgs)) {
    sub <- d[d$images_per_location == nImgs[i], ]
    sub <- sub[order(sub$error_rate), ]
    lines(sub$error_rate, sub[[metric]], col = cols[i], lty = ltys[i], lwd = 2)
    points(sub$error_rate, sub[[metric]], col = cols[i], pch = 16)
  }
  legend("topright", legend = paste(nImgs, "images"),
         col = cols, lty = ltys, lwd = 2, cex = 1.2)
  dev.off()
}