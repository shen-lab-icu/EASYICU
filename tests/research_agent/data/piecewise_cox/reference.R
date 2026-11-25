# Regenerate the references with Rscript reference.R <fixture-directory>.
suppressPackageStartupMessages(library(survival))
root <- commandArgs(trailingOnly=TRUE)[[1]]
fixtures <- c("tied_episodes", "crossing_hazards")
reference <- do.call(rbind, lapply(fixtures, function(name) {
  input <- read.csv(file.path(root, paste0(name, ".csv")))
  cuts <- c(0, 7, 14, max(input$duration))
  panel <- do.call(rbind, lapply(seq_len(length(cuts) - 1), function(interval) {
    rows <- input[input$duration > cuts[interval], ]
    rows$start <- cuts[interval]
    rows$stop <- pmin(rows$duration, cuts[interval + 1])
    rows$event <- rows$event * (rows$stop == rows$duration)
    for (j in seq_len(length(cuts) - 1)) {
      rows[[paste0("marker_", j)]] <- rows$marker * (j == interval)
      rows[[paste0("adjustment_", j)]] <- rows$adjustment * (j == interval)
    }
    rows
  }))
  fit <- coxph(
    Surv(start, stop, event) ~ marker_1 + marker_2 + marker_3 +
      adjustment_1 + adjustment_2 + adjustment_3,
    data=panel, cluster=patient, ties="efron",
    control=coxph.control(eps=1e-12, toler.chol=1e-14, timefix=FALSE)
  )
  data.frame(
    fixture=name, term=rep(c("marker", "adjustment"), each=3),
    interval_index=rep(1:3, 2), coefficient=unname(coef(fit)),
    standard_error=sqrt(diag(vcov(fit))),
    r_version=as.character(getRversion()),
    survival_version=as.character(packageVersion("survival"))
  )
}))
write.csv(reference, file.path(root, "reference.csv"), row.names=FALSE)
