library(tidyverse)
library(MCMCglmm)

# Load data from a generic path
data <- read.csv("/path/to/data.csv")

# Define MCMC settings
mcmc_settings <- list(
  nitt = 50000,
  burnin = 10000,
  thin = 20,
  pr = TRUE
)

# Define predictor variables
predictors <- c("Latitude", "Longitude", "radiation", "elevation",
                "nocturnal", "precipitation", "temperature", "feeding", "Aquatic")

var <- "color"

# Build model formula
formula_str <- paste(var, "~", paste(predictors, collapse = " + "))
formula <- as.formula(formula_str)

# Fit Bayesian GLMM using MCMCglmm
model <- MCMCglmm(
  fixed = formula,
  random = ~ species,
  data = data,  
  family = "gaussian",
  nitt = mcmc_settings$nitt,
  burnin = mcmc_settings$burnin,
  thin = mcmc_settings$thin,
  verbose = TRUE
)