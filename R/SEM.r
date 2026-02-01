library(tidyverse)
library(piecewiseSEM)

data_df <- read.csv(file = "/path/to/dataset.csv")

sem_model <- psem(
  lm(beetle_richness ~ bird_richness + elevation + Climate_PC1 + Climate_PC2 + mean_annual_GPP, data = data_df),
  lm(morphological_diversity ~ beetle_richness + bird_richness + elevation + radiation + Climate_PC1 + Climate_PC2 + mean_annual_GPP, data = data_df),
  lm(color_diversity ~ beetle_richness + bird_richness + elevation + radiation + Climate_PC1 + Climate_PC2 + mean_annual_GPP, data = data_df),
  morphological_diversity %~~% color_diversity,
  data = data_df
)