# Identifiability and Uncertainty Quantification in Data-Driven Dynamical System Identification

## Overview

This repository contains MATLAB codes supporting the numerical experiments presented in the manuscript:

**Can dynamical systems be uniquely identified from time-series data? A study of identifiability and uncertainty quantification in data-driven dynamical system identification**

**Authors:** Leila Mirsaleh Kohan, Maia Martcheva, and Necibe Tuncer.

## Description

This study investigates structural and practical identifiability in data-driven dynamical system identification using two sparse regression methods:

- Sequential Thresholded Least Squares (STLS)
- Least Absolute Shrinkage and Selection Operator (LASSO)

Monte Carlo simulations are used to investigate the effects of measurement noise on the recovery of governing equations.

## Mathematical Models

The repository includes numerical experiments for:

- Logistic growth model
- Linear oscillator
- Predator–prey model
- HIV within-host model

## Requirements

- MATLAB
- Statistics and Machine Learning Toolbox
- Parallel Computing Toolbox

## Usage

Download or clone the repository and run the desired MATLAB script. Each script contains the model parameters, numerical settings, synthetic data generation, and sparse identification procedure.

The number of Monte Carlo realizations, noise levels, polynomial degree, and applicable threshold parameters can be adjusted within the scripts.

## Data Availability

The data used in this study are synthetically generated from the governing mathematical models.

## Contact

Leila Mirsaleh Kohan  
Florida Atlantic University  
Email: lmirsalehkoh2018@fau.edu
